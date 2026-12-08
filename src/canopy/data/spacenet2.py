"""Prepare paired SpaceNet 2 RGB imagery and official building labels."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.features import rasterize
from rasterio.warp import transform_bounds, transform_geom

from canopy.visualisation.data import render_label_gallery, render_split_map

_AOI_PATTERN = re.compile(r"AOI[_-](\d+)[_-]([A-Za-z]+)", re.IGNORECASE)
_IMAGE_PATTERN = re.compile(r"img[_-]?(\d+)", re.IGNORECASE)
_RGB_PRODUCTS = {
    "ps-rgb": {"ps-rgb", "rgb-pansharpen"},
    "rgb-pansharpen": {"ps-rgb", "rgb-pansharpen"},
}
_CHUNK_SIZE = 1024 * 1024


@dataclass(frozen=True)
class TileSource:
    """An imagery tile paired with its per-tile GeoJSON label."""

    tile_id: str
    image_path: Path
    label_path: Path


@dataclass(frozen=True)
class TileMetadata:
    """Georeferencing and split-group information read from one tile."""

    source: TileSource
    crs: CRS
    transform: Any
    width: int
    height: int
    split_crs: CRS
    bounds_m: tuple[float, float, float, float]
    cell: tuple[int, int]
    cell_bounds: tuple[float, float, float, float]
    eligible: bool


class SpaceNetPreparationError(ValueError):
    """Raised when input files cannot form a safe, aligned dataset snapshot."""


def canonical_aoi(value: str) -> str:
    """Normalise an AOI such as ``AOI_3_Paris`` for comparison and metadata."""
    match = _AOI_PATTERN.search(value)
    if not match:
        raise SpaceNetPreparationError(
            f"Invalid AOI {value!r}; expected a value such as AOI_3_Paris"
        )
    return f"AOI_{match.group(1)}_{match.group(2).title()}"


def tile_id_from_name(path: Path) -> str:
    """Return a stable AOI and image-index ID across SpaceNet RGB products."""
    aoi_match = _AOI_PATTERN.search(path.stem)
    image_match = _IMAGE_PATTERN.search(path.stem)
    if aoi_match is None or image_match is None:
        raise SpaceNetPreparationError(
            f"Cannot find both AOI and img index in {path.name!r}; expected a "
            "SpaceNet 2 name such as RGB-PanSharpen_AOI_3_Paris_img1.tif"
        )
    return (
        f"AOI_{aoi_match.group(1)}_{aoi_match.group(2).title()}_"
        f"img{int(image_match.group(1))}"
    )


def _product_matches(path: Path, product: str) -> bool:
    aliases = _RGB_PRODUCTS.get(product.lower(), {product.lower()})
    name = path.stem.lower()
    return any(alias in name for alias in aliases)


def _find_pairs(
    images_dir: Path,
    labels_dir: Path,
    aoi: str,
    image_product: str,
) -> list[TileSource]:
    wanted_aoi = canonical_aoi(aoi)
    labels_by_id: dict[str, Path] = {}
    for label_path in sorted(labels_dir.rglob("*.geojson")):
        label_aoi = _AOI_PATTERN.search(label_path.stem)
        if label_aoi is None:
            continue
        if canonical_aoi(label_path.stem) != wanted_aoi:
            continue
        tile_id = tile_id_from_name(label_path)
        if tile_id in labels_by_id:
            raise SpaceNetPreparationError(
                f"Multiple GeoJSON labels match {tile_id}: "
                f"{labels_by_id[tile_id]} and {label_path}"
            )
        labels_by_id[tile_id] = label_path

    images_by_id: dict[str, Path] = {}
    for image_path in sorted(
        path
        for path in images_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in {".tif", ".tiff"}
    ):
        image_aoi = _AOI_PATTERN.search(image_path.stem)
        if image_aoi is None or canonical_aoi(image_path.stem) != wanted_aoi:
            continue
        if not _product_matches(image_path, image_product):
            continue
        tile_id = tile_id_from_name(image_path)
        if tile_id in images_by_id:
            raise SpaceNetPreparationError(
                f"Multiple imagery files match {tile_id}; point --images-dir at "
                "one RGB product directory"
            )
        images_by_id[tile_id] = image_path

    if not images_by_id:
        raise SpaceNetPreparationError(
            f"No {image_product} GeoTIFF images for {wanted_aoi} found under {images_dir}"
        )

    missing = sorted(images_by_id.keys() - labels_by_id.keys())
    if missing:
        preview = ", ".join(missing[:5])
        more = " ..." if len(missing) > 5 else ""
        raise SpaceNetPreparationError(
            f"Missing GeoJSON labels for {len(missing)} imagery tiles: {preview}{more}"
        )

    return [
        TileSource(tile_id, image_path, labels_by_id[tile_id])
        for tile_id, image_path in sorted(images_by_id.items())
    ]


def _inspect_tile(
    source: TileSource,
    block_size_m: float,
    guard_band_m: float,
    expected_crs: CRS | None,
    split_crs: CRS | None,
) -> TileMetadata:
    with rasterio.open(source.image_path) as image:
        if image.count != 3:
            raise SpaceNetPreparationError(
                f"{source.image_path} has {image.count} bands; the initial "
                "preparation pipeline requires a 3-band RGB product"
            )
        if image.crs is None:
            raise SpaceNetPreparationError(f"{source.image_path} has no CRS")
        left, bottom, right, top = image.bounds
        if split_crs is None:
            split_crs = _local_metric_crs(image.crs, image.bounds)
        metric_bounds = transform_bounds(
            image.crs,
            split_crs,
            left,
            bottom,
            right,
            top,
        )
        if not split_crs.is_projected or split_crs.linear_units.lower() not in {
            "metre",
            "meter",
            "metres",
            "meters",
        }:
            raise SpaceNetPreparationError(
                f"Cannot use {split_crs} as a metre-based split CRS for "
                f"{source.image_path}"
            )
        if expected_crs is not None and image.crs != expected_crs:
            raise SpaceNetPreparationError(
                f"All selected imagery must share one CRS; {source.image_path} "
                f"uses {image.crs}, expected {expected_crs}"
            )
        left_m, bottom_m, right_m, top_m = metric_bounds
        center_x = (left_m + right_m) / 2
        center_y = (bottom_m + top_m) / 2
        cell_x = math.floor(center_x / block_size_m)
        cell_y = math.floor(center_y / block_size_m)
        cell_left = cell_x * block_size_m
        cell_bottom = cell_y * block_size_m
        cell_right = cell_left + block_size_m
        cell_top = cell_bottom + block_size_m
        cell_bounds = (cell_left, cell_bottom, cell_right, cell_top)

        # Tiles near a spatial-block edge are omitted, preventing a tile or a
        # nearby crop from appearing on both sides of a train/validation/test split.
        interior = (
            left_m >= cell_left + guard_band_m
            and bottom_m >= cell_bottom + guard_band_m
            and right_m <= cell_right - guard_band_m
            and top_m <= cell_top - guard_band_m
        )
        return TileMetadata(
            source=source,
            crs=image.crs,
            transform=image.transform,
            width=image.width,
            height=image.height,
            split_crs=split_crs,
            bounds_m=metric_bounds,
            cell=(cell_x, cell_y),
            cell_bounds=cell_bounds,
            eligible=interior,
        )


def _assign_spatial_splits(
    metadata: list[TileMetadata],
    seed: int,
    validation_fraction: float,
    test_fraction: float,
) -> dict[tuple[int, int], str]:
    cells = sorted({tile.cell for tile in metadata})
    if len(cells) < 3:
        raise SpaceNetPreparationError(
            "At least three eligible spatial blocks are required for non-empty "
            "train/validation/test splits; found "
            f"{len(cells)}. Use a broader subset, increase --block-size-m, or "
            "reduce --guard-band-m."
        )

    # Hash ordering is stable across Python versions and makes the held-out
    # cells reproducible without relying on process-global random state.
    cells.sort(
        key=lambda cell: hashlib.sha256(
            f"{seed}:{cell[0]}:{cell[1]}".encode()
        ).hexdigest()
    )
    test_count = max(1, round(len(cells) * test_fraction))
    validation_count = max(1, round(len(cells) * validation_fraction))
    if test_count + validation_count >= len(cells):
        test_count = 1
        validation_count = 1
    train_count = len(cells) - test_count - validation_count

    assignment: dict[tuple[int, int], str] = {}
    for index, cell in enumerate(cells):
        if index < train_count:
            split = "train"
        elif index < train_count + validation_count:
            split = "validation"
        else:
            split = "test"
        assignment[cell] = split
    return assignment


def _local_metric_crs(
    source_crs: CRS, bounds: tuple[float, float, float, float]
) -> CRS:
    """Use a local UTM CRS for metre-based block splits when needed."""
    if source_crs.is_projected and source_crs.linear_units.lower() in {
        "metre",
        "meter",
        "metres",
        "meters",
    }:
        return source_crs

    west, south, east, north = transform_bounds(source_crs, "EPSG:4326", *bounds)
    longitude = (west + east) / 2
    latitude = (south + north) / 2
    if not -80 <= latitude <= 84:
        raise SpaceNetPreparationError(
            f"Cannot choose a UTM split CRS for latitude {latitude:g}"
        )
    zone = min(60, max(1, math.floor((longitude + 180) / 6) + 1))
    epsg = (32600 if latitude >= 0 else 32700) + zone
    return CRS.from_epsg(epsg)


def _select_tile_subset(
    metadata: list[TileMetadata],
    assignments: dict[tuple[int, int], str],
    max_tiles: int | None,
    seed: int,
) -> list[TileMetadata]:
    if max_tiles is None or max_tiles >= len(metadata):
        return metadata
    if max_tiles < 3:
        raise SpaceNetPreparationError(
            "--max-tiles must be at least three so each split is represented"
        )

    grouped = {
        split: [tile for tile in metadata if assignments[tile.cell] == split]
        for split in ("train", "validation", "test")
    }
    if any(not grouped[split] for split in grouped):
        raise SpaceNetPreparationError(
            "Cannot select a spatial subset because one split has no eligible tiles"
        )

    exact = {
        split: max_tiles * len(group) / len(metadata)
        for split, group in grouped.items()
    }
    quotas = {split: max(1, math.floor(count)) for split, count in exact.items()}
    while sum(quotas.values()) < max_tiles:
        split = max(quotas, key=lambda name: exact[name] - quotas[name])
        quotas[split] += 1
    while sum(quotas.values()) > max_tiles:
        candidates = [name for name, count in quotas.items() if count > 1]
        split = min(candidates, key=lambda name: exact[name] - quotas[name])
        quotas[split] -= 1

    selected: list[TileMetadata] = []
    for split, group in grouped.items():
        by_cell: dict[tuple[int, int], list[TileMetadata]] = {}
        for tile in group:
            by_cell.setdefault(tile.cell, []).append(tile)
        for tiles in by_cell.values():
            tiles.sort(
                key=lambda tile: hashlib.sha256(
                    f"{seed}:{tile.source.tile_id}".encode()
                ).hexdigest()
            )
        cells = sorted(
            by_cell,
            key=lambda cell: hashlib.sha256(
                f"{seed}:{split}:{cell[0]}:{cell[1]}".encode()
            ).hexdigest(),
        )
        split_selection: list[TileMetadata] = []
        while len(split_selection) < quotas[split]:
            progressed = False
            for cell in cells:
                if by_cell[cell]:
                    split_selection.append(by_cell[cell].pop(0))
                    progressed = True
                    if len(split_selection) == quotas[split]:
                        break
            if not progressed:
                break
        selected.extend(split_selection)
    return sorted(selected, key=lambda tile: tile.source.tile_id)


def _geojson_crs(collection: dict[str, Any], label_path: Path) -> CRS:
    crs_record = collection.get("crs")
    if crs_record is None:
        # SpaceNet's labels use longitude/latitude coordinates; per RFC 7946,
        # GeoJSON without a legacy CRS member is WGS 84 longitude/latitude.
        return CRS.from_epsg(4326)
    if not isinstance(crs_record, dict):
        raise SpaceNetPreparationError(
            f"Invalid GeoJSON CRS declaration in {label_path}"
        )
    properties = crs_record.get("properties", {})
    if not isinstance(properties, dict):
        raise SpaceNetPreparationError(
            f"Invalid GeoJSON CRS properties in {label_path}"
        )
    name = properties.get("name") or properties.get("href")
    if not name:
        raise SpaceNetPreparationError(
            f"Unsupported GeoJSON CRS declaration in {label_path}"
        )
    try:
        return CRS.from_user_input(name)
    except Exception as error:
        raise SpaceNetPreparationError(
            f"Cannot parse the CRS {name!r} in {label_path}"
        ) from error


def _load_geometries(
    label_path: Path,
    destination_crs: CRS,
) -> tuple[list[dict[str, Any]], int]:
    try:
        collection = json.loads(label_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise SpaceNetPreparationError(
            f"Cannot read GeoJSON {label_path}: {error}"
        ) from error

    if not isinstance(collection, dict):
        raise SpaceNetPreparationError(f"{label_path} must contain a GeoJSON object")
    kind = collection.get("type")
    if kind == "FeatureCollection":
        features = collection.get("features", [])
    elif kind == "Feature":
        features = [collection]
    else:
        raise SpaceNetPreparationError(
            f"{label_path} must contain a GeoJSON FeatureCollection or Feature"
        )
    if not isinstance(features, list):
        raise SpaceNetPreparationError(
            f"GeoJSON features in {label_path} must be a list"
        )

    source_crs = _geojson_crs(collection, label_path)
    geometries: list[dict[str, Any]] = []
    annotation_count = 0
    for feature in features:
        if not isinstance(feature, dict):
            raise SpaceNetPreparationError(f"Invalid GeoJSON feature in {label_path}")
        geometry = feature.get("geometry")
        if geometry is None:
            continue
        if not isinstance(geometry, dict):
            raise SpaceNetPreparationError(f"Invalid geometry in {label_path}")
        if geometry.get("type") not in {"Polygon", "MultiPolygon"}:
            raise SpaceNetPreparationError(
                f"Non-polygon annotation in {label_path}: {geometry.get('type')}"
            )
        annotation_count += 1
        try:
            geometries.append(transform_geom(source_crs, destination_crs, geometry))
        except Exception as error:
            raise SpaceNetPreparationError(
                f"Cannot transform a footprint in {label_path} from "
                f"{source_crs} to {destination_crs}: {error}"
            ) from error
    return geometries, annotation_count


def _copy_and_hash(source: Path, destination: Path) -> str:
    digest = hashlib.sha256()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as src, destination.open("wb") as dst:
        while chunk := src.read(_CHUNK_SIZE):
            digest.update(chunk)
            dst.write(chunk)
    shutil.copystat(source, destination)
    return digest.hexdigest()


def _write_mask(
    tile: TileMetadata, label_path: Path, destination: Path
) -> tuple[str, str, int, int]:
    geometries, annotation_count = _load_geometries(label_path, tile.crs)
    with rasterio.open(tile.source.image_path) as image:
        valid = image.dataset_mask() > 0
        if not valid.any():
            raise SpaceNetPreparationError(
                f"Image {tile.source.image_path} has no valid pixels"
            )

        mask = np.zeros((tile.height, tile.width), dtype=np.uint8)
        if geometries:
            try:
                mask = rasterize(
                    ((geometry, 1) for geometry in geometries),
                    out_shape=(tile.height, tile.width),
                    transform=tile.transform,
                    fill=0,
                    dtype="uint8",
                    all_touched=False,
                )
            except Exception as error:
                raise SpaceNetPreparationError(
                    f"Cannot rasterize building polygons from {label_path}: {error}"
                ) from error
            if not np.any(mask & valid):
                raise SpaceNetPreparationError(
                    f"{annotation_count} footprints in {label_path} rasterize to "
                    "no valid pixels on the paired image grid; check the label CRS "
                    "and image/label pairing"
                )
        mask[~valid] = 255

        profile = image.profile.copy()
        profile.update(
            driver="GTiff",
            count=1,
            dtype="uint8",
            nodata=255,
            compress="deflate",
            tiled=True,
            blockxsize=256,
            blockysize=256,
        )
        profile.pop("photometric", None)
        profile.pop("interleave", None)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(destination, "w", **profile) as output:
            output.write(mask, 1)

    return (
        _sha256_file(label_path),
        _sha256_file(destination),
        annotation_count,
        int(np.count_nonzero(mask == 1)),
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_spacenet2(
    images_dir: Path,
    labels_dir: Path,
    output_dir: Path,
    *,
    aoi: str,
    image_product: str = "PS-RGB",
    source_split: str = "train",
    block_size_m: float = 5000,
    guard_band_m: float = 200,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 42,
    gallery_count: int = 9,
    max_tiles: int | None = None,
) -> dict[str, Any]:
    """Create a portable SpaceNet 2 snapshot and geographically grouped split."""
    images_dir = images_dir.resolve(strict=True)
    labels_dir = labels_dir.resolve(strict=True)
    output_dir = output_dir.resolve()

    if not images_dir.is_dir() or not labels_dir.is_dir():
        raise SpaceNetPreparationError(
            "--images-dir and --labels-dir must be directories"
        )
    if output_dir.exists():
        raise SpaceNetPreparationError(
            f"Output directory already exists: {output_dir}; choose a new snapshot path"
        )
    overlaps_sources = any(
        output_dir == source_dir
        or output_dir.is_relative_to(source_dir)
        or source_dir.is_relative_to(output_dir)
        for source_dir in (images_dir, labels_dir)
    )
    if overlaps_sources:
        raise SpaceNetPreparationError(
            "Output directory must not contain or be inside the source image or "
            "label directories"
        )
    if block_size_m <= 0 or guard_band_m < 0 or 2 * guard_band_m >= block_size_m:
        raise SpaceNetPreparationError(
            "Require --block-size-m > 0 and 0 <= 2 * --guard-band-m < --block-size-m"
        )
    if (
        validation_fraction <= 0
        or test_fraction <= 0
        or validation_fraction + test_fraction >= 1
    ):
        raise SpaceNetPreparationError(
            "Validation and test fractions must be positive and sum to less than 1"
        )
    if gallery_count < 1:
        raise SpaceNetPreparationError("--gallery-count must be at least one")
    if max_tiles is not None and max_tiles < 3:
        raise SpaceNetPreparationError("--max-tiles must be at least three")

    pairs = _find_pairs(images_dir, labels_dir, aoi, image_product)
    metadata: list[TileMetadata] = []
    excluded_tiles: list[dict[str, Any]] = []
    expected_crs: CRS | None = None
    split_crs: CRS | None = None
    for source in pairs:
        tile = _inspect_tile(
            source, block_size_m, guard_band_m, expected_crs, split_crs
        )
        if expected_crs is None:
            expected_crs = tile.crs
        if split_crs is None:
            split_crs = tile.split_crs
        if not tile.eligible:
            excluded_tiles.append(
                {
                    "tile_id": source.tile_id,
                    "reason": "spatial_guard_band",
                    "source_image": source.image_path.name,
                    "source_labels": source.label_path.name,
                    "spatial_group": f"x{tile.cell[0]}_y{tile.cell[1]}",
                    "cell_bounds_m": list(tile.cell_bounds),
                    "bounds_m": list(tile.bounds_m),
                }
            )
            continue
        metadata.append(tile)

    assignments = _assign_spatial_splits(
        metadata, seed, validation_fraction, test_fraction
    )
    eligible_tile_count = len(metadata)
    effective_max_tiles = (
        min(max_tiles, len(metadata)) if max_tiles is not None else None
    )
    metadata = _select_tile_subset(metadata, assignments, effective_max_tiles, seed)

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{output_dir.name}-", dir=output_dir.parent
    ) as temporary:
        stage = Path(temporary) / "snapshot"
        stage.mkdir()
        samples: list[dict[str, Any]] = []
        for tile in metadata:
            tile_id = tile.source.tile_id
            image_rel = Path("images") / f"{tile_id}.tif"
            label_rel = Path("labels") / f"{tile_id}.geojson"
            mask_rel = Path("masks") / f"{tile_id}.tif"
            image_sha256 = _copy_and_hash(tile.source.image_path, stage / image_rel)
            (
                label_sha256,
                mask_sha256,
                annotation_count,
                building_pixels,
            ) = _write_mask(tile, tile.source.label_path, stage / mask_rel)
            _copy_and_hash(tile.source.label_path, stage / label_rel)
            split = assignments[tile.cell]
            samples.append(
                {
                    "tile_id": tile_id,
                    "aoi": canonical_aoi(aoi),
                    "source_split": source_split,
                    "source_image_name": tile.source.image_path.name,
                    "source_labels_name": tile.source.label_path.name,
                    "split": split,
                    "spatial_group": f"x{tile.cell[0]}_y{tile.cell[1]}",
                    "cell_bounds_m": list(tile.cell_bounds),
                    "bounds_m": list(tile.bounds_m),
                    "image": image_rel.as_posix(),
                    "labels": label_rel.as_posix(),
                    "mask": mask_rel.as_posix(),
                    "image_sha256": image_sha256,
                    "labels_sha256": label_sha256,
                    "mask_sha256": mask_sha256,
                    "annotation_count": annotation_count,
                    "building_pixels": building_pixels,
                }
            )

        preparation = {
            "image_product": image_product,
            "source_split": source_split,
            "source_archive": _space_net_archive_name(aoi, source_split),
            "max_tiles": effective_max_tiles,
            "subset_selection": "stable-hash-spatially-stratified-by-split"
            if effective_max_tiles is not None
            and effective_max_tiles < eligible_tile_count
            else "all-eligible-tiles",
            "label_crs_default": "EPSG:4326 per RFC 7946 when the GeoJSON has no legacy crs member",
            "spatial_split": {
                "method": "projected-grid-blocks-with-guard-band",
                "block_size_m": block_size_m,
                "guard_band_m": guard_band_m,
                "guard_band_action": "exclude tiles not wholly inside a spatial block's interior",
                "fractions_apply_to": "spatial blocks rather than tile counts",
                "validation_fraction": validation_fraction,
                "test_fraction": test_fraction,
                "seed": seed,
            },
            "rasterization": {
                "foreground_value": 1,
                "background_value": 0,
                "nodata_value": 255,
                "pixel_rule": "pixel-center",
            },
        }
        identity = {
            "dataset": "SpaceNet 2 Building Detection v2",
            "aoi": canonical_aoi(aoi),
            "crs": expected_crs.to_string() if expected_crs else None,
            "split_crs": split_crs.to_string() if split_crs else None,
            "preparation": preparation,
            "samples": samples,
            "excluded_tiles": excluded_tiles,
        }
        snapshot_id = hashlib.sha256(
            json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        manifest: dict[str, Any] = {
            "schema_version": 1,
            "snapshot_id": snapshot_id,
            "dataset": "SpaceNet 2 Building Detection v2",
            "dataset_url": "https://spacenet.ai/spacenet-buildings-dataset-v2/",
            "citation": "Van Etten, Lindenbaum & Bacastow (2018), https://arxiv.org/abs/1807.01232",
            "license": "CC BY-SA 4.0",
            "aoi": canonical_aoi(aoi),
            "crs": expected_crs.to_string() if expected_crs else None,
            "split_crs": split_crs.to_string() if split_crs else None,
            "preparation": preparation,
            "samples": samples,
            "excluded_tiles": excluded_tiles,
            "visualisations": {
                "split_map": "previews/split-map.png",
                "label_gallery": "previews/label-gallery.png",
            },
        }
        render_split_map(manifest, stage / manifest["visualisations"]["split_map"])
        render_label_gallery(
            manifest,
            stage,
            stage / manifest["visualisations"]["label_gallery"],
            max_samples=gallery_count,
            seed=seed,
        )
        (stage / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.replace(stage, output_dir)

    return manifest


def _space_net_archive_name(aoi: str, source_split: str) -> str:
    normalized = canonical_aoi(aoi)
    if source_split == "train":
        return f"SN2_buildings_train_{normalized}.tar.gz"
    return f"{normalized}_Test_public.tar.gz"
