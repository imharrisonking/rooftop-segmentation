"""Prepare paired SpaceNet 2 RGB imagery and official building labels."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

from rasterio.crs import CRS

from canopy.data.spacenet_manifest import (
    ExcludedTile,
    Preparation,
    SnapshotIdentity,
    SnapshotManifest,
    SnapshotSample,
    SplitName,
)
from canopy.data.spacenet_masks import write_footprint_mask
from canopy.data.spacenet_splits import (
    assign_spatial_splits,
    partition_tiles_by_eligibility,
    resolve_snapshot_crs,
    select_tile_subset,
)
from canopy.data.spacenet_tiles import (
    SpaceNetPreparationError,
    TileMetadata,
    TileSource,
    canonical_aoi,
    find_tile_pairs,
    tile_id_from_name,
)
from canopy.visualisation.data import (
    render_label_gallery,
    render_satellite_split_map,
    render_split_map,
)

__all__ = [
    "SpaceNetPreparationError",
    "TileMetadata",
    "TileSource",
    "canonical_aoi",
    "prepare_spacenet2",
    "tile_id_from_name",
]

DEFAULT_IMAGE_PRODUCT = "PS-RGB"
DEFAULT_SOURCE_SPLIT = "train"
DEFAULT_BLOCK_SIZE_M = 5000.0
DEFAULT_GUARD_BAND_M = 200
DEFAULT_VALIDATION_FRACTION = 0.15
DEFAULT_TEST_FRACTION = 0.15
DEFAULT_SEED = 42
DEFAULT_GALLERY_COUNT = 12
_CHUNK_SIZE = 1024 * 1024


def prepare_spacenet2(
    images_dir: Path,
    labels_dir: Path,
    output_dir: Path,
    *,
    aoi: str,
    image_product: str = DEFAULT_IMAGE_PRODUCT,
    source_split: str = DEFAULT_SOURCE_SPLIT,
    block_size_m: float = DEFAULT_BLOCK_SIZE_M,
    guard_band_m: float = DEFAULT_GUARD_BAND_M,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
    test_fraction: float = DEFAULT_TEST_FRACTION,
    seed: int = DEFAULT_SEED,
    gallery_count: int = DEFAULT_GALLERY_COUNT,
    max_tiles: int | None = None,
) -> SnapshotManifest:
    """Create a portable SpaceNet 2 snapshot with geographically grouped splits.

    Pair source imagery with per-tile annotations, rasterize masks on the exact
    image grid, assign complete projected spatial blocks to splits, and write
    a manifest with checksums and preview figures. The output is staged and
    moved into place only after the snapshot is complete; an existing output
    path is never overwritten.

    Args:
        images_dir: Root directory containing SpaceNet RGB GeoTIFFs.
        labels_dir: Root directory containing per-tile building GeoJSON files.
        output_dir: New directory in which to create the prepared snapshot.
        aoi: SpaceNet AOI identifier used to select matching sources.
        image_product: RGB product name, such as ``PS-RGB``.
        source_split: Source archive split recorded in the manifest.
        block_size_m: Side length of projected spatial split blocks.
        guard_band_m: Distance from block edges at which tiles are excluded.
        validation_fraction: Target share of spatial blocks assigned to validation.
        test_fraction: Target share of spatial blocks assigned to test.
        seed: Seed used for stable split assignment and preview selection.
        gallery_count: Maximum number of samples rendered in the label gallery.
        max_tiles: Optional maximum tile count for a stratified local subset.

    Returns:
        The complete snapshot manifest written to ``manifest.json``.

    Raises:
        SpaceNetPreparationError: If inputs are invalid, no safe spatial split
            can be formed, or the output path already exists.
        OSError: If source data cannot be read or snapshot files cannot be written.
    """
    images_dir = images_dir.resolve(strict=True)
    labels_dir = labels_dir.resolve(strict=True)
    output_dir = output_dir.resolve()

    _validate_snapshot_paths(images_dir, labels_dir, output_dir)
    _validate_preparation_options(
        block_size_m,
        guard_band_m,
        validation_fraction,
        test_fraction,
        gallery_count,
        max_tiles,
    )
    aoi = canonical_aoi(aoi)
    pairs = find_tile_pairs(images_dir, labels_dir, aoi, image_product)
    image_crs, split_crs = resolve_snapshot_crs(pairs[0])
    metadata, excluded_tiles = partition_tiles_by_eligibility(
        pairs, block_size_m, guard_band_m, image_crs, split_crs
    )

    assignments = assign_spatial_splits(
        metadata, seed, validation_fraction, test_fraction
    )
    eligible_tile_count = len(metadata)
    effective_max_tiles = (
        min(max_tiles, len(metadata)) if max_tiles is not None else None
    )
    metadata = select_tile_subset(metadata, assignments, effective_max_tiles, seed)

    preparation: Preparation = {
        "image_product": image_product,
        "source_split": source_split,
        "source_archive": _format_source_archive_name(aoi, source_split),
        "max_tiles": effective_max_tiles,
        "subset_selection": "stable-hash-spatially-stratified-by-split"
        if effective_max_tiles is not None and effective_max_tiles < eligible_tile_count
        else "all-eligible-tiles",
        "label_crs_default": "EPSG:4326 per RFC 7946 when the GeoJSON has no legacy crs member",
        "spatial_split": {
            "method": "density-stratified-projected-grid-blocks",
            "block_size_m": block_size_m,
            "guard_band_m": guard_band_m,
            "guard_band_action": (
                "assign tiles by centroid (0 m guard band)"
                if guard_band_m == 0
                else "exclude tiles not wholly inside a spatial block's interior"
            ),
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

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{output_dir.name}-", dir=output_dir.parent
    ) as temporary:
        stage = Path(temporary) / "snapshot"
        stage.mkdir()
        samples = [
            _write_prepared_sample(
                tile, stage, aoi, source_split, assignments[tile.cell]
            )
            for tile in metadata
        ]
        manifest = _build_manifest(
            aoi, image_crs, split_crs, preparation, samples, excluded_tiles
        )
        _write_snapshot_previews(manifest, stage, gallery_count, seed)
        (stage / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.replace(stage, output_dir)
    return manifest


def _validate_snapshot_paths(
    images_dir: Path, labels_dir: Path, output_dir: Path
) -> None:
    """Require input directories and a new output separate from the inputs."""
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


def _validate_preparation_options(
    block_size_m: float,
    guard_band_m: float,
    validation_fraction: float,
    test_fraction: float,
    gallery_count: int,
    max_tiles: int | None,
) -> None:
    """Validate the spatial split and output sample counts."""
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


def _write_prepared_sample(
    tile: TileMetadata, stage: Path, aoi: str, source_split: str, split: SplitName
) -> SnapshotSample:
    """Write a paired tile and its footprint mask, returning the manifest record."""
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
    ) = write_footprint_mask(tile, tile.source.label_path, stage / mask_rel)
    _copy_and_hash(tile.source.label_path, stage / label_rel)
    return {
        "tile_id": tile_id,
        "aoi": aoi,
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


def _build_manifest(
    aoi: str,
    image_crs: CRS,
    split_crs: CRS,
    preparation: Preparation,
    samples: list[SnapshotSample],
    excluded_tiles: list[ExcludedTile],
) -> SnapshotManifest:
    """Record snapshot provenance and hash the data and preparation settings."""
    identity: SnapshotIdentity = {
        "dataset": "SpaceNet 2 Building Detection v2",
        "aoi": aoi,
        "crs": image_crs.to_string(),
        "split_crs": split_crs.to_string(),
        "preparation": preparation,
        "samples": samples,
        "excluded_tiles": excluded_tiles,
    }
    snapshot_id = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {
        **identity,
        "schema_version": 1,
        "snapshot_id": snapshot_id,
        "dataset_url": "https://spacenet.ai/spacenet-buildings-dataset-v2/",
        "citation": "Van Etten, Lindenbaum & Bacastow (2018), https://arxiv.org/abs/1807.01232",
        "license": "CC BY-SA 4.0",
        "visualisations": {
            "split_map": "previews/split-map.png",
            "split_map_satellite": "previews/split-map-satellite.png",
            "label_gallery": "previews/label-gallery.png",
        },
    }


def _write_snapshot_previews(
    manifest: SnapshotManifest, stage: Path, gallery_count: int, seed: int
) -> None:
    """Render the maps and label gallery for a staged snapshot."""
    render_split_map(manifest, stage / manifest["visualisations"]["split_map"])
    render_satellite_split_map(
        manifest,
        stage,
        stage / manifest["visualisations"]["split_map_satellite"],
    )
    render_label_gallery(
        manifest,
        stage,
        stage / manifest["visualisations"]["label_gallery"],
        max_samples=gallery_count,
        seed=seed,
    )


def _format_source_archive_name(aoi: str, source_split: str) -> str:
    """Build the official archive filename for an AOI and source split.

    Args:
        aoi: SpaceNet AOI identifier.
        source_split: Archive split, normally ``train`` or ``test``.

    Returns:
        The conventional SpaceNet archive filename.
    """
    normalized = canonical_aoi(aoi)
    if source_split == "train":
        return f"SN2_buildings_train_{normalized}.tar.gz"
    return f"{normalized}_Test_public.tar.gz"


def _copy_and_hash(source: Path, destination: Path) -> str:
    """Copy a source file and return the SHA-256 digest of its contents.

    Create destination parents as needed and preserve source file metadata.

    Args:
        source: Existing file to copy and hash.
        destination: Path at which to write the copy.

    Returns:
        Lowercase hexadecimal SHA-256 digest of the copied bytes.

    Raises:
        OSError: If the source cannot be read or the destination cannot be written.
    """
    digest = hashlib.sha256()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as src, destination.open("wb") as dst:
        while chunk := src.read(_CHUNK_SIZE):
            digest.update(chunk)
            dst.write(chunk)
    shutil.copystat(source, destination)
    return digest.hexdigest()
