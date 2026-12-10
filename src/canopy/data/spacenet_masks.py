"""Read SpaceNet building annotations and write aligned footprint masks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal, TypedDict, cast

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.features import rasterize
from rasterio.warp import transform_geom

from canopy.data.spacenet_tiles import SpaceNetPreparationError, TileMetadata

_CHUNK_SIZE = 1024 * 1024


type LinearRing = list[list[float]]


class Polygon(TypedDict):
    """GeoJSON polygon with an exterior ring and optional holes."""

    type: Literal["Polygon"]
    coordinates: list[LinearRing]


class MultiPolygon(TypedDict):
    """GeoJSON geometry containing multiple polygons."""

    type: Literal["MultiPolygon"]
    coordinates: list[list[LinearRing]]


def _read_geojson_crs(collection: dict[str, object], label_path: Path) -> CRS:
    """Read a GeoJSON CRS declaration, defaulting to RFC 7946 coordinates.

    Args:
        collection: Parsed GeoJSON object containing an optional legacy CRS.
        label_path: Source path used to identify invalid declarations.

    Returns:
        The declared CRS, or EPSG:4326 when the legacy member is absent.

    Raises:
        SpaceNetPreparationError: If a present CRS declaration is invalid or
            cannot be interpreted.
    """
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


def _read_projected_footprints(
    label_path: Path,
    destination_crs: CRS,
) -> list[Polygon | MultiPolygon]:
    """Load polygon annotations and reproject them to the image CRS.

    Features without geometries are ignored. Polygon and multipolygon features
    are retained before rasterization.

    Args:
        label_path: GeoJSON file containing the source annotations.
        destination_crs: CRS to which annotation geometries are transformed.

    Returns:
        Reprojected GeoJSON geometries, one per retained annotation.

    Raises:
        SpaceNetPreparationError: If the file is unreadable, malformed, contains
            unsupported geometries, or cannot be transformed.
    """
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

    source_crs = _read_geojson_crs(collection, label_path)
    geometries: list[Polygon | MultiPolygon] = []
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
        try:
            projected = transform_geom(source_crs, destination_crs, geometry)
            geometries.append(cast(Polygon | MultiPolygon, projected))
        except Exception as error:
            raise SpaceNetPreparationError(
                f"Cannot transform a footprint in {label_path} from "
                f"{source_crs} to {destination_crs}: {error}"
            ) from error
    return geometries


def write_footprint_mask(
    tile: TileMetadata, label_path: Path, destination: Path
) -> tuple[str, str, int, int]:
    """Rasterize one tile's building labels and write its aligned mask.

    The mask uses 1 for buildings, 0 for observed background, and 255 for
    image nodata. The returned checksums cover the source labels and output
    mask respectively.

    Args:
        tile: Image metadata and source paths for the tile.
        label_path: GeoJSON annotations to rasterize.
        destination: Output path for the one-band mask GeoTIFF.

    Returns:
        Label checksum, mask checksum, annotation count, and foreground pixel
        count, in that order.

    Raises:
        SpaceNetPreparationError: If the image has no valid pixels, labels do
            not rasterize onto valid image pixels, or rasterization fails.
        OSError: If inputs cannot be read or the mask cannot be written.
    """
    geometries = _read_projected_footprints(label_path, tile.crs)
    annotation_count = len(geometries)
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
    """Compute the SHA-256 digest of a file without loading it all at once.

    Args:
        path: File to read.

    Returns:
        Lowercase hexadecimal SHA-256 digest.

    Raises:
        OSError: If the file cannot be opened or read.
    """
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()
