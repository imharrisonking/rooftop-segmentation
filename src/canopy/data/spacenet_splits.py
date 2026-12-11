"""Projected spatial grouping and deterministic SpaceNet subset selection."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from pathlib import Path

import rasterio
from rasterio.crs import CRS
from rasterio.warp import transform_bounds

from canopy.data.spacenet_manifest import ExcludedTile, SplitName
from canopy.data.spacenet_tiles import (
    SpaceNetPreparationError,
    TileMetadata,
    TileSource,
)


def resolve_snapshot_crs(source: TileSource) -> tuple[CRS, CRS]:
    """Use the first paired image to establish the common image and split CRSs."""
    with rasterio.open(source.image_path) as image:
        source_crs = image.crs
        if source_crs is None:
            raise SpaceNetPreparationError(f"{source.image_path} has no CRS")
        return source_crs, _derive_metric_crs(source_crs, image.bounds)


def partition_tiles_by_eligibility(
    pairs: Sequence[TileSource],
    block_size_m: float,
    guard_band_m: float,
    image_crs: CRS,
    split_crs: CRS,
) -> tuple[list[TileMetadata], list[ExcludedTile]]:
    """Separate eligible tiles from those outside their spatial block interior."""
    metadata: list[TileMetadata] = []
    excluded_tiles: list[ExcludedTile] = []
    for source in pairs:
        tile = _inspect_tile_for_split(
            source, block_size_m, guard_band_m, image_crs, split_crs
        )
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
    return metadata, excluded_tiles


def _inspect_tile_for_split(
    source: TileSource,
    block_size_m: float,
    guard_band_m: float,
    expected_crs: CRS,
    split_crs: CRS,
) -> TileMetadata:
    """Validate the RGB image and determine its spatial block eligibility."""
    with rasterio.open(source.image_path) as image:
        if image.count != 3:
            raise SpaceNetPreparationError(
                f"{source.image_path} has {image.count} bands; the initial "
                "preparation pipeline requires a 3-band RGB product"
            )
        source_crs = image.crs
        if source_crs is None:
            raise SpaceNetPreparationError(f"{source.image_path} has no CRS")
        if source_crs != expected_crs:
            raise SpaceNetPreparationError(
                f"All selected imagery must share one CRS; {source.image_path} "
                f"uses {source_crs}, expected {expected_crs}"
            )
        metric_bounds = transform_bounds(source_crs, split_crs, *image.bounds)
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

        # With a positive guard band, tiles near a block edge are omitted so
        # crops cannot straddle split boundaries. With guard_band_m == 0, every
        # tile is assigned to the block containing its centroid instead of
        # dropping tiles that straddle a grid line.
        if guard_band_m == 0:
            eligible = True
        else:
            eligible = (
                left_m >= cell_left + guard_band_m
                and bottom_m >= cell_bottom + guard_band_m
                and right_m <= cell_right - guard_band_m
                and top_m <= cell_top - guard_band_m
            )
        return TileMetadata(
            source=source,
            crs=source_crs,
            transform=image.transform,
            width=image.width,
            height=image.height,
            split_crs=split_crs,
            bounds_m=metric_bounds,
            cell=(cell_x, cell_y),
            cell_bounds=cell_bounds,
            eligible=eligible,
        )


def _count_tile_annotations(label_path: Path) -> int:
    """Count non-empty building features in a tile's GeoJSON file."""
    try:
        collection = json.loads(label_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise SpaceNetPreparationError(
            f"Cannot read GeoJSON {label_path}: {error}"
        ) from error
    if not isinstance(collection, dict):
        return 0
    kind = collection.get("type")
    if kind == "FeatureCollection":
        features = collection.get("features", [])
        if not isinstance(features, list):
            return 0
        return sum(
            isinstance(feature, dict) and feature.get("geometry") is not None
            for feature in features
        )
    if kind == "Feature":
        return int(collection.get("geometry") is not None)
    return 0


def _cell_hash(seed: int, cell: tuple[int, int]) -> str:
    """Return a stable, Python-version-independent hash for one spatial block."""
    return hashlib.sha256(f"{seed}:{cell[0]}:{cell[1]}".encode()).hexdigest()


def _distribute_across_strata(total: int, strata_count: int) -> list[int]:
    """Spread an integer count evenly across ordered strata."""
    return [
        round((index + 1) * total / strata_count) - round(index * total / strata_count)
        for index in range(strata_count)
    ]


def assign_spatial_splits(
    metadata: list[TileMetadata],
    seed: int,
    validation_fraction: float,
    test_fraction: float,
) -> dict[tuple[int, int], SplitName]:
    """Assign complete spatial blocks to splits, stratified by building density.

    Order spatial blocks by mean building annotations per tile (with a stable
    seed-based tie-breaker), partition them into contiguous density strata, and
    assign blocks within each stratum using deterministic hash ordering. This
    keeps whole neighborhoods together while giving train, validation, and test
    a representative mix of sparse and dense areas.

    Args:
        metadata: Eligible tile metadata containing distinct spatial blocks.
        seed: Value used to deterministically order spatial blocks.
        validation_fraction: Target share of blocks assigned to validation.
        test_fraction: Target share of blocks assigned to test.

    Returns:
        A mapping from spatial block coordinates to split names.

    Raises:
        SpaceNetPreparationError: If fewer than three eligible blocks exist.
    """
    tiles_by_cell: dict[tuple[int, int], list[TileMetadata]] = {}
    for tile in metadata:
        tiles_by_cell.setdefault(tile.cell, []).append(tile)
    cells = sorted(tiles_by_cell)
    if len(cells) < 3:
        raise SpaceNetPreparationError(
            "At least three eligible spatial blocks are required for non-empty "
            "train/validation/test splits; found "
            f"{len(cells)}. Use a broader subset, adjust --block-size-m, or "
            "reduce --guard-band-m."
        )

    cell_density = {
        cell: (
            sum(_count_tile_annotations(tile.source.label_path) for tile in cell_tiles)
            / len(cell_tiles)
        )
        for cell, cell_tiles in tiles_by_cell.items()
    }
    cells.sort(key=lambda cell: (cell_density[cell], _cell_hash(seed, cell)))

    test_count = max(1, round(len(cells) * test_fraction))
    validation_count = max(1, round(len(cells) * validation_fraction))
    if test_count + validation_count >= len(cells):
        test_count = 1
        validation_count = 1

    strata_count = max(1, min(len(cells) // 3, validation_count, test_count))
    stratum_sizes = _distribute_across_strata(len(cells), strata_count)
    stratum_validation = _distribute_across_strata(validation_count, strata_count)
    stratum_test = _distribute_across_strata(test_count, strata_count)

    assignment: dict[tuple[int, int], SplitName] = {}
    cursor = 0
    for size, val_quota, test_quota in zip(
        stratum_sizes, stratum_validation, stratum_test, strict=True
    ):
        stratum = sorted(
            cells[cursor : cursor + size],
            key=lambda cell: _cell_hash(seed, cell),
        )
        cursor += size
        train_quota = size - val_quota - test_quota
        for index, cell in enumerate(stratum):
            if index < train_quota:
                assignment[cell] = "train"
            elif index < train_quota + val_quota:
                assignment[cell] = "validation"
            else:
                assignment[cell] = "test"
    return assignment


def _derive_metric_crs(
    source_crs: CRS, bounds: tuple[float, float, float, float]
) -> CRS:
    """Return a suitable projected CRS for metre-based spatial grouping.

    Keep an already projected metre CRS; otherwise derive the local UTM zone
    from the center of the source bounds.

    Args:
        source_crs: CRS in which the source bounds are expressed.
        bounds: Source bounds in left, bottom, right, top order.

    Returns:
        The source CRS if it is metre-based, or the corresponding local UTM CRS.

    Raises:
        SpaceNetPreparationError: If the location is outside the UTM latitude
            range supported by this workflow.
    """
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


def select_tile_subset(
    metadata: list[TileMetadata],
    assignments: dict[tuple[int, int], SplitName],
    max_tiles: int | None,
    seed: int,
) -> list[TileMetadata]:
    """Choose a deterministic, spatially stratified subset of eligible tiles.

    Allocate the requested sample count across splits, then round-robin across
    spatial blocks within each split to avoid concentrating the subset in one
    block.

    Args:
        metadata: Eligible tiles to choose from.
        assignments: Split name for each tile's spatial block.
        max_tiles: Maximum number of tiles, or ``None`` to keep all tiles.
        seed: Value used to produce stable selection order.

    Returns:
        Selected tiles sorted by stable tile identifier.

    Raises:
        SpaceNetPreparationError: If a requested subset cannot represent all
            splits or has fewer than three tiles.
    """
    if max_tiles is None or max_tiles >= len(metadata):
        return metadata
    if max_tiles < 3:
        raise SpaceNetPreparationError(
            "--max-tiles must be at least three so each split is represented"
        )

    splits: tuple[SplitName, ...] = ("train", "validation", "test")
    grouped = {
        split: [tile for tile in metadata if assignments[tile.cell] == split]
        for split in splits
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
