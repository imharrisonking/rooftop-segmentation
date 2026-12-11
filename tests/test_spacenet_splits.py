"""Unit coverage for centroid guard-band handling and density-stratified splits."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin

from canopy.data.spacenet_splits import (
    assign_spatial_splits,
    partition_tiles_by_eligibility,
)
from canopy.data.spacenet_tiles import TileMetadata, TileSource


def _write_geojson(path: Path, polygon_count: int) -> None:
    """Write a minimal valid GeoJSON FeatureCollection with N dummy polygons."""
    features = [
        {
            "type": "Feature",
            "properties": {"id": index},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0]]],
            },
        }
        for index in range(polygon_count)
    ]
    path.write_text(
        json.dumps({"type": "FeatureCollection", "features": features}),
        encoding="utf-8",
    )


def _write_metric_tile(path: Path, *, left_m: float, top_m: float) -> None:
    """Write a tiny 3-band GeoTIFF in EPSG:32631 covering 200 m x 200 m."""
    transform = from_origin(left_m, top_m, 20.0, 20.0)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=10,
        width=10,
        count=3,
        dtype="uint8",
        crs=CRS.from_epsg(32631),
        transform=transform,
    ) as dataset:
        dataset.write(np.ones((3, 10, 10), dtype=np.uint8))


def test_zero_guard_band_assigns_seam_crossing_tiles_by_centroid(
    tmp_path: Path,
) -> None:
    """Keep tiles straddling a grid line at guard_band_m=0; exclude them at >0."""
    # Grid line at x = 1000 m. Tile spans [950, 1150], so its centroid is 1050 m
    # (block x=1) while its left edge crosses into block x=0.
    image_path = tmp_path / "tile.tif"
    label_path = tmp_path / "tile.geojson"
    _write_metric_tile(image_path, left_m=950.0, top_m=500.0)
    _write_geojson(label_path, polygon_count=3)
    pair = TileSource("AOI_3_Paris_img1", image_path, label_path)
    crs = CRS.from_epsg(32631)

    eligible_zero, excluded_zero = partition_tiles_by_eligibility(
        [pair], block_size_m=1000.0, guard_band_m=0.0, image_crs=crs, split_crs=crs
    )
    eligible_guarded, excluded_guarded = partition_tiles_by_eligibility(
        [pair], block_size_m=1000.0, guard_band_m=10.0, image_crs=crs, split_crs=crs
    )

    assert len(eligible_zero) == 1
    assert eligible_zero[0].cell == (1, 0)
    assert excluded_zero == []
    assert eligible_guarded == []
    assert len(excluded_guarded) == 1


def test_density_stratified_splits_balance_sparse_and_dense_blocks(
    tmp_path: Path,
) -> None:
    """Spread sparse and dense blocks across train, validation, and test."""
    crs = CRS.from_epsg(32631)
    metadata: list[TileMetadata] = []
    # Build 20 distinct 1 km blocks: 10 sparse (0 buildings) and 10 dense (50 buildings).
    for block_index in range(20):
        label_path = tmp_path / f"block_{block_index}.geojson"
        polygon_count = 0 if block_index < 10 else 50
        _write_geojson(label_path, polygon_count=polygon_count)
        cell = (block_index, 0)
        left = float(block_index * 1000)
        metadata.append(
            TileMetadata(
                source=TileSource(
                    f"AOI_3_Paris_img{block_index}",
                    tmp_path / f"block_{block_index}.tif",
                    label_path,
                ),
                crs=crs,
                transform=from_origin(left, 1000.0, 1.0, 1.0),
                width=10,
                height=10,
                split_crs=crs,
                bounds_m=(left, 0.0, left + 200.0, 200.0),
                cell=cell,
                cell_bounds=(left, 0.0, left + 1000.0, 1000.0),
                eligible=True,
            )
        )

    first = assign_spatial_splits(
        metadata, seed=42, validation_fraction=0.15, test_fraction=0.15
    )
    second = assign_spatial_splits(
        metadata, seed=42, validation_fraction=0.15, test_fraction=0.15
    )
    assert first == second

    for split in ("train", "validation", "test"):
        split_blocks = [cell for cell, name in first.items() if name == split]
        sparse_blocks = [cell for cell in split_blocks if cell[0] < 10]
        dense_blocks = [cell for cell in split_blocks if cell[0] >= 10]
        assert sparse_blocks, f"{split} split should contain sparse blocks"
        assert dense_blocks, f"{split} split should contain dense blocks"
