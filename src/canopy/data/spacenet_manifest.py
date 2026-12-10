"""Typed records written to the SpaceNet snapshot manifest."""

from typing import Literal, TypedDict

type SplitName = Literal["train", "validation", "test"]


class TileLocation(TypedDict):
    """Tile and spatial block bounds in the split CRS."""

    tile_id: str
    spatial_group: str
    cell_bounds_m: list[float]
    bounds_m: list[float]


class ExcludedTile(TileLocation):
    """Source tile omitted by spatial grouping."""

    reason: str
    source_image: str
    source_labels: str


class SnapshotSample(TileLocation):
    """A prepared sample with relative file paths and content hashes."""

    aoi: str
    source_split: str
    source_image_name: str
    source_labels_name: str
    split: SplitName
    image: str
    labels: str
    mask: str
    image_sha256: str
    labels_sha256: str
    mask_sha256: str
    annotation_count: int
    building_pixels: int


class SpatialSplit(TypedDict):
    """Rules and settings used to assign geographic splits."""

    method: str
    block_size_m: float
    guard_band_m: float
    guard_band_action: str
    fractions_apply_to: str
    validation_fraction: float
    test_fraction: float
    seed: int


class Rasterization(TypedDict):
    """Mask values and pixel inclusion rule."""

    foreground_value: int
    background_value: int
    nodata_value: int
    pixel_rule: str


class Preparation(TypedDict):
    """Settings and source provenance used to prepare a snapshot."""

    image_product: str
    source_split: str
    source_archive: str
    max_tiles: int | None
    subset_selection: str
    label_crs_default: str
    spatial_split: SpatialSplit
    rasterization: Rasterization


class SnapshotIdentity(TypedDict):
    """Data and settings contributing to the snapshot ID."""

    dataset: str
    aoi: str
    crs: str
    split_crs: str
    preparation: Preparation
    samples: list[SnapshotSample]
    excluded_tiles: list[ExcludedTile]


class SnapshotVisualisations(TypedDict):
    """Snapshot-relative preview paths."""

    split_map: str
    split_map_satellite: str
    label_gallery: str


class SnapshotManifest(SnapshotIdentity):
    """Portable snapshot manifest with identity, attribution and previews."""

    schema_version: int
    snapshot_id: str
    dataset_url: str
    citation: str
    license: str
    visualisations: SnapshotVisualisations
