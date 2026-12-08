"""Optional integration coverage using a small real SpaceNet 2 subset."""

import os
from pathlib import Path

import numpy as np
import pytest
import rasterio

from canopy.data.spacenet2 import prepare_spacenet2


@pytest.mark.integration
def test_real_spacenet2_smoke_subset(tmp_path):
    source_root = Path(
        os.environ.get(
            "CANOPY_SPACENET_SMOKE_DIR", "data/raw-inputs/spacenet2/paris-tiny"
        )
    )
    images_dir = source_root / "PS-RGB"
    labels_dir = source_root / "geojson_buildings"
    if not images_dir.is_dir() or not labels_dir.is_dir():
        pytest.skip(
            "Download the small Paris subset described in README.md or set "
            "CANOPY_SPACENET_SMOKE_DIR to its root"
        )

    output_dir = tmp_path / "paris-smoke-snapshot"
    manifest = prepare_spacenet2(
        images_dir,
        labels_dir,
        output_dir,
        aoi="AOI_3_Paris",
        seed=42,
    )

    assert manifest["crs"] == "EPSG:4326"
    assert manifest["split_crs"] == "EPSG:32631"
    assert {sample["tile_id"] for sample in manifest["samples"]} == {
        "AOI_3_Paris_img100",
        "AOI_3_Paris_img300",
        "AOI_3_Paris_img1000",
        "AOI_3_Paris_img1648",
    }
    assert {sample["split"] for sample in manifest["samples"]} == {
        "train",
        "validation",
        "test",
    }
    assert len({sample["spatial_group"] for sample in manifest["samples"]}) == 3

    for sample in manifest["samples"]:
        assert sample["annotation_count"] > 0
        for key in ("image", "labels", "mask"):
            assert (output_dir / sample[key]).is_file()
        with (
            rasterio.open(output_dir / sample["image"]) as image,
            rasterio.open(output_dir / sample["mask"]) as mask,
        ):
            assert image.count == 3
            assert image.crs.to_epsg() == 4326
            assert mask.crs == image.crs
            assert mask.transform == image.transform
            assert mask.shape == image.shape
            assert 1 in np.unique(mask.read(1))
    assert (output_dir / manifest["visualisations"]["split_map"]).is_file()
    assert (output_dir / manifest["visualisations"]["label_gallery"]).is_file()
