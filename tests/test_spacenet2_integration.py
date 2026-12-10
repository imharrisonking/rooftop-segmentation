"""Integration coverage using a small real SpaceNet 2 subset."""

import hashlib
import json
import os
import shutil
import subprocess
from argparse import Namespace
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
import rasterio

from canopy import cli

SMOKE_SAMPLE_SHA256 = {
    "PS-RGB/SN2_buildings_train_AOI_3_Paris_PS-RGB_img100.tif": "3498b027019c21d15a09cb3afb08059c69ca933481ddde1cf3e8df3ea482af8a",
    "geojson_buildings/SN2_buildings_train_AOI_3_Paris_geojson_buildings_img100.geojson": "3d703eff4e36621fb06e9e4c5593b6936394c108f88d4d19838314b328b8ef71",
    "PS-RGB/SN2_buildings_train_AOI_3_Paris_PS-RGB_img300.tif": "e0a57ac9c75a32525ab524a50a167dc673e7469f319da8aebfa628d4d22a8d9a",
    "geojson_buildings/SN2_buildings_train_AOI_3_Paris_geojson_buildings_img300.geojson": "4d29dca0d40446a6ed157b443fa92947855a8e7eac82f8fa33b653c69dd539a9",
    "PS-RGB/SN2_buildings_train_AOI_3_Paris_PS-RGB_img1000.tif": "4ee42698fc4e8e27f1e8938eaa560fe4f1e5dd9dc40b81c5c9b0bb6d22a00728",
    "geojson_buildings/SN2_buildings_train_AOI_3_Paris_geojson_buildings_img1000.geojson": "c99acb365ded24cee9003aae9168a8c0422e8b08db002e8fb94ad7b3dcb776a6",
    "PS-RGB/SN2_buildings_train_AOI_3_Paris_PS-RGB_img1648.tif": "fcd406baffb2f4c393ea245b9fc03c4d3863f012c5cdb8acd94767ffb38d7c7d",
    "geojson_buildings/SN2_buildings_train_AOI_3_Paris_geojson_buildings_img1648.geojson": "bcebecfb8982d64968ff49fa3a5538c7d4232c01068c668725bbb0cdde629eb5",
}
EXPECTED_BUILDINGS = {100: 27, 300: 47, 1000: 44, 1648: 39}
EXPECTED_BUILDING_PIXELS = {100: 41572, 300: 63480, 1000: 75074, 1648: 75993}
EXPECTED_SPLITS = {100: "train", 300: "test", 1000: "validation", 1648: "validation"}


@pytest.mark.integration
def test_real_spacenet2_smoke_subset(tmp_path: Path) -> None:
    """Run the preparation CLI against checksum-pinned real SpaceNet tiles."""
    external_root = os.environ.get("CANOPY_SPACENET_SMOKE_DIR")
    if external_root:
        source_root = Path(external_root)
    else:
        archive_path = (
            Path(__file__).parent
            / "fixtures"
            / "spacenet2"
            / "paris-tiny"
            / "smoke-data.zip"
        )
        source_root = tmp_path / "spacenet2-paris-smoke"
        with ZipFile(archive_path) as archive:
            root = source_root.resolve()
            for member in archive.infolist():
                assert (source_root / member.filename).resolve().is_relative_to(root)
            archive.extractall(source_root)

    images_dir = source_root / "PS-RGB"
    labels_dir = source_root / "geojson_buildings"
    if not images_dir.is_dir() or not labels_dir.is_dir():
        pytest.fail(
            "The SpaceNet smoke fixture is incomplete. See "
            "tests/fixtures/spacenet2/paris-tiny/README.md"
        )

    for relative_path, expected_sha256 in SMOKE_SAMPLE_SHA256.items():
        path = source_root / relative_path
        assert path.is_file(), f"Missing real SpaceNet smoke file: {path}"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected_sha256

    output_dir = tmp_path / "paris-smoke-snapshot"
    config_path = (
        Path(__file__).parents[1]
        / "configs"
        / "experiments"
        / "spacenet2-unet-smoke.toml"
    )
    executable = shutil.which("canopy")
    assert executable is not None, "Install Canopy with uv before running this test"
    result = subprocess.run(
        [
            executable,
            "prepare-spacenet2",
            "--config",
            str(config_path),
            "--images-dir",
            str(images_dir),
            "--labels-dir",
            str(labels_dir),
            "--output-dir",
            str(output_dir),
            "--aoi",
            "AOI_3_Paris",
            "--seed",
            "42",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))

    assert manifest["crs"] == "EPSG:4326"
    assert manifest["split_crs"] == "EPSG:32631"
    assert manifest["preparation"]["spatial_split"]["guard_band_m"] == 200.0
    assert len({sample["spatial_group"] for sample in manifest["samples"]}) == 3

    for sample in manifest["samples"]:
        image_index = int(sample["tile_id"].rsplit("img", 1)[1])
        assert sample["annotation_count"] == EXPECTED_BUILDINGS[image_index]
        assert sample["building_pixels"] == EXPECTED_BUILDING_PIXELS[image_index]
        assert sample["split"] == EXPECTED_SPLITS[image_index]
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
    assert (output_dir / manifest["visualisations"]["split_map_satellite"]).is_file()
    assert (output_dir / manifest["visualisations"]["label_gallery"]).is_file()
    assert "Prepared 4 tiles for AOI_3_Paris" in result.stdout


@pytest.mark.parametrize(
    ("override", "expected"),
    ((None, 0.0), (100.0, 100.0)),
)
def test_prepare_cli_uses_experiment_guard_band(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    override: float | None,
    expected: float,
) -> None:
    """Use dataset.guard_band_m unless the caller explicitly overrides it."""
    config_path = (
        Path(__file__).parents[1]
        / "configs"
        / "experiments"
        / "spacenet2-unet-pilot-128.toml"
    )
    captured: dict[str, object] = {}

    def fake_prepare_spacenet2(**kwargs):
        captured.update(kwargs)
        return {
            "samples": [],
            "aoi": "AOI_3_Paris",
            "snapshot_id": "test-snapshot",
            "visualisations": {
                "split_map": "previews/split-map.png",
                "split_map_satellite": "previews/split-map-satellite.png",
                "label_gallery": "previews/label-gallery.png",
            },
        }

    monkeypatch.setattr(cli, "prepare_spacenet2", fake_prepare_spacenet2)
    args = Namespace(
        images_dir=tmp_path / "images",
        labels_dir=tmp_path / "labels",
        output_dir=tmp_path / "snapshot",
        aoi="AOI_3_Paris",
        image_product="PS-RGB",
        source_split="train",
        block_size_m=5000.0,
        guard_band_m=override,
        validation_fraction=0.15,
        test_fraction=0.15,
        seed=42,
        gallery_count=12,
        max_tiles=128,
        config=config_path,
    )

    assert cli._prepare_spacenet2(args) == 0
    assert captured["guard_band_m"] == expected
