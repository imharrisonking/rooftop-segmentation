import hashlib
import json

import numpy as np
import rasterio
from rasterio.transform import from_bounds, from_origin
from rasterio.warp import transform

from canopy.cli import main
from canopy.data.spacenet2 import SpaceNetPreparationError, prepare_spacenet2


def _tile_pair(
    images_dir, labels_dir, image_index, left, *, empty=False, explicit_crs=False
):
    tile_id = f"AOI_3_Paris_img{image_index}"
    image_path = images_dir / f"PS-RGB_AOI_3_Paris_img{image_index}.tif"
    transform_affine = from_origin(left, 900, 10, 10)
    profile = {
        "driver": "GTiff",
        "width": 10,
        "height": 10,
        "count": 3,
        "dtype": "uint8",
        "crs": "EPSG:32631",
        "transform": transform_affine,
    }
    with rasterio.open(image_path, "w", **profile) as image:
        image.write(np.full((3, 10, 10), 120, dtype=np.uint8))
        valid = np.full((10, 10), 255, dtype=np.uint8)
        valid[3, 3] = 0
        image.write_mask(valid)

    features = []
    if not empty:
        polygon_x = [left + 20, left + 60, left + 60, left + 20, left + 20]
        polygon_y = [840, 840, 880, 880, 840]
        if explicit_crs:
            ring = list(zip(polygon_x, polygon_y, strict=True))
        else:
            longitude, latitude = transform(
                "EPSG:32631", "EPSG:4326", polygon_x, polygon_y
            )
            ring = list(zip(longitude, latitude, strict=True))
        features.append(
            {
                "type": "Feature",
                "properties": {"building_id": str(image_index)},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [ring],
                },
            }
        )

    label_path = labels_dir / f"buildings_AOI_3_Paris_img{image_index}.geojson"
    document = {"type": "FeatureCollection", "features": features}
    if explicit_crs:
        document["crs"] = {
            "type": "name",
            "properties": {"name": "EPSG:32631"},
        }
    label_path.write_text(
        json.dumps(document),
        encoding="utf-8",
    )
    return tile_id, image_path, label_path


def _create_sources(tmp_path):
    images_dir = tmp_path / "source-images"
    labels_dir = tmp_path / "source-labels"
    images_dir.mkdir()
    labels_dir.mkdir()
    pairs = [
        _tile_pair(images_dir, labels_dir, 1, 100, explicit_crs=True),
        _tile_pair(images_dir, labels_dir, 2, 1100),
        _tile_pair(images_dir, labels_dir, 3, 2100, empty=True),
    ]
    return images_dir, labels_dir, pairs


def _prepare(images_dir, labels_dir, output_dir):
    return prepare_spacenet2(
        images_dir,
        labels_dir,
        output_dir,
        aoi="AOI_3_Paris",
        block_size_m=1000,
        guard_band_m=50,
        seed=7,
    )


def test_prepare_spacenet2_reprojects_labels_and_preserves_nodata(tmp_path):
    images_dir, labels_dir, pairs = _create_sources(tmp_path)
    output_dir = tmp_path / "snapshot"

    manifest = _prepare(images_dir, labels_dir, output_dir)

    assert manifest["schema_version"] == 1
    assert manifest["aoi"] == "AOI_3_Paris"
    assert (
        manifest["snapshot_id"]
        == _prepare(images_dir, labels_dir, tmp_path / "same-content-snapshot")[
            "snapshot_id"
        ]
    )
    assert {sample["split"] for sample in manifest["samples"]} == {
        "train",
        "validation",
        "test",
    }
    assert len({sample["spatial_group"] for sample in manifest["samples"]}) == 3

    samples = {sample["tile_id"]: sample for sample in manifest["samples"]}
    for tile_id, _, source_label in pairs:
        sample = samples[tile_id]
        assert sample["labels_sha256"]
        assert sample["mask_sha256"]
        assert (
            sample["labels_sha256"]
            == hashlib.sha256(source_label.read_bytes()).hexdigest()
        )
        assert (output_dir / sample["image"]).is_file()
        assert (output_dir / sample["labels"]).is_file()
        assert (output_dir / sample["mask"]).is_file()
        assert (
            sample["mask_sha256"]
            == hashlib.sha256((output_dir / sample["mask"]).read_bytes()).hexdigest()
        )

    building = samples["AOI_3_Paris_img1"]
    with (
        rasterio.open(output_dir / building["image"]) as image,
        rasterio.open(output_dir / building["mask"]) as mask,
    ):
        assert image.crs == mask.crs
        assert image.transform == mask.transform
        values = mask.read(1)
        assert set(np.unique(values)) == {0, 1, 255}
        assert (
            values[3, 3] == 255
        )  # source imagery nodata remains distinct from background
        assert building["building_pixels"] == 15

    empty = samples["AOI_3_Paris_img3"]
    assert empty["annotation_count"] == 0
    assert empty["building_pixels"] == 0
    with rasterio.open(output_dir / empty["mask"]) as mask:
        valid = mask.read(1)
        assert np.count_nonzero(valid == 1) == 0
        assert np.count_nonzero(valid == 0) > 0
        assert np.count_nonzero(valid == 255) == 1

    assert (output_dir / manifest["visualisations"]["split_map"]).stat().st_size > 0
    assert (output_dir / manifest["visualisations"]["label_gallery"]).stat().st_size > 0


def test_prepare_spacenet2_rejects_missing_labels_without_partial_snapshot(tmp_path):
    images_dir, labels_dir, pairs = _create_sources(tmp_path)
    pairs[0][2].unlink()
    output_dir = tmp_path / "incomplete-snapshot"

    try:
        _prepare(images_dir, labels_dir, output_dir)
    except SpaceNetPreparationError as error:
        assert "Missing GeoJSON labels" in str(error)
    else:
        raise AssertionError("missing labels should not silently become background")

    assert not output_dir.exists()


def test_prepare_spacenet2_excludes_guard_band_tiles(tmp_path):
    images_dir, labels_dir, _ = _create_sources(tmp_path)
    _tile_pair(images_dir, labels_dir, 4, 930)

    manifest = _prepare(images_dir, labels_dir, tmp_path / "guarded-snapshot")

    assert len(manifest["samples"]) == 3
    assert manifest["excluded_tiles"] == [
        {
            "tile_id": "AOI_3_Paris_img4",
            "reason": "spatial_guard_band",
            "source_image": "PS-RGB_AOI_3_Paris_img4.tif",
            "source_labels": "buildings_AOI_3_Paris_img4.geojson",
            "spatial_group": "x0_y0",
            "cell_bounds_m": [0, 0, 1000, 1000],
            "bounds_m": [930, 800, 1030, 900],
        }
    ]


def test_prepare_spacenet2_max_tiles_keeps_every_spatial_split(tmp_path):
    images_dir, labels_dir, _ = _create_sources(tmp_path)
    _tile_pair(images_dir, labels_dir, 4, 120)
    _tile_pair(images_dir, labels_dir, 5, 1120)
    _tile_pair(images_dir, labels_dir, 6, 2120)

    first = prepare_spacenet2(
        images_dir,
        labels_dir,
        tmp_path / "sampled-snapshot",
        aoi="AOI_3_Paris",
        block_size_m=1000,
        guard_band_m=50,
        seed=7,
        max_tiles=3,
    )
    second = prepare_spacenet2(
        images_dir,
        labels_dir,
        tmp_path / "sampled-snapshot-again",
        aoi="AOI_3_Paris",
        block_size_m=1000,
        guard_band_m=50,
        seed=7,
        max_tiles=3,
    )

    assert len(first["samples"]) == 3
    assert {sample["split"] for sample in first["samples"]} == {
        "train",
        "validation",
        "test",
    }
    assert [sample["tile_id"] for sample in first["samples"]] == [
        sample["tile_id"] for sample in second["samples"]
    ]


def test_prepare_spacenet2_cli_reports_snapshot_paths(tmp_path, monkeypatch, capsys):
    images_dir, labels_dir, _ = _create_sources(tmp_path)
    output_dir = tmp_path / "cli-snapshot"
    monkeypatch.setattr(
        "sys.argv",
        [
            "canopy",
            "prepare-spacenet2",
            "--images-dir",
            str(images_dir),
            "--labels-dir",
            str(labels_dir),
            "--output-dir",
            str(output_dir),
            "--aoi",
            "AOI_3_Paris",
            "--block-size-m",
            "1000",
            "--guard-band-m",
            "50",
        ],
    )

    assert main() == 0
    output = capsys.readouterr().out
    assert "Prepared 3 tiles for AOI_3_Paris" in output
    assert "train=" in output and "validation=" in output and "test=" in output
    assert (output_dir / "manifest.json").is_file()


def test_prepare_spacenet2_uses_local_utm_for_geographic_images(tmp_path):
    images_dir = tmp_path / "geographic-images"
    labels_dir = tmp_path / "geographic-labels"
    images_dir.mkdir()
    labels_dir.mkdir()

    for image_index, center_x in enumerate((502500, 507500, 512500), start=20):
        center_y = 5432500
        xs = [center_x - 50, center_x + 50, center_x + 50, center_x - 50]
        ys = [center_y - 50, center_y - 50, center_y + 50, center_y + 50]
        longitude, latitude = transform("EPSG:32631", "EPSG:4326", xs, ys)
        west, east = min(longitude), max(longitude)
        south, north = min(latitude), max(latitude)

        image_path = images_dir / f"PS-RGB_AOI_3_Paris_img{image_index}.tif"
        with rasterio.open(
            image_path,
            "w",
            driver="GTiff",
            width=100,
            height=100,
            count=3,
            dtype="uint8",
            crs="EPSG:4326",
            transform=from_bounds(west, south, east, north, 100, 100),
        ) as image:
            image.write(np.full((3, 100, 100), 90, dtype=np.uint8))

        ring = [
            [west + (east - west) * 0.2, south + (north - south) * 0.2],
            [west + (east - west) * 0.8, south + (north - south) * 0.2],
            [west + (east - west) * 0.8, south + (north - south) * 0.8],
            [west + (east - west) * 0.2, south + (north - south) * 0.8],
            [west + (east - west) * 0.2, south + (north - south) * 0.2],
        ]
        label_path = labels_dir / f"buildings_AOI_3_Paris_img{image_index}.geojson"
        label_path.write_text(
            json.dumps(
                {
                    "type": "FeatureCollection",
                    "crs": {
                        "type": "name",
                        "properties": {"name": "urn:ogc:def:crs:OGC:1.3:CRS84"},
                    },
                    "features": [
                        {
                            "type": "Feature",
                            "properties": {},
                            "geometry": {"type": "Polygon", "coordinates": [ring]},
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )

    manifest = prepare_spacenet2(
        images_dir,
        labels_dir,
        tmp_path / "geographic-snapshot",
        aoi="AOI_3_Paris",
        block_size_m=5000,
        guard_band_m=200,
        seed=3,
    )

    assert manifest["crs"] == "EPSG:4326"
    assert manifest["split_crs"] == "EPSG:32631"
    assert len({sample["spatial_group"] for sample in manifest["samples"]}) == 3
    for sample in manifest["samples"]:
        with rasterio.open(tmp_path / "geographic-snapshot" / sample["mask"]) as mask:
            assert mask.crs.to_epsg() == 4326
            assert np.count_nonzero(mask.read(1) == 1) > 0
