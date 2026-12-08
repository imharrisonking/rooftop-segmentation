# SpaceNet 2 Paris smoke fixture

This small fixture contains four original SpaceNet 2 AOI 3 Paris training image/label pairs. It is included so tests exercise actual filenames, imagery, GeoJSON CRS declarations, building polygons and raster values without downloading the full 5.3 GB Paris archive.

The original files are stored, byte-for-byte, in `smoke-data.zip` with `PS-RGB/` and `geojson_buildings/` paths. The test extracts them into a temporary directory before running the CLI.

## Attribution and license

SpaceNet Dataset by SpaceNet Partners. The SpaceNet dataset is licensed under [Creative Commons Attribution-ShareAlike 4.0 International](https://creativecommons.org/licenses/by-sa/4.0/). The source page is [SpaceNet 2: Building Detection v2](https://spacenet.ai/spacenet-buildings-dataset-v2/).

Citation: Van Etten, A., Lindenbaum, D., & Bacastow, T. (2018). *SpaceNet: A Remote Sensing Dataset and Challenge Series*. arXiv:1807.01232. https://arxiv.org/abs/1807.01232

## Source objects and checksums

All objects are from `s3://spacenet-dataset/spacenet/SN2_buildings/train/AOI_3_Paris/`. The public HTTPS object URLs and SHA-256 checksums are listed below. The raster files are unchanged source GeoTIFFs; the GeoJSON files are unchanged source annotations.

| Tile | Source object | SHA-256 |
| --- | --- | --- |
| `img100` | `PS-RGB/SN2_buildings_train_AOI_3_Paris_PS-RGB_img100.tif` | `3498b027019c21d15a09cb3afb08059c69ca933481ddde1cf3e8df3ea482af8a` |
| `img100` | `geojson_buildings/SN2_buildings_train_AOI_3_Paris_geojson_buildings_img100.geojson` | `3d703eff4e36621fb06e9e4c5593b6936394c108f88d4d19838314b328b8ef71` |
| `img300` | `PS-RGB/SN2_buildings_train_AOI_3_Paris_PS-RGB_img300.tif` | `e0a57ac9c75a32525ab524a50a167dc673e7469f319da8aebfa628d4d22a8d9a` |
| `img300` | `geojson_buildings/SN2_buildings_train_AOI_3_Paris_geojson_buildings_img300.geojson` | `4d29dca0d40446a6ed157b443fa92947855a8e7eac82f8fa33b653c69dd539a9` |
| `img1000` | `PS-RGB/SN2_buildings_train_AOI_3_Paris_PS-RGB_img1000.tif` | `4ee42698fc4e8e27f1e8938eaa560fe4f1e5dd9dc40b81c5c9b0bb6d22a00728` |
| `img1000` | `geojson_buildings/SN2_buildings_train_AOI_3_Paris_geojson_buildings_img1000.geojson` | `c99acb365ded24cee9003aae9168a8c0422e8b08db002e8fb94ad7b3dcb776a6` |
| `img1648` | `PS-RGB/SN2_buildings_train_AOI_3_Paris_PS-RGB_img1648.tif` | `fcd406baffb2f4c393ea245b9fc03c4d3863f012c5cdb8acd94767ffb38d7c7d` |
| `img1648` | `geojson_buildings/SN2_buildings_train_AOI_3_Paris_geojson_buildings_img1648.geojson` | `bcebecfb8982d64968ff49fa3a5538c7d4232c01068c668725bbb0cdde629eb5` |

The test checks these checksums before processing the fixture. The four tiles cover three spatial groups; this subset is for data-pipeline smoke tests only, not for model training or evaluation.
