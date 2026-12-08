# Canopy

Canopy is a building footprint segmentation project with a roadmap for area-based solar PV screening. The next phase uses [SpaceNet 2 for footprint segmentation](https://github.com/imharrisonking/canopy/issues/2), followed by a [solar PV screening pilot](https://github.com/imharrisonking/canopy/issues/9).

The original rooftop experiment fine-tuned a ResNet34-backed U-Net on an AWS EC2 GPU using PyTorch and fastai, with progressive resizing and weighted focal loss. This repository includes the original notebooks and 82 manually annotated image tiles from Limehouse, London.

See the [project manual](docs/CONTENTS.md) for how the domains fit together, how results are validated, and where to work next.

## Development setup

Use uv 0.13 or newer. The project uses Python 3.15; uv can install it if needed.

```sh
uv python install 3.15
uv sync --locked
uv run --locked python -c 'import canopy'
uv run --locked ruff format --check .
uv run --locked ruff check .
uv run --locked pytest tests
uv build
```

The Python distribution is `canopy-geo` because `canopy` is already taken on PyPI. In Python, use `import canopy`.

- `src/canopy/`: reusable data preparation, training, evaluation and visualisation code as those features are implemented.
- `tests/`: package smoke test and real SpaceNet integration test. CI downloads a checksum-pinned 10 MB tile subset; no GPU or full dataset is required.
- `notebooks/`: interactive development notebooks that import the same package code as the CLI. The original experiment is in `notebooks/legacy/`.

Enable the repository's pre-commit hook once per clone:

```sh
git config --local core.hooksPath .githooks
```

The hook checks the working tree with Ruff formatting and linting, then runs pytest. GitHub Actions shows the same three checks as named steps on pull requests to `main` and pushes to `main`. Ruff leaves the historical notebooks in `notebooks/legacy/` untouched.

For interactive notebook work, launch JupyterLab from the repository root:

```sh
uv sync --locked --extra notebooks
uv run --locked --extra notebooks jupyter lab
```

## Prepare a SpaceNet 2 snapshot

`canopy prepare-spacenet2` pairs 3-band SpaceNet 2 RGB GeoTIFFs with their per-tile building GeoJSON by AOI and `img` index. It reprojects polygon labels to each image CRS, rasterizes masks on the exact image transform, preserves nodata as mask value `255`, and writes a portable snapshot containing images, source labels, masks, a SHA-256 manifest, a split map, and an image/mask gallery. Spatial blocks are assigned wholly to one split; tiles intersecting the configurable guard band are reported and omitted.

SpaceNet 2's official AOI 3 Paris training archive is 5.3 GB. [Download and license details](https://spacenet.ai/spacenet-buildings-dataset-v2/) are published by SpaceNet; the dataset is CC BY-SA 4.0. For the initial smoke run, fetch a few individual image/label pairs directly from the public S3 object paths rather than downloading that archive:

```sh
root=data/raw-inputs/spacenet2/paris-tiny
base=https://spacenet-dataset.s3.amazonaws.com/spacenet/SN2_buildings/train/AOI_3_Paris
mkdir -p "$root/PS-RGB" "$root/geojson_buildings"
for id in 100 300 1000 1648; do
  image="SN2_buildings_train_AOI_3_Paris_PS-RGB_img${id}.tif"
  labels="SN2_buildings_train_AOI_3_Paris_geojson_buildings_img${id}.geojson"
  curl --fail --location "$base/PS-RGB/$image" --output "$root/PS-RGB/$image"
  curl --fail --location "$base/geojson_buildings/$labels" --output "$root/geojson_buildings/$labels"
done

uv run --locked canopy prepare-spacenet2 \
  --aoi AOI_3_Paris \
  --images-dir "$root/PS-RGB" \
  --labels-dir "$root/geojson_buildings" \
  --output-dir data/spacenet/prepared/paris-tiny-smoke
```

Those four image/label pairs are roughly 10 MB and cover three 5 km spatial blocks, enough for a real-data pairing, reprojection, mask and visualization smoke test. They are **not** enough for model evaluation. The initial implementation has been run on these real Paris tiles; full-AOI inspection of the split and failure cases remains before calling the dataset benchmark-ready.

With the current default block assignment, the four-tile smoke snapshot contains one training tile, one test tile, and two validation tiles. This verifies the pipeline and visuals only; do not train or report model metrics from this tiny sample.

For a complete training snapshot, SpaceNet publishes the full archive. SpaceNet's download page notes an AWS account is required for the advertised dataset download. To download that full Paris archive:

```sh
mkdir -p data/raw-inputs/spacenet2
aws s3 cp \
  s3://spacenet-dataset/spacenet/SN2_buildings/tarballs/SN2_buildings_train_AOI_3_Paris.tar.gz \
  data/raw-inputs/spacenet2/
tar -xzf data/raw-inputs/spacenet2/SN2_buildings_train_AOI_3_Paris.tar.gz \
  -C data/raw-inputs/spacenet2/
```

Then point the command at the extracted 3-band RGB imagery and `geojson/buildings` directories:

Then point the command at the extracted 3-band RGB imagery and `geojson/buildings` directories:

```sh
uv run --locked canopy prepare-spacenet2 \
  --aoi AOI_3_Paris \
  --images-dir /path/to/AOI_3_Paris_Train/PS-RGB \
  --labels-dir /path/to/AOI_3_Paris_Train/geojson/buildings \
  --output-dir data/spacenet/prepared/paris-train-v1 \
  --max-tiles 30
```

The RGB product folder may instead be named `RGB-PanSharpen`; both SpaceNet naming conventions are recognized. `--max-tiles` selects a deterministic, spatially stratified subset from indexed inputs; it limits snapshot preparation, not a tarball download. If source GeoJSON omits a legacy CRS declaration, Canopy treats it as WGS 84 longitude/latitude as specified by RFC 7946. Images must share a CRS and have exactly three bands. Rasterization uses the image CRS and grid; spatial blocks use a projected metre CRS, deriving AOI-local UTM when imagery is geographic. Missing labels, ambiguous tile IDs, CRS mismatches, and tiles intersecting the 200 m guard band are never silently treated as background. Change the 5 km block size or guard band explicitly if the AOI's tiling requires it.

Inspect `manifest.json`, `previews/split-map.png`, and `previews/label-gallery.png` in the output snapshot. The manifest contains source checksums, relative artifact paths, the spatial split, and excluded guard-band tiles. A labelled empty GeoJSON remains a valid all-background sample; a missing GeoJSON is an error. CI fetches the four checksum-pinned real tiles before tests; it does not download the full SpaceNet archive.

Run the real-data smoke check after fetching the four-tile subset:

```sh
uv run --locked pytest -m integration tests/test_spacenet2_integration.py -v
```

The smoke test checks actual SpaceNet filenames, source checksums, CRS, expected annotation and rasterized-pixel counts, and output alignment. CI fetches these four pairs; local pytest uses the ignored cached copy. The initial run checks four Paris tiles across three spatial blocks. Review the saved map and label gallery on a larger AOI subset before treating the default block size and guard band as suitable for model benchmarking.

## Releases

[Release Please](https://github.com/googleapis/release-please) reads Conventional Commits on `main` and opens or updates a release PR with the changelog and version changes. Review and merge that PR to publish a `vMAJOR.MINOR.PATCH` tag and a [GitHub Release](https://github.com/imharrisonking/canopy/releases). This workflow publishes to GitHub only.

The workflow uses the repository's built-in token. GitHub's **Allow GitHub Actions to create and approve pull requests** setting must be enabled under **Settings → Actions → General** for it to open release PRs.

## Export binary rooftop labels (Limehouse experiment)

From the repository root, using Python 3.9 or newer:

```sh
python -m pip install Pillow
python export_roof_masks.py data/masks/s1024_z19/train data/images/s1024_z19/train data/binary-roof-masks
```

The exporter pairs each LabelMe JSON file with its source PNG and checks the image dimensions. It draws the `roof` polygons in the original pixel grid, producing 82 single-channel 1024 × 1024 PNGs (`0` for background, `255` for roof). Three masks have no `roof` polygons. The `edge` and `facade` annotations are excluded from this binary task. The exporter needs no map API calls or GPU. This is a semantic segmentation dataset: touching roofs may merge in the mask.

The committed annotations are all in the historical `train` folder; the repository does not contain a labelled validation set for these tiles. Before reporting model scores, hold out a geographically distinct area and check annotation coverage and visual alignment.

## Original experiments

The original notebooks and their environment files are preserved in [`notebooks/legacy/`](notebooks/legacy/). Those environment files describe the historical experiment. The notebooks are kept for reference and were not ported to Python 3.15. Their code assumes the notebook kernel's working directory is the repository root.

- [`preprocessing.ipynb`](notebooks/legacy/preprocessing.ipynb) downloads OpenStreetMap footprints and matches them to satellite tiles. It experiments with shifting footprints to match Canny-derived image contours and saves diagnostic overlays. The [OpenStreetMap reference image](public/Limehouse_OSM_Screenshot.png) shows the study area.
- [`training.ipynb`](notebooks/legacy/training.ipynb) records a separate four-class pixel segmentation run (background, footprint, boundary and contact) on 256 × 256 inputs. It expects a dataset that the current preprocessing notebook does not produce. The binary masks above are not drop-in inputs for that notebook.

### What the alignment experiment showed

- The saved Canny overlay for tile `262087_174314_19` captures road markings, kerbs and roof features alongside actual building outlines. The translation result for `262094_174323_19` hits the search limit on the vertical axis and still visibly misses some roofs. A single shift per tile cannot account for all differences between mapped ground footprints and visible rooftops.
- The alignment loss subtracts two `uint8` masks before taking the absolute value. Negative differences wrap around, so mismatches in opposite directions receive different penalties. The affine code also derives pixel coordinates from geographic bounds even though the satellite tiles use a Web Mercator grid; its width and height arguments are reversed, which square tiles hide. A future geospatial baseline should use the imagery's CRS and affine transform directly.
- The training notebook counts class frequencies by each value's position in the unique-values array rather than by class ID, so absent classes can misattribute pixel counts. Its reported accuracy excludes background targets and therefore does not measure false positives on background. Use foreground IoU and Dice on a spatial holdout for the next comparison.
