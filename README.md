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

- `src/canopy/`: reusable data preparation, training, evaluation and visualisation code.
- `configs/experiments/`: versioned experiment TOML files; see [`configs/experiments/README.md`](configs/experiments/README.md) for how to create new ones.
- `scripts/`: thin cloud launch adapters; see [`scripts/README.md`](scripts/README.md).
- `tests/`: package smoke test, unit tests, and real SpaceNet integration tests. CI uses the committed 10 MB fixture; no GPU or full dataset is required.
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

`canopy prepare-spacenet2` pairs 3-band SpaceNet 2 RGB GeoTIFFs with their per-tile building GeoJSON by AOI and `img` index. It reprojects polygon labels to each image CRS, rasterizes masks on the exact image transform, preserves nodata as mask value `255`, and writes a portable snapshot containing images, source labels, masks, a SHA-256 manifest, a coordinate split map, an RGB-backed split map, and a label gallery. Each tile is assigned by its centroid to a projected spatial block, and complete blocks are stratified by building density across train, validation, and test. Pass `--config configs/experiments/<experiment>.toml` to use its `dataset.block_size_m`; an explicit `--block-size-m` overrides that value (default: 1000 m).

## Real SpaceNet smoke fixture

The repository includes four real Paris image/label pairs (about 9.8 MB compressed) in [`tests/fixtures/spacenet2/paris-tiny/smoke-data.zip`](tests/fixtures/spacenet2/paris-tiny/README.md). Their source URLs, SHA-256 checksums, attribution, and CC BY-SA 4.0 license are recorded alongside them. CI and local pytest use this fixture offline; tests do not fetch SpaceNet at runtime.

To inspect the prepared snapshot yourself without downloading the full archive, extract the fixture and run the CLI:

```sh
python -m zipfile -e tests/fixtures/spacenet2/paris-tiny/smoke-data.zip \
  data/raw-inputs/spacenet2/paris-tiny
uv run --locked canopy prepare-spacenet2 \
  --config configs/experiments/spacenet2-unet-smoke.toml \
  --aoi AOI_3_Paris \
  --images-dir data/raw-inputs/spacenet2/paris-tiny/PS-RGB \
  --labels-dir data/raw-inputs/spacenet2/paris-tiny/geojson_buildings \
  --output-dir data/spacenet/prepared/paris-tiny-smoke
```

The four tiles cover three 5 km spatial blocks (one train, one test, two validation). They exercise real file pairing, reprojection, mask generation, spatial splitting, and saved visualizations; they are **not** enough for model evaluation.

## Prepare a larger SpaceNet 2 snapshot

The official AOI 3 Paris training archive is 5.3 GB. [Download and license details](https://spacenet.ai/spacenet-buildings-dataset-v2/) are published by SpaceNet; its download page notes an AWS account is required for the advertised full archive download. After extracting it, point the command at the 3-band RGB imagery and `geojson/buildings` directories:

```sh
uv run --locked canopy prepare-spacenet2 \
  --config configs/experiments/spacenet2-unet-baseline.toml \
  --aoi AOI_3_Paris \
  --images-dir /path/to/AOI_3_Paris_Train/PS-RGB \
  --labels-dir /path/to/AOI_3_Paris_Train/geojson/buildings \
  --output-dir data/spacenet/prepared/paris-train-v1 \
  --max-tiles 30
```

The RGB product folder may instead be named `RGB-PanSharpen`; both SpaceNet naming conventions are recognized. `--max-tiles` limits the prepared snapshot after inputs are indexed, not the full archive download. If source GeoJSON omits a legacy CRS declaration, Canopy treats it as WGS 84 longitude/latitude as specified by RFC 7946. Images must share a CRS and have exactly three bands. Rasterization uses the image CRS and grid; spatial blocks use a projected metre CRS, deriving AOI-local UTM when imagery is geographic. Missing labels, ambiguous tile IDs, and CRS mismatches are never silently treated as background. Change the 1 km block size explicitly with `--block-size-m` if the AOI's tiling requires it.

Inspect `manifest.json`, `previews/split-map.png`, `previews/split-map-satellite.png`, and `previews/label-gallery.png` in the output snapshot. The manifest contains source checksums, relative artifact paths, and the spatial split. A labelled empty GeoJSON remains a valid all-background sample; a missing GeoJSON is an error. Review both split maps and the label gallery before treating a split as suitable for model benchmarking.

## Train and evaluate the SpaceNet 2 baseline

See [Training and evaluation](docs/TRAINING.md) for metric definitions, example training curves, prediction previews, and how to interpret the baseline results.

Install the optional training dependency once:

```sh
uv sync --locked --extra training
```

The checked-in [`configs/experiments/spacenet2-unet-baseline.toml`](configs/experiments/spacenet2-unet-baseline.toml) defines the four-level binary U-Net baseline (see [`configs/experiments/README.md`](configs/experiments/README.md) for creating new configs). It trains on full-resolution RGB tiles with joint flips and right-angle rotations, applies positive-weighted binary cross entropy only to observed pixels, and selects `best_model.pt` by validation IoU (validation loss breaks ties). Each run records the resolved config, Git revision, snapshot ID, split counts, image resolution, device, hardware, software environment and per-epoch history. `latest_checkpoint.pt` separately includes model, optimizer and resume state.

### Local CPU smoke check

For a one-epoch CPU workflow check on the bundled four-tile fixture, prepare the snapshot as above, then run:

```sh
uv run --locked --extra training canopy train \
  --manifest data/spacenet/prepared/paris-tiny-smoke/manifest.json \
  --config configs/experiments/spacenet2-unet-smoke.toml \
  --device cpu
```

This verifies data loading, masked training, checkpoint writing and validation; it is **not** a model benchmark. The command prints a unique run directory named `<UTC-timestamp>-<experiment>` under `runs/`, containing `best_model.pt`, `latest_checkpoint.pt`, `history.jsonl`, and `training-curves.png`. Evaluate the selected model separately:

```sh
uv run --locked --extra training canopy evaluate \
  --manifest data/spacenet/prepared/paris-tiny-smoke/manifest.json \
  --checkpoint runs/<run-id>/best_model.pt \
  --device cpu \
  --split validation
```

Evaluation writes micro-aggregated foreground IoU, precision, recall and Dice over all observed pixels in the split, plus a prediction gallery with tile IDs and error overlays (default: a deterministic seeded mix of up to 12 foreground tiles and 4 empty controls). Pass `--gallery-count` or `--gallery-seed` to adjust the gallery without changing full-split metrics. Use validation to select the model and threshold; evaluate `--split test` only once after selection is frozen.

For new evaluations, open `prediction-gallery-preview-01.jpg` and subsequent `-preview-02.jpg` pages for lightweight review (four tiles per page). The detailed `prediction-gallery.png` is retained for zooming locally. Existing runs need local preview conversion, not another test evaluation.

### Modal account and CLI setup

Cloud GPU runs use [Modal](https://modal.com/) through the thin [`scripts/modal_training.py`](scripts/modal_training.py) adapter (which calls the same Canopy training and evaluation functions as the local CLI). See the [cloud training plan](docs/CLOUD_TRAINING.md) for pricing, spend guardrails, and the EC2 alternative.

1. Create a Modal account, confirm your workspace, and set a monthly usage/spend limit in the Modal dashboard.
2. Install the training extra and authenticate the Modal CLI:

```sh
uv sync --locked --extra training
uv run --locked modal setup
```

3. Create the persistent version-2 Modal Volume once and upload a prepared snapshot:

```sh
uv run --locked modal volume create canopy-spacenet --version=2
uv run --locked modal volume put \
  canopy-spacenet \
  data/spacenet/prepared/paris-full-1km \
  /datasets/paris-full-1km
```

### Run training on Modal

Commit your changes first (the adapter requires a clean Git checkout so the exact revision is recorded). Launch training on a Modal A10 GPU—add `--detach` so the run continues even if your terminal disconnects:

```sh
uv run --locked --extra training modal run --detach \
  scripts/modal_training.py \
  --action train \
  --manifest datasets/paris-full-1km/manifest.json \
  --config spacenet2-unet-baseline.toml \
  --run-id modal-paris-full-1km-baseline
```

Monitor a detached run or inspect completed logs and spend:

```sh
uv run --locked modal app list
uv run --locked modal app logs <APP_ID> -f
uv run --locked modal billing summary
```

### Evaluate and inspect results

List the saved run folder in the Volume and run **validation** evaluation first:

```sh
uv run --locked modal volume ls canopy-spacenet runs/modal-paris-full-1km-baseline

uv run --locked --extra training modal run \
  scripts/modal_training.py \
  --action evaluate \
  --manifest datasets/paris-full-1km/manifest.json \
  --run-path runs/modal-paris-full-1km-baseline/<RUN-FOLDER> \
  --split validation
```

Pass `--gallery-seed <N>` to sample a different set of 12 foreground + 4 empty tiles for visual inspection without retraining. Download the run artifacts locally (into the gitignored `runs/` directory) to inspect `run.json`, `history.jsonl`, `training-curves.png`, `evaluation/validation/metrics.json`, and `evaluation/validation/prediction-gallery.png`:

```sh
uv run --locked modal volume get canopy-spacenet \
  runs/modal-paris-full-1km-baseline/<RUN-FOLDER> \
  runs/modal-paris-full-1km-results
```

`best_model.pt` stores the best validation weights; `latest_checkpoint.pt` stores optimizer and RNG state for resuming. Only run `--split test` once after model and threshold selection are frozen. Do not commit downloaded run artifacts.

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
