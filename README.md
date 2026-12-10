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

`canopy prepare-spacenet2` pairs 3-band SpaceNet 2 RGB GeoTIFFs with their per-tile building GeoJSON by AOI and `img` index. It reprojects polygon labels to each image CRS, rasterizes masks on the exact image transform, preserves nodata as mask value `255`, and writes a portable snapshot containing images, source labels, masks, a SHA-256 manifest, a coordinate split map, an RGB-backed split map, and a label gallery. Spatial blocks are assigned wholly to one split; tiles intersecting the guard band are reported and omitted. Pass `--config configs/experiments/<experiment>.toml` to use its `dataset.guard_band_m`; an explicit `--guard-band-m` overrides that value. Without either, the preparation default remains 200 m.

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

The RGB product folder may instead be named `RGB-PanSharpen`; both SpaceNet naming conventions are recognized. `--max-tiles` limits the prepared snapshot after inputs are indexed, not the full archive download. If source GeoJSON omits a legacy CRS declaration, Canopy treats it as WGS 84 longitude/latitude as specified by RFC 7946. Images must share a CRS and have exactly three bands. Rasterization uses the image CRS and grid; spatial blocks use a projected metre CRS, deriving AOI-local UTM when imagery is geographic. Missing labels, ambiguous tile IDs, CRS mismatches, and tiles intersecting the configured guard band are never silently treated as background. Change the 5 km block size or guard band explicitly if the AOI's tiling requires it.

Inspect `manifest.json`, `previews/split-map.png`, `previews/split-map-satellite.png`, and `previews/label-gallery.png` in the output snapshot. The manifest contains source checksums, relative artifact paths, the spatial split, and excluded guard-band tiles. A labelled empty GeoJSON remains a valid all-background sample; a missing GeoJSON is an error. Review both split maps and the label gallery before treating a split as suitable for model benchmarking.

## Train and evaluate the SpaceNet 2 baseline

Install the optional training dependency once:

```sh
uv sync --locked --extra training
```

The checked-in `configs/experiments/spacenet2-unet-baseline.toml` defines the initial four-level binary U-Net experiment. It trains on full-resolution RGB tiles with joint flips and right-angle rotations, applies positive-weighted binary cross entropy only to observed pixels, and selects `best_model.pt` by validation IoU (validation loss breaks ties). Each run records the resolved config, Git revision, snapshot ID, split counts, image resolution, device, hardware, software environment and per-epoch history. `latest_checkpoint.pt` separately includes model, optimizer and resume state.

For a budget-bounded diagnostic before the full baseline, `spacenet2-unet-pilot-256.toml` keeps the baseline model and batch size but runs ten epochs on a spatially stratified 256-tile snapshot. CUDA runs log peak allocated and reserved memory. This gives a somewhat stronger learning/validation signal than the completed 128-tile pilot, but is still not a benchmark. The label and prediction galleries default to 12 tiles; pass `--gallery-count` to change the number. The prepared snapshot also includes `previews/split-map-satellite.png` to review geographic splits over the RGB imagery.

For a one-epoch CPU workflow check on the bundled four-tile fixture, prepare the snapshot as above, then run:

```sh
uv run --locked --extra training canopy train \
  --manifest data/spacenet/prepared/paris-tiny-smoke/manifest.json \
  --config configs/experiments/spacenet2-unet-smoke.toml \
  --device cpu
```

This verifies data loading, masked training, checkpoint writing and validation; it is **not** a model benchmark. The four tiles contain only one training sample and two validation samples. The command prints a unique run directory named `<UTC-timestamp>-<experiment>` under `runs/`; the snapshot ID is recorded in its metadata. It contains the best model, resume checkpoint, JSONL history and training-curve PNG. Evaluate the selected model separately:

```sh
uv run --locked --extra training canopy evaluate \
  --manifest data/spacenet/prepared/paris-tiny-smoke/manifest.json \
  --checkpoint runs/<run-id>/best_model.pt \
  --device cpu \
  --split validation
```

Evaluation writes micro-aggregated foreground IoU, precision, recall and Dice over observed pixels, plus a 12-tile prediction gallery by default with tile IDs and error overlays. Set `--gallery-count` higher or lower in the local CLI or Modal action. A metric denominator of zero scores 1.0; nodata pixels are excluded. Use validation to select the model and threshold. Evaluate `--split test` only after that selection is frozen.

For the first full-GPU run, use the thin Modal adapter. It calls Canopy's training/evaluation functions; it does not duplicate model or training code. Modal is a project dependency; install the training extra and authenticate the Modal CLI to the workspace you intend to use, then create a persistent Volume and upload the prepared snapshot:

```sh
uv sync --locked --extra training
uv run --locked modal volume create canopy-spacenet --version=2
uv run --locked modal volume put \
  canopy-spacenet \
  data/spacenet/prepared/paris-train-v1 \
  /datasets/paris-train-v1
```

Run the baseline config on a Modal A10 GPU:

```sh
uv run --locked --extra training modal run \
  scripts/modal_training.py \
  --action train \
  --manifest datasets/paris-train-v1/manifest.json \
  --config spacenet2-unet-baseline.toml
```

The `modal run` terminal stream (and that invocation's logs in Modal) shows the INFO progress traces. On success, the train command prints `Run directory in Modal Volume: runs/<run-id>/<run-folder>`. Training outputs are stored in the `canopy-spacenet` Volume, not in the local checkout. List the smoke run's folder and run validation evaluation using the exact path printed above:

```sh
uv run --locked modal volume ls canopy-spacenet runs/modal-smoke-1

uv run --locked --extra training modal run \
  scripts/modal_training.py \
  --action evaluate \
  --manifest datasets/paris-smoke/manifest.json \
  --run-path runs/modal-smoke-1/PASTE-RUN-FOLDER-NAME \
  --split validation
```

On success, evaluation prints `Evaluation report in Modal Volume: ...` and writes `evaluation/validation/metrics.json` and `prediction-gallery.png` under that run folder. Download the run artifacts, including training curves and evaluation outputs, with:

```sh
uv run --locked modal volume get canopy-spacenet \
  runs/modal-smoke-1 \
  ./modal-smoke-1-results
```

The run folder contains `run.json`, `history.jsonl`, `best_model.json`, `best_model.pt`, and `latest_checkpoint.pt`, among other config and plot files. `best_model.pt` is the selected weights-only model; `latest_checkpoint.pt` also contains optimizer and RNG state for resuming training. Change `--split validation` to `--split test` only after model selection. Do not commit generated run artifacts. The full run and persistent Volume incur usage charges; see the [cloud training plan](docs/CLOUD_TRAINING.md) for the estimate, volume setup, and EC2 alternative.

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
