# Canopy

Canopy prepares SpaceNet 2 satellite imagery and building labels, trains segmentation models, and is developing area-based solar PV screening. The current reproducible baseline and workflow status are documented in the [project manual](docs/CONTENTS.md).

## Development setup

Use uv 0.13 or newer. The project uses Python 3.15; uv can install it if needed.

```sh
uv python install 3.15
uv sync --extra workflows
uv run python -c 'import canopy'
uv run ruff format --check .
uv run ruff check .
uv run --extra workflows pytest tests
uv build
```

The Python distribution is `canopy-geo` because `canopy` is already taken on PyPI. In Python, use `import canopy`.

- `src/canopy/`: reusable data preparation, training, evaluation and visualisation code (zero Dagster or Modal dependencies).
- `src/workflows/`: Dagster assets/jobs and composed Local/Modal execution backends; see [Workflows](docs/WORKFLOWS.md).
- `configs/experiments/`: versioned experiment TOML files; see [`configs/experiments/README.md`](configs/experiments/README.md) for how to create new ones.
- `tests/`: package smoke test, unit tests, workflow tests, and real SpaceNet integration tests. CI uses the committed 10 MB fixture; no GPU or full dataset is required.
- `notebooks/`: future interactive inspection notebooks that use the same manifests and package code as the CLI.

Enable the repository's pre-commit hook once per clone:

```sh
git config --local core.hooksPath .githooks
```

The hook checks the working tree with Ruff formatting and linting, then runs pytest. GitHub Actions shows the same three checks as named steps on pull requests to `main` and pushes to `main`.

For interactive notebook work, launch JupyterLab from the repository root:

```sh
uv sync --extra notebooks
uv run --extra notebooks jupyter lab
```

## Prepare a SpaceNet 2 snapshot

`canopy prepare-spacenet2` pairs 3-band SpaceNet 2 RGB GeoTIFFs with their per-tile building GeoJSON by AOI and `img` index. It reprojects polygon labels to each image CRS, rasterizes masks on the exact image transform, preserves nodata as mask value `255`, and writes a portable snapshot containing images, source labels, masks, a SHA-256 manifest, a coordinate split map, an RGB-backed split map, and a label gallery. Each tile is assigned by its centroid to a projected spatial block, and complete blocks are stratified by building density across train, validation, and test. Pass `--config configs/experiments/<experiment>.toml` to use its `dataset.block_size_m`; an explicit `--block-size-m` overrides that value (default: 1000 m).

## Real SpaceNet smoke fixture

The repository includes four real Paris image/label pairs (about 9.8 MB compressed) in [`tests/fixtures/spacenet2/paris-tiny/smoke-data.zip`](tests/fixtures/spacenet2/paris-tiny/README.md). Their source URLs, SHA-256 checksums, attribution, and CC BY-SA 4.0 license are recorded alongside them. CI and local pytest use this fixture offline; tests do not fetch SpaceNet at runtime.

To inspect the prepared snapshot yourself without downloading the full archive, extract the fixture and run the CLI:

```sh
python -m zipfile -e tests/fixtures/spacenet2/paris-tiny/smoke-data.zip \
  data/raw-inputs/spacenet2/paris-tiny
uv run canopy prepare-spacenet2 \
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
uv run canopy prepare-spacenet2 \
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
uv sync --extra training
```

The checked-in [`configs/experiments/spacenet2-unet-baseline.toml`](configs/experiments/spacenet2-unet-baseline.toml) defines the four-level binary U-Net baseline (see [`configs/experiments/README.md`](configs/experiments/README.md) for creating new configs). It trains on full-resolution RGB tiles with joint flips and right-angle rotations, applies positive-weighted binary cross entropy only to observed pixels, and selects `best_model.pt` by validation IoU (validation loss breaks ties). Each run records the resolved config, Git revision, snapshot ID, split counts, image resolution, device, hardware, software environment and per-epoch history. `latest_checkpoint.pt` separately includes model, optimizer and resume state.

### Local CPU smoke check

For a one-epoch CPU workflow check on the bundled four-tile fixture, prepare the snapshot as above, then run:

```sh
uv run --extra training canopy train \
  --manifest data/spacenet/prepared/paris-tiny-smoke/manifest.json \
  --config configs/experiments/spacenet2-unet-smoke.toml \
  --device cpu
```

This verifies data loading, masked training, checkpoint writing and validation; it is **not** a model benchmark. The command prints a unique run directory named `<UTC-timestamp>-<experiment>` under `runs/`, containing `best_model.pt`, `latest_checkpoint.pt`, `history.jsonl`, and `training-curves.png`. Evaluate the selected model separately:

```sh
uv run --extra training canopy evaluate \
  --manifest data/spacenet/prepared/paris-tiny-smoke/manifest.json \
  --checkpoint runs/<run-id>/best_model.pt \
  --device cpu \
  --split validation
```

Evaluation writes micro-aggregated foreground IoU, precision, recall and Dice over all observed pixels in the split, plus a prediction gallery with tile IDs and error overlays (default: a deterministic seeded mix of up to 12 foreground tiles and 4 empty controls). Pass `--gallery-count` or `--gallery-seed` to adjust the gallery without changing full-split metrics. Use validation to select the model and threshold; evaluate `--split test` only once after selection is frozen.

Open `prediction-gallery-preview-01.jpg` first. Each 4800 × 4800 JPEG shows up to four tiles in four columns; the default 16-tile gallery has four pages. No combined prediction PNG is generated.

### Dagster workflow UI

To run preparation, staging, training, and validation end-to-end with Dagster (locally on CPU/GPU or remotely on Modal), install the `workflows` extra (which includes `training`) and launch the UI:

```sh
uv sync --extra workflows
uv run --extra workflows dagster dev -m workflows
```

`train_and_validate_job` runs preparation, staging, training, and validation only; `evaluate_test_job` is a separate manual-only job for the held-out test split once selection is frozen. See [Workflows](docs/WORKFLOWS.md) for asset lineage, run configs, and backend composition.

### Modal account and CLI setup

Cloud GPU runs use [Modal](https://modal.com/) through the [`src/workflows/backends/modal_app.py`](src/workflows/backends/modal_app.py) adapter (either via Dagster's `ModalBackend` or directly via `modal run`, calling the same Canopy training and evaluation functions as the local CLI). See the [cloud training plan](docs/CLOUD_TRAINING.md) for pricing, spend guardrails, and the EC2 alternative.

1. Create a Modal account, confirm your workspace, and set a monthly usage/spend limit in the Modal dashboard.
2. Install the `workflows` extra and authenticate the Modal CLI:

```sh
uv sync --extra workflows
uv run --extra workflows modal setup
```

3. Create the persistent version-2 Modal Volume once and upload a prepared snapshot (or let Dagster's `ModalBackend` stage it automatically):

```sh
uv run --extra workflows modal volume create canopy-spacenet --version=2
uv run --extra workflows modal volume put \
  canopy-spacenet \
  data/spacenet/prepared/paris-full-1km \
  /datasets/paris-full-1km
```

### Run training on Modal

Commit your changes first (the adapter requires a clean Git checkout so the exact revision is recorded). Launch training on a Modal A10 GPU—add `--detach` so the run continues even if your terminal disconnects:

```sh
uv run --extra workflows modal run --detach \
  src/workflows/backends/modal_app.py \
  --action train \
  --manifest datasets/paris-full-1km/manifest.json \
  --config spacenet2-unet-baseline.toml \
  --run-id modal-paris-full-1km-baseline
```

Monitor a detached run or inspect completed logs and spend:

```sh
uv run --extra workflows modal app list
uv run --extra workflows modal app logs <APP_ID> -f
uv run --extra workflows modal billing summary
```

### Evaluate and inspect results

List the saved run folder in the Volume and run **validation** evaluation first:

```sh
uv run --extra workflows modal volume ls canopy-spacenet runs/modal-paris-full-1km-baseline

uv run --extra workflows modal run \
  src/workflows/backends/modal_app.py \
  --action evaluate \
  --manifest datasets/paris-full-1km/manifest.json \
  --run-path runs/modal-paris-full-1km-baseline/<RUN-FOLDER> \
  --split validation
```

Pass `--gallery-seed <N>` to sample a different set of 12 foreground + 4 empty tiles for visual inspection without retraining. Download the run artifacts locally (into the gitignored `runs/` directory) to inspect `run.json`, `history.jsonl`, `training-curves.png`, `evaluation/validation/metrics.json`, and the numbered JPEG pages alongside the metrics:

```sh
uv run --extra workflows modal volume get canopy-spacenet \
  runs/modal-paris-full-1km-baseline/<RUN-FOLDER> \
  runs/modal-paris-full-1km-results
```

`best_model.pt` stores the best validation weights; `latest_checkpoint.pt` stores optimizer and RNG state for resuming. Only run `--split test` once after model and threshold selection are frozen. Do not commit downloaded run artifacts.

## Releases

[Release Please](https://github.com/googleapis/release-please) reads Conventional Commits on `main` and opens or updates a release PR with the changelog and version changes. Review and merge that PR to publish a `vMAJOR.MINOR.PATCH` tag and a [GitHub Release](https://github.com/imharrisonking/canopy/releases). This workflow publishes to GitHub only.

The workflow uses the repository's built-in token. GitHub's **Allow GitHub Actions to create and approve pull requests** setting must be enabled under **Settings → Actions → General** for it to open release PRs.
