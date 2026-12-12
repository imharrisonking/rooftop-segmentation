# Canopy workflows

Canopy uses [Dagster](https://docs.dagster.io/) to orchestrate SpaceNet 2 data
preparation, backend staging, model training, and evaluation while keeping all
geospatial, model, training, and metric logic in the provider-neutral
`src/canopy/` package. Core `canopy-geo` has zero Dagster or Modal dependencies
or imports; orchestration lives under `src/workflows/` behind the
optional `workflows` extra.

## Asset lineage and held-out test boundary

```mermaid
flowchart LR
    raw["SpaceNet 2 RGB & GeoJSON"] --> snap["spacenet2_snapshot"]
    exp["Versioned experiment TOML"] --> snap
    snap --> staged["staged_dataset"]
    staged --> trained["trained_model"]
    exp --> trained
    staged --> val["validation_evaluation"]
    trained --> val
    val --> select["Review metrics & gallery"]
    select -. selection frozen .-> test["test_evaluation · evaluate_test_job (manual only)"]
    staged -. same snapshot .-> test
    trained -. selected checkpoint .-> test
```

- **`train_and_validate_job`** materializes `spacenet2_snapshot → staged_dataset → trained_model → validation_evaluation`. It never evaluates the test split.
- **`evaluate_test_job`** selects only `test_evaluation`. It has no schedule or sensor and must be launched manually once model and threshold selection are frozen. Because it consumes the materialized `staged_dataset` and `trained_model` assets, you do not need to copy timestamped run paths by hand.

## Compute composition (`ExecutionBackend` + `ComputeResource`)

```mermaid
flowchart TD
    assets["Dagster assets & jobs"] --> resource["ComputeResource"]
    resource --> proto["ExecutionBackend Protocol"]
    proto --> local["LocalBackend (CPU / MPS / CUDA)"]
    proto --> modal["ModalBackend (Modal Volume + A10 GPU)"]
    local --> core["src/canopy/ (provider-neutral core)"]
    modal --> volume["Modal Volume (skip upload if snapshot_id matches)"]
    modal --> remote["modal_app.py (Image.uv_sync extras=['training'])"]
    remote --> core
```

Assets only call `compute.stage_dataset(...)`, `compute.train(...)`, and
`compute.evaluate(...)`. Adding a new backend (such as a two-node distributed
AWS runner for [issue #12](https://github.com/imharrisonking/canopy/issues/12))
means adding one class implementing `ExecutionBackend` in
`src/workflows/backends/` and wiring it into `ComputeResource`, with no
asset changes.

## Install and launch Dagster

Install the `workflows` extra (which includes `training`) from the repository
root, then start the local Dagster UI:

```sh
uv sync --extra workflows
uv run --extra workflows dagster dev -m workflows
```

Open the printed local URL (default `http://127.0.0.1:3000`). Both
`train_and_validate_job` and `evaluate_test_job` appear under **Jobs**, and the
five assets appear in the **Assets** graph with materialization metadata
(`snapshot_id`, split counts, `git_revision`, `best_epoch`, `validation_iou`,
`dice`, `precision`, `recall`, and artifact paths).

## Running from the CLI

You can also execute a job directly from the terminal without opening the UI:

```sh
uv run --extra workflows dagster job execute \
  -m workflows \
  -j train_and_validate_job \
  -c run-config.yaml
```

### Example run config (`train_and_validate_job`)

```yaml
ops:
  spacenet2_snapshot:
    config:
      dataset_name: paris-tiny-smoke
      aoi: AOI_3_Paris
      images_dir: data/raw-inputs/spacenet2/paris-tiny/PS-RGB
      labels_dir: data/raw-inputs/spacenet2/paris-tiny/geojson_buildings
      prepared_dir: data/spacenet/prepared
      experiment_config: spacenet2-unet-smoke.toml
  trained_model:
    config:
      experiment_config: spacenet2-unet-smoke.toml
  validation_evaluation:
    config:
      gallery_count: 16
      gallery_seed: 42
resources:
  compute:
    config:
      backend: local # or "modal"
      device: cpu # used when backend is "local"
      runs_dir: runs
      volume_name: canopy-spacenet
```

### Example run config (`evaluate_test_job`, manual only)

After reviewing validation metrics and freezing the model and threshold, launch
`evaluate_test_job` once from the Dagster UI Launchpad (or CLI) against the
materialized `staged_dataset` and `trained_model`:

```yaml
ops:
  test_evaluation:
    config:
      gallery_count: 16
      gallery_seed: 42
resources:
  compute:
    config:
      backend: local # match the backend used for training
      device: cpu
      runs_dir: runs
      volume_name: canopy-spacenet
```

## Modal backend behaviour

When `compute.backend` is set to `"modal"`:

1. `spacenet2_snapshot` prepares the snapshot locally (and writes split maps and
   the label gallery).
2. `staged_dataset` checks `datasets/<dataset_name>/manifest.json` on the
   `canopy-spacenet` Modal Volume. If its `snapshot_id` already matches the
   local manifest, the upload is skipped; otherwise the snapshot is uploaded via
   `modal volume put`.
3. `trained_model` invokes `train_remote` on a Modal A10 GPU (using
   `modal.Image.uv_sync(extras=["training"])` so Dagster is never installed on
   the GPU worker) and downloads the finished run folder into local `runs/`.
4. `validation_evaluation` (and later `test_evaluation`) invokes
   `evaluate_remote` and downloads `metrics.json` and the prediction gallery
   pages into `runs/<run-id>/evaluation/<split>/`.

See [Cloud training](CLOUD_TRAINING.md) for Modal account setup, Volume
creation, spend guardrails, and standalone `modal run` usage.

## Adding a new execution backend

1. Create a new module under `src/workflows/backends/` implementing the
   three `ExecutionBackend` methods: `stage_dataset()`, `train()`, and
   `evaluate()`, returning `StagedDataset`, `TrainingResult`, and
   `EvaluationResult`.
2. Add the backend literal and constructor branch to `ComputeResource` in
   `src/workflows/resources.py`.
3. Add offline unit tests in `tests/test_workflows.py` covering staging,
   training, and evaluation without external credentials.
