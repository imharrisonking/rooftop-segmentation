# Canopy architecture

Canopy is an installable Python project focused on satellite building-footprint segmentation and indicative solar PV screening. SpaceNet 2 preparation is implemented as `canopy prepare-spacenet2`, a PyTorch U-Net training/evaluation baseline is verified on both local CPU and a Modal A10 GPU (full `AOI_3_Paris` 1 km density-stratified split: validation IoU 0.5099, held-out test IoU 0.4744), and Dagster orchestration (`src/workflows/`) connects preparation, staging, training, and validation while isolating held-out test evaluation in a manual-only job. Model comparison, public model distribution, and solar PV remain future stages.

## How the stages fit

```mermaid
flowchart TD
    source["SpaceNet 2 imagery and reference polygons"] --> prepare["Prepare data · Canopy CLI · Mac or cloud"]
    prepare --> dataset["Versioned snapshot: tiles, masks, manifest and spatial splits"]
    prepare --> inspect["Split map and mask overlays · saved figures and one notebook"]

    config["Versioned experiment config"] --> train["Train · Canopy core · local smoke run or Modal GPU wrapper"]
    dataset --> train
    train --> run["Run folder: resolved config, logs, best model and resume checkpoint"]
    run --> evaluate["Evaluate saved model · Canopy CLI"]
    dataset --> evaluate
    evaluate --> report["Markdown report: metrics, prediction galleries and model comparison"]

    run -->|persistent outputs| storage["Modal Volume"]
    dataset -. staged snapshot .-> storage
    distributed["Later: same entry point · Docker · two AWS nodes"] -.-> train

    evaluate --> bundle["Reviewed weights, inference settings and model card"]
    bundle --> release["GitHub Release asset"]
    release --> infer["Local Canopy inference CLI"]
    run -->|Local model and inference settings| infer
    imagery["Input GeoTIFF"] --> infer
    infer --> footprints["Georeferenced mask and footprint polygons"]
    footprints --> solar["Area-based solar PV screening"]
```

## The portable run

The baseline uses a native `uv` environment on Mac and a Modal GPU container. The same preparation, training, and evaluation logic runs against the small offline CPU fixture and full-AOI GPU snapshots. The thin Modal adapter provides the remote container and persistent Volume. Commands take a manifest, versioned experiment config, and explicit device; unavailable devices fail rather than silently falling back. Full-AOI training and separate validation/test evaluation have completed successfully. See [cloud training](CLOUD_TRAINING.md) for operation and [training and evaluation](TRAINING.md) for metrics and captioned results.

For the first full run, prepare the SpaceNet snapshot locally, upload it to a dedicated Modal Volume, and train from the mounted filesystem. The Modal adapter commits checkpoints through the training callback. The Canopy training loop has no Modal or storage-service imports; run metadata, history, and checkpoint serialization are kept in `canopy.training.run_artifacts`. EC2 with private S3 remains a possible later provider for the two-node experiment; its storage behavior belongs in that provider adapter, not the core training API.

| Stage | What it saves or hands to the next stage |
| --- | --- |
| [Data preparation](https://github.com/imharrisonking/canopy/issues/2) | **Implemented:** `canopy prepare-spacenet2` pairs imagery/GeoJSON, writes a portable, hashed snapshot, and saves coordinate and RGB-backed split maps plus a label gallery. The full Paris AOI uses 1 km density-stratified spatial blocks. |
| [Training baseline](https://github.com/imharrisonking/canopy/issues/3) | **Implemented and verified on Modal A10:** `canopy train` reads a snapshot and versioned TOML config, requires an explicit device, records run provenance and history, selects best weights on validation, and saves a separate optimizer-bearing resume checkpoint. `src/workflows/backends/modal_app.py` ran the 30-epoch full `AOI_3_Paris` baseline (1 km density-stratified split, snapshot `a8145f16dfbe`), reaching validation IoU 0.5099 and held-out test IoU 0.4744. |
| [Dagster workflows](https://github.com/imharrisonking/canopy/issues/22) | **Implemented:** `src/workflows/` orchestrates `spacenet2_snapshot → staged_dataset → trained_model → validation_evaluation` via a composed `ExecutionBackend` Protocol (`LocalBackend` and `ModalBackend`), with held-out `test_evaluation` isolated in a manual-only `evaluate_test_job`. See [Workflows](WORKFLOWS.md). |
| [Evaluation and comparison](https://github.com/imharrisonking/canopy/issues/4) | **Implemented baseline evaluator:** `canopy evaluate` reads a saved checkpoint and manifest without retraining and writes nodata-aware micro metrics and a prediction gallery. Model-family comparisons, repeated benchmark runs, and the final Markdown comparison report remain planned. |
| [Local inference](https://github.com/imharrisonking/canopy/issues/6) and [model distribution](https://github.com/imharrisonking/canopy/issues/13) | The CLI takes a local model artifact and GeoTIFF and returns a georeferenced mask and polygons. After evaluation, deliberately publish one weights-only bundle with inference settings and a model card as a compatible GitHub Release asset. The CLI can use that bundle offline; resumable training checkpoints stay private. |
| [Solar PV screening](https://github.com/imharrisonking/canopy/issues/9) | Per-footprint and area-wide estimates with the assumptions used to calculate them. |

## Proposed repository layout

The package, tests, and docs already exist. This tree shows where planned workflow pieces should land; add modules and directories only when there is work for them to hold. A domain can start as a single module before it needs a subpackage.

```text
canopy/
├── pyproject.toml, uv.lock
├── src/canopy/
│   ├── cli.py                 command entry point; delegates to package code
│   ├── data/                  SpaceNet preparation, manifests and spatial splits
│   ├── models/                reusable segmentation architectures
│   ├── training/              training loop and resume orchestration
│   │   └── run_artifacts.py   portable provenance, history and checkpoint files
│   ├── evaluation/            metrics and model comparisons
│   ├── inference/             tiled GeoTIFF prediction and polygon output
│   ├── visualisation/         split maps, overlays and prediction galleries
│   └── solar/                 area-based PV screening
├── src/workflows/      Dagster assets/jobs and composed Local/Modal backends
├── configs/experiments/       versioned experiment configs
├── tests/                     package checks and attributed real-data smoke fixture
│   └── fixtures/spacenet2/    small CC BY-SA 4.0 sample with provenance/checksums
├── notebooks/                 future SpaceNet and solar result inspection notebooks
├── docs/                      project manual and, later, selected results write-ups
├── .github/workflows/          release automation
├── data/spacenet/             ignored: downloaded source data and prepared snapshots
├── runs/                      ignored: configs as run, checkpoints, metrics and figures
└── .worktrees/                ignored: linked checkouts in the primary repository
```

Keep the example configs in Git and the resolved configs with their run outputs. The [data ticket](https://github.com/imharrisonking/canopy/issues/2) defines the snapshot and manifest, and the [baseline ticket](https://github.com/imharrisonking/canopy/issues/3) defines the run recipe and outputs. Use the [contributor guide](../AGENTS.md) for worktree and branch conventions.

## Scaling the training job

[Single-GPU profiling](https://github.com/imharrisonking/canopy/issues/5) establishes what limits the baseline. The [two-node experiment](https://github.com/imharrisonking/canopy/issues/12) then reuses the training entry point and dataset snapshot. Run the same Linux/CUDA container on two temporary AWS instances with one GPU each. Workers partition the samples and synchronise updates; one designated worker writes the shared run record and checkpoint. Restart both workers from a saved checkpoint and compare quality and throughput with the one-GPU run at the same effective batch size and training budget.

The first workflows use a checked-in run recipe and versioned configs. Distributed worker coordination is separate from scheduling the whole workflow. Revisit workflow schedulers, hosted experiment tracking, or an inference service when there is a concrete operational need.

## Why these boundaries matter

- **Geography stays attached to outputs.** A visually plausible mask is useful only if it aligns with the source image; a polygon needs known coordinates before it can support an area calculation.
- **Screening accepts reference or predicted footprints.** Running the same calculation on both exposes the effect of segmentation error separately from PV assumptions.
- **Notebooks are a view into the workflow.** Reusable code belongs in [`src/canopy/`](../src/canopy/). The [data-inspection notebook](../notebooks/README.md) uses the same manifests and plotting functions as the CLI; other stages use saved figures and Markdown by default.

See [Building footprints](core/FOOTPRINTS.md) and [Solar PV screening](core/SOLAR_PV.md) for the domain rules behind these handoffs.
