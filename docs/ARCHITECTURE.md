# Canopy architecture

Canopy is an installable Python project with a historical Limehouse rooftop experiment. SpaceNet 2 preparation is implemented as `canopy prepare-spacenet2`, and a local PyTorch U-Net training/evaluation workflow is implemented as the first baseline slice. A thin Modal adapter is implemented for the full single-GPU run, which remains to be verified; model comparison, public model distribution, and solar PV remain future stages.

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

    run -->|persistent outputs| storage["Modal Volume or private S3"]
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

The first milestone uses a native `uv` environment on Mac and a Modal GPU container. Use the same preparation, training, and evaluation logic with different amounts of data: a small labelled subset for a CPU smoke run, and a versioned snapshot for a full-AOI GPU run. A thin Modal adapter provides the remote container and persistent Volume; it delegates to Canopy's local training/evaluation functions. The command takes a manifest, versioned experiment config, and explicit device choice. It should report a missing requested device rather than silently switching to CPU. See the [cloud training plan](CLOUD_TRAINING.md) for the Modal steps and EC2 alternative; the first retry completed one training epoch, then failed when returning the run path through a symlinked Volume mount. That wrapper issue is fixed and awaits a rerun.

For the first full run, prepare the SpaceNet snapshot locally, upload it to a dedicated Modal Volume, and train from the mounted filesystem. Checkpoints and outputs are committed to that Volume by the adapter. The Canopy training loop has no Modal imports or storage-service calls; the Modal SDK is used only by the provider adapter. EC2 with private S3 remains an option, especially for the later AWS two-node experiment.

| Stage | What it saves or hands to the next stage |
| --- | --- |
| [Data preparation](https://github.com/imharrisonking/canopy/issues/2) | **Implemented first slice:** `canopy prepare-spacenet2` pairs imagery/GeoJSON, writes a portable, hashed snapshot, and saves coordinate and RGB-backed split maps plus a label gallery. Four individually fetched Paris tile pairs have exercised the real-data path. Full-AOI split review and interactive notebook inspection remain. |
| [Training baseline](https://github.com/imharrisonking/canopy/issues/3) | **Implemented local core and Modal adapter:** `canopy train` reads a snapshot and versioned TOML config, requires an explicit device, records run provenance and history, selects best weights on validation, and saves a separate optimizer-bearing resume checkpoint. `scripts/modal_training.py` invokes the same core through a Modal GPU function and commits checkpoint updates to a persistent Volume. A full Modal GPU run remains to be verified. |
| [Evaluation and comparison](https://github.com/imharrisonking/canopy/issues/4) | **Implemented baseline evaluator:** `canopy evaluate` reads a saved checkpoint and manifest without retraining and writes nodata-aware micro metrics and a prediction gallery. Model-family comparisons, repeated benchmark runs, and the final Markdown comparison report remain planned. |
| [Local inference](https://github.com/imharrisonking/canopy/issues/6) and [model distribution](https://github.com/imharrisonking/canopy/issues/13) | The CLI takes a local model artifact and GeoTIFF and returns a georeferenced mask and polygons. After evaluation, deliberately publish one weights-only bundle with inference settings and a model card as a compatible GitHub Release asset. The CLI can use that bundle offline; resumable training checkpoints stay private. |
| [Solar PV screening](https://github.com/imharrisonking/canopy/issues/9) | Per-footprint and area-wide estimates with the assumptions used to calculate them. |

## Proposed repository layout

The package, tests, docs and legacy notebooks already exist. This tree shows where the planned workflow pieces should land; add modules and directories only when there is work for them to hold. A domain can start as a single module before it needs a subpackage.

```text
canopy/
├── pyproject.toml, uv.lock
├── src/canopy/
│   ├── cli.py                 command entry point; delegates to package code
│   ├── data/                  SpaceNet preparation, manifests and spatial splits
│   ├── models/                reusable segmentation architectures
│   ├── training/              training loop, run records and checkpoints
│   ├── evaluation/            metrics and model comparisons
│   ├── inference/             tiled GeoTIFF prediction and polygon output
│   ├── visualisation/         split maps, overlays and prediction galleries
│   └── solar/                 area-based PV screening
├── scripts/                    thin provider-specific launch adapters
├── configs/experiments/       versioned experiment configs
├── tests/                     package checks and attributed real-data smoke fixture
│   └── fixtures/spacenet2/    small CC BY-SA 4.0 sample with provenance/checksums
├── notebooks/                 one planned data-inspection notebook
│   └── legacy/                original Limehouse experiment and its environment files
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
