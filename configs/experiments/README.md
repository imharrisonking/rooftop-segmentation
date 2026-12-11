# Experiment configurations

Versioned TOML files in this directory define every reproducible Canopy training and evaluation run. Keep one file per named experiment and commit it before launching a cloud run so `run.json` and `resolved-config.json` trace back to a clean Git revision.

## Existing configs

| File | Purpose | Block size | Epochs |
| --- | --- | ---: | ---: |
| [`spacenet2-unet-baseline.toml`](spacenet2-unet-baseline.toml) | Full-AOI single-GPU U-Net baseline (`base_channels = 16`) | 1000 m | 30 |
| [`spacenet2-unet-pilot-256.toml`](spacenet2-unet-pilot-256.toml) | 256-tile diagnostic pilot (same model/batch settings as baseline) | 1000 m | 10 |
| [`spacenet2-unet-pilot-128.toml`](spacenet2-unet-pilot-128.toml) | 128-tile diagnostic pilot (same model/batch settings as baseline) | 1000 m | 5 |
| [`spacenet2-unet-smoke.toml`](spacenet2-unet-smoke.toml) | Four-tile offline CPU/CI smoke check (`base_channels = 4`) | 5000 m | 1 |

## Creating a new experiment TOML

1. Copy an existing config (usually `spacenet2-unet-baseline.toml`) to a new descriptive filename such as `spacenet2-unet-<change>.toml`.
2. Update `experiment.name` to match the file stem (used in run folder names `<UTC-timestamp>-<experiment>`).
3. Change only the parameter(s) you are testing so comparisons against the baseline stay interpretable.
4. Validate your config locally before running:

```sh
uv run --locked --extra training python -c \
  "from pathlib import Path; from canopy.training.config import load_experiment_config; print(load_experiment_config(Path('configs/experiments/<your-config>.toml')))"
```

## Schema reference (`schema_version = 1`)

All fields are validated by `src/canopy/training/config.py`:

```toml
schema_version = 1

[experiment]
name = "spacenet2-unet-baseline"   # non-empty string; included in run folder name
seed = 42                          # integer >= 0

[model]
architecture = "unet"              # currently only "unet"
base_channels = 16                 # integer >= 1 (width of first U-Net stage)

[dataset]
image_scale = 2047.0               # float > 0; divides raw RGB digital numbers
block_size_m = 1000.0              # optional float > 0; must match manifest spatial_split.block_size_m
batch_size = 2                     # integer >= 1
num_workers = 0                    # integer >= 0
augment = true                     # optional bool; joint flips + 90-degree rotations on train split

[training]
epochs = 30                        # integer >= 1
optimizer = "adamw"                # currently only "adamw"
loss = "weighted_bce_with_logits"  # currently only "weighted_bce_with_logits"
learning_rate = 0.001              # float > 0
weight_decay = 0.0001              # optional float >= 0
positive_weight = 10.0             # float > 0; foreground class weight in BCE loss
threshold = 0.5                    # float in [0, 1]; probability threshold for foreground mask
checkpoint_interval = 1            # integer >= 1; epochs between latest_checkpoint.pt writes
```

### Important rules

- **Snapshot compatibility:** If `dataset.block_size_m` is set, both `canopy train` and `canopy evaluate` verify it matches `manifest.json` so a config cannot accidentally run against a snapshot prepared with a different spatial grid.
- **No credentials or machine paths:** Keep configs portable across local CPU and Modal GPUs—never put local paths, Volume names, or secrets inside a TOML file.
- **Evaluation uses the saved config:** `canopy evaluate` reads `resolved-config.json` from the checkpoint's run folder rather than re-reading the TOML file.
