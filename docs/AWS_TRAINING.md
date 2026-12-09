# AWS training run plan

**Status: planned; no AWS resources have been launched.** This plan covers the first full SpaceNet 2 U-Net run on one AWS GPU and the checks needed to complete [issue #3](https://github.com/imharrisonking/canopy/issues/3). The four-tile fixture verifies the software path only; it is not suitable for model benchmarking.

## Platform recommendation

Use a single **EC2 GPU instance** for the first AWS run. This is the least disruptive fit for the current workflow: Canopy already reads a local prepared snapshot, `canopy train` runs as a normal command, and the optional `--s3-uri` sync preserves artifacts without adding an AWS SDK dependency to training. It also keeps the later two-node experiment on the same compute platform.

This is a pragmatic recommendation, not a claim that AWS is universally best. Revisit [**SageMaker training jobs**](https://docs.aws.amazon.com/sagemaker/latest/dg/customizing-models-training-jobs.html) if we need managed scheduling, repeated jobs, or service-managed execution and artifact handling; those jobs require job configuration such as an execution role, compute selection, S3 inputs, and output configuration. Hugging Face is better treated as a later model-distribution/demo destination: keep training independent, then publish reviewed weights to a [model repository](https://huggingface.co/docs/hub/models-the-hub) and build an app separately with [Spaces](https://huggingface.co/docs/hub/spaces) if needed.

Do not choose an instance type until the target AWS account, region, GPU quota, available budget, and desired runtime are known. Compare the available one-GPU types and current regional cost, then verify the instance's NVIDIA driver is compatible with the project's locked PyTorch CUDA wheel. AWS's [GPU instance guide](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/gpu-instances-started.html) describes supported software requirements; its [driver compatibility guide](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/install-nvidia-driver.html) lists supported drivers by instance type.

## Before launch: confirm the target and limits

- [ ] Confirm the AWS account, region, and operator/profile or instance role.
- [ ] Confirm the maximum spend and maximum wall-clock runtime for the experiment.
- [ ] Check the selected GPU instance quota and availability in that region.
- [ ] Select an existing private S3 bucket and a dedicated prefix for this run. The role should have only the required dataset-read and run-prefix-write permissions.
- [ ] Confirm where the SpaceNet archive or prepared snapshot will be stored and ensure there is enough instance disk for source data, the prepared snapshot, and run artifacts.
- [ ] Review the current instance price and expected EBS/S3 costs before provisioning.

**Do not launch or change cloud resources until the account, region, instance, storage target, and spend limit are explicitly confirmed.** Do not put credentials in the repository, experiment config, or run logs.

## Run sequence

### 1. Prepare the instance and environment

- Launch one temporary GPU instance with a supported NVIDIA driver and enough GPU memory for the checked-in baseline config (`batch_size = 2`, `base_channels = 16`). If it does not fit, stop and make an explicit, versioned config change rather than silently changing settings.
- Use an OS/AMI that can run the project's Python 3.15 and `uv` 0.13 environment. Install the AWS CLI and use an instance role or the approved credential provider.
- Check out the exact Canopy commit to be evaluated, then run `uv sync --locked --extra training`.
- Verify the GPU and driver with `nvidia-smi`; verify PyTorch sees CUDA and that `canopy train --help` works. A requested `--device cuda` must fail rather than fall back if CUDA is unavailable.

### 2. Run an on-instance smoke check

- Use the committed four-tile fixture and `configs/experiments/spacenet2-unet-smoke.toml` to exercise CUDA initialization, local raster loading, one training epoch, checkpoint writing, and the S3 sync path.
- Confirm the run directory and its S3 copy contain `run.json`, resolved/source configs, `history.jsonl`, `best_model.pt`, `best_model.json`, `latest_checkpoint.pt`, and `training-curves.png`.
- Treat this result as an environment/pipeline check only. The fixture has one training tile and two validation tiles.

### 3. Prepare the full snapshot locally on the instance

- Download the chosen SpaceNet 2 AOI data to the instance from the official source and prepare it with `canopy prepare-spacenet2`. Do not use the four-tile fixture or a tiny `--max-tiles` subset for a benchmark run.
- Inspect the manifest, split counts, `previews/split-map.png`, and `previews/label-gallery.png`. Record the snapshot ID and resolve any split or alignment concerns before training.
- Training reads the prepared manifest and raster files from the instance's local disk; it does not fetch data during the training loop.

### 4. Train and preserve resumable state

Run the same `canopy train` entry point as the local smoke run, using the full snapshot and versioned baseline config:

```sh
uv run --locked --extra training canopy train \
  --manifest data/spacenet/prepared/paris-train-v1/manifest.json \
  --config configs/experiments/spacenet2-unet-baseline.toml \
  --device cuda \
  --s3-uri "$CANOPY_RUNS_S3_URI"
```

Set `CANOPY_RUNS_S3_URI` in the shell to the confirmed private bucket prefix; do not commit it. The CLI syncs the run directory after each checkpoint interval and after creating the training curves. Keep the final `latest_checkpoint.pt` for resume and the separate validation-selected `best_model.pt` for evaluation. If training is interrupted, resume from the same manifest/config with `--resume-checkpoint <run-dir>/latest_checkpoint.pt` and the same `--s3-uri`.

Add an `aws-run-notes.md` file to the run directory with the selected instance type, region, GPU/driver, start/end time, and total cost. Do not copy credentials into it. Record the run ID, snapshot ID, commit, and command. Check `run.json`, these notes, and the saved history before evaluating.

### 5. Evaluate, review, and collect outputs

- Review validation metrics and the prediction gallery first. Model selection and any threshold choice belong on validation.
- Once the checkpoint and settings are frozen, run `canopy evaluate --split test` exactly once for the benchmark result. The command writes metrics and a tile-ID prediction gallery; if the run has an S3 destination, evaluation artifacts are synced to the same run prefix.
- Download or otherwise verify the S3 artifacts can be read back. Compare the restored config, metadata, history, and checkpoint paths with the local run directory.
- In the PR, attach the split map, training curves, and selected validation/test examples with captions that state the snapshot, split, run/config/checkpoint, and what to inspect. Clearly label smoke outputs versus full-AOI results.

### 6. Clean up

- Confirm all required outputs are in the private S3 prefix and any needed local logs have been collected.
- Stop or terminate the temporary GPU instance when the run and review are complete. Keep only the artifacts needed for reproducibility; do not leave a GPU instance running idle.

## Completion evidence for issue #3

- [ ] A full-AOI snapshot and reviewed/frozen split are recorded.
- [ ] The same training command completes on one CUDA GPU and records run provenance, hardware, software, settings, and history.
- [ ] An interrupted run resumes from the latest optimizer-bearing checkpoint.
- [ ] Best validation weights are distinct from the resume checkpoint.
- [ ] Validation and post-selection test metrics/galleries are saved and traceable.
- [ ] S3 outputs are private, readable, and match the recorded run. `aws s3 sync` uploads local files to an S3 prefix; it does not remove destination-only objects unless `--delete` is supplied. Canopy deliberately does not pass `--delete`. See the [AWS CLI S3 command guide](https://docs.aws.amazon.com/cli/latest/userguide/cli-services-s3-commands.html).
- [ ] PR comments show the important graphs/results with context; model-quality conclusions are not drawn from the tiny smoke fixture.
