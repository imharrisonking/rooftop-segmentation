# Cloud training run plan

**Status: smoke training completed; wrapper path fix needs remote verification.** The first invocation failed while importing Rasterio because the slim image lacked `libexpat.so.1`; the image now installs Debian's `libexpat1` package. The follow-up completed its one-epoch training and validation, then failed while converting Canopy's resolved run path to a path relative to Modal's symlinked Volume mount. The wrapper now resolves both paths before making them relative. Rerun with the same run ID to verify it finds the completed checkpoint and returns the Volume-relative path; this fixture is not suitable for model benchmarking.

## Platform recommendation

Use **Modal for the first single-GPU baseline**. The checked-in `scripts/modal_training.py` adapter mounts a persistent Modal Volume and calls the existing Canopy training/evaluation functions. The U-Net, data loading, loss, optimizer, checkpoint selection, and metrics remain in `src/canopy/`; Modal is not a second training implementation. The wrapper syncs the locked project environment, packages the `canopy` source, and commits the Modal Volume after every resume checkpoint.

Issue #3 is being adapted to use Modal for its first full-GPU run; issue #12 remains on AWS for the separate two-node experiment. EC2 is still a valid alternative when AWS infrastructure practice or AWS-local data access is the priority. Modal has a 24-hour function timeout and may preempt/retry runs; the stable run ID and per-checkpoint Volume commits let a retried wrapper resume instead of restarting. Modal's docs recommend persistent Volumes for checkpoints and state.

## Data storage choice

Use a Modal Volume as the working copy for the prepared snapshot and run outputs. A Volume is Modal-managed persistent storage mounted as a filesystem and is suited to re-reading the same tiles over multiple epochs and writing resumable checkpoints. It is not backed by a user-owned S3 bucket.

Modal's [`CloudBucketMount`](https://modal.com/docs/guide/cloud-bucket-mounts) can mount S3, including read-only access, but it is a separate mount mechanism built on S3 Mountpoint rather than a Modal Volume backed by S3. Modal documents limitations on file operations such as rename and append; Canopy writes checkpoints atomically using temporary files and rename. Repeated GeoTIFF reads during training would also go back through the remote bucket. Therefore, do not place the active run directory on an S3 mount. If S3 is the canonical archive, copy a prepared snapshot into the Modal Volume once for the training run, and keep an S3 copy only if it is useful for AWS reuse or archival. A one-time S3-to-Volume staging step is possible but is not yet part of the adapter.

The current model has about 1.96 million parameters, trains on 650 × 650 RGB tiles with batch size 2, and uses AdamW. Its FP32 Adam moment tensors are roughly 16 MB; activation/workspace memory is the larger unknown. Plan for at least 16 GB of GPU memory. Modal's A10 offering is a sensible first candidate; verify its assigned VRAM and image compatibility in the workspace before running. Measure actual CUDA peak memory during the smoke run rather than sizing from parameter count alone.

At current published list rates, Modal's A10 GPU component is about $0.99/GPU-hour before CPU, memory, or region adjustments. For illustration, adding 2 physical CPU cores and 16 GiB of RAM comes to roughly $1.21/hour before any region multiplier: about $4.85 for 4 hours or $9.70 for 8 hours. This is not a run-time promise; we have not measured a full-AOI epoch on Modal. Modal Volumes have a separate storage policy/allowance; check the current [pricing page](https://modal.com/pricing) before uploading the full snapshot.

For an EC2 alternative, the Linux shared-tenancy `g5.xlarge` in US East (N. Virginia) is listed at about $1.006 per instance-hour in public price-list data last fetched 2026-12-08 ([price-list-derived reference](https://gpu.gl/provider/aws/)). EC2 bundles its CPU and RAM into the instance-hour price; use the [AWS Pricing Calculator](https://calculator.aws/#/createCalculator/ec2-enhancement) for an authoritative estimate in the selected region. EBS, S3, egress, taxes, and reruns are additional for either platform.

SageMaker remains an option if managed, repeated training jobs become valuable; its jobs require configuration such as an execution role, compute selection, S3 inputs, and output configuration ([SageMaker training-job guide](https://docs.aws.amazon.com/sagemaker/latest/dg/customizing-models-training-jobs.html)). Hugging Face is better treated as a later model-distribution/demo destination: keep training independent, then publish reviewed weights to a [model repository](https://huggingface.co/docs/hub/models-the-hub) and build an app separately with [Spaces](https://huggingface.co/docs/hub/spaces) if needed.

## Data storage choice

Use the Modal Volume as the active filesystem for the prepared snapshot and run outputs. It is persistent Modal-managed storage, **not an S3-backed volume**. Modal's [`CloudBucketMount`](https://modal.com/docs/guide/cloud-bucket-mounts) can mount S3 separately, including read-only access, but it uses S3 Mountpoint semantics and is optimized for large sequential reads. Canopy reads GeoTIFFs repeatedly across epochs and writes checkpoints atomically using temporary files and rename; Modal documents S3-mount limitations for operations such as rename and append. Therefore, don't put the active training run or checkpoints on a CloudBucketMount.

If the authoritative dataset is already in S3, a read-only mount can be considered for a one-time staging copy into the Modal Volume, after checking credentials, cross-cloud transfer, and access costs. For the initial smoke and baseline, the simpler path is to prepare the snapshot locally once and upload it with `modal volume put`. Keep a separate S3 archive only if it is useful for AWS issue #12 or long-term backup.

Before a Modal run, confirm the Modal workspace, billing/payment setup, execution region preference, and budget cap. If choosing the EC2 alternative, also confirm AWS account, region, GPU quota, and driver compatibility with the locked CUDA wheel; see AWS's [GPU instance guide](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/gpu-instances-started.html) and [driver compatibility guide](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/install-nvidia-driver.html).

## Modern techniques without overdesigning

The current U-Net is a reproducible **baseline**, not a claim of state-of-the-art segmentation. Keep the first full-AOI run in eager FP32 so it gives us a clear reference. Model-family comparisons belong in [issue #4](https://github.com/imharrisonking/canopy/issues/4); optimization belongs in [single-GPU profiling issue #5](https://github.com/imharrisonking/canopy/issues/5).

Use this order after recording the reference run:

1. **Profile first.** Record steady-state tiles/second, peak GPU memory, GPU utilization, and input-loading time. Determine whether the bottleneck is feature-map memory, GPU compute, or Rasterio/data loading.
2. **Try mixed precision.** Compare CUDA autocast with BF16 or FP16 on the same snapshot and config. Use gradient scaling when needed for FP16. Keep the reference run and compare validation metrics and predictions as well as throughput and memory. See [PyTorch AMP](https://docs.pytorch.org/docs/stable/amp.html).
3. **Tune input throughput.** Only if profiling shows the GPU is waiting on data, benchmark a small number of `num_workers` and pinned-memory settings. The current pipeline reads 650 × 650 GeoTIFFs from local disk, so measure before adding caching or storage services.
4. **Try `torch.compile` only if worthwhile.** Compare the compile/startup cost separately from steady-state performance and check quality on the same validation split. Do not retain it if the full run does not benefit. See [PyTorch compiler guidance](https://docs.pytorch.org/docs/stable/torch.compiler.html).
5. **Use distributed training only for a measured need.** [Issue #12](https://github.com/imharrisonking/canopy/issues/12) can test ordinary data-parallel training across two GPUs and report whether communication costs are justified.

DeepSpeed **ZeRO is not a sensible default for this baseline**. ZeRO partitions optimizer state (stage 1), gradients (stage 2), and parameters as well (stage 3) across data-parallel ranks; it targets memory pressure from replicated training state. The current base-width-16 U-Net has about 1.96 million parameters, so its FP32 Adam moment tensors are only about 16 MB before overhead. Full-resolution activations are more likely to dominate memory. Distributed sharding offers no cross-rank savings on a single GPU; CPU/NVMe offload variants exist, but would add needless complexity here. Reconsider ZeRO/FSDP only if profiling a larger model shows model/optimizer state—not activations or input loading—is the memory limit. See the [DeepSpeed ZeRO overview](https://github.com/deepspeedai/deepspeed/blob/master/docs/_tutorials/zero.md).

## Before launch: confirm the target and limits

- [ ] Confirm the Modal workspace and who can create/use the persistent Volume.
- [ ] Confirm the maximum spend and maximum wall-clock runtime for the experiment.
- [ ] Choose the Modal GPU and region, considering availability, pricing, and CUDA compatibility.
- [ ] Decide whether the snapshot and outputs will live only in the Modal Volume or also be exported to a private S3 prefix.
- [ ] Confirm the storage plan and estimate Volume charges before uploading the full snapshot.

**Do not launch or change cloud resources until workspace, region, storage target, and spend limit are explicitly confirmed.** Do not put credentials in the repository, experiment config, or run logs.

## Run sequence

### 1. Prepare the Modal environment

- Install the project and training extra with `uv sync --locked --extra training` and authenticate the Modal CLI to the confirmed workspace. Modal is a project dependency.
- Create the version-2 persistent Volume named `canopy-spacenet` with the documented commands below. The backend version is selected separately with `--version=2`, so it is not repeated in the resource name. The wrapper references the named Volume but does not create or delete cloud storage implicitly.
- Run from a clean Git checkout. The Modal adapter packages the exact `canopy` source, installs the `libexpat1` system library required by Rasterio, and uses `Image.uv_sync` with the locked training extra on Python 3.15.
- Canopy emits timestamped INFO logs for dataset readiness, run/resume setup, epoch starts and results, checkpoint saves, and evaluation metrics. The CLI and Modal adapter enable these logs; there are no per-batch messages.
- Confirm a Modal A10 GPU is available and that the image can initialize CUDA. A requested `--device cuda` must fail rather than fall back if CUDA is unavailable.

### 2. Stage data and run a cloud smoke check

- Create a new version-2 volume and upload a prepared snapshot to it. Review the Volume name and destination before creating or replacing cloud data:

  ```sh
  uv run --locked modal volume create canopy-spacenet --version=2
  uv run --locked modal volume put \
    canopy-spacenet \
    data/spacenet/prepared/paris-tiny-smoke \
    /datasets/paris-tiny-smoke
  ```

  `modal volume put` copies the local snapshot; training reads it from the mounted filesystem.
- Use the committed four-tile fixture and `spacenet2-unet-smoke.toml` to exercise CUDA initialization, local raster loading, one training epoch, checkpoint persistence, and evaluation.
- Confirm the Volume contains `run.json`, resolved/source configs, `history.jsonl`, `best_model.pt`, `best_model.json`, `latest_checkpoint.pt`, and `training-curves.png`.
- Treat this result as an environment/pipeline check only. The fixture has one training tile and two validation tiles.

### 3. Prepare and upload the full snapshot

- Prepare the chosen SpaceNet 2 AOI with `canopy prepare-spacenet2` on a machine with enough local disk, then upload the prepared snapshot to the Modal Volume. Do not use the four-tile fixture or a tiny `--max-tiles` subset for a benchmark run.
- Inspect the manifest, split counts, `previews/split-map.png`, and `previews/label-gallery.png`. Record the snapshot ID and resolve any split or alignment concerns before training.
- The Modal function reads the prepared manifest and raster files from the mounted Volume; it does not fetch data during the training loop.

### 3a. Run a budget-bounded pilot before the full baseline

Prepare a stratified 128-tile snapshot from the full local AOI archive using `--max-tiles 128`, then inspect its manifest and previews. The checked-in `spacenet2-unet-pilot-128.toml` retains the baseline U-Net width and batch size but limits training to five epochs. This is intended to measure elapsed time and CUDA peak allocated/reserved memory and provide a rough validation signal; it is not a benchmark. For the agreed one-hour cap, the pilot train function is limited to 50 minutes and its separate validation evaluation to 10 minutes. Keep the held-out test split untouched.

Upload the reviewed snapshot to a dedicated path and run the pilot:

```sh
uv run --locked modal volume put \
  canopy-spacenet \
  data/spacenet/prepared/paris-pilot-128 \
  /datasets/paris-pilot-128

uv run --locked --extra training modal run \
  scripts/modal_training.py \
  --action train \
  --manifest datasets/paris-pilot-128/manifest.json \
  --config spacenet2-unet-pilot-128.toml \
  --run-id modal-pilot-128
```

Review the logged epoch durations, peak CUDA memory, validation history and gallery. Evaluate the validation split separately if needed, and keep the total compute/storage/transfer within the agreed $5 and one-hour pilot cap before proceeding to the full 30-epoch baseline.

### 4. Train and preserve resumable state

Run the thin adapter, which calls the same `train_model` implementation as the local CLI:

```sh
uv run --locked --extra training modal run \
  scripts/modal_training.py \
  --action train \
  --manifest datasets/paris-train-v1/manifest.json \
  --config spacenet2-unet-baseline.toml
```

The wrapper chooses a UTC timestamp as its default Modal run ID (or uses the supplied `--run-id`), commits the Volume after each checkpoint, and resumes from that run's latest checkpoint after a preemption/retry. To manually resume, pass the printed `--run-id` again. The terminal stream and Modal invocation logs show progress; the command prints the Canopy run path as `runs/<modal-run-id>/<canopy-run-directory>`. A new Canopy run folder is named `<UTC-timestamp>-<experiment>`; the full snapshot ID is recorded in `run.json`, not repeated in the folder name. Durable outputs such as weights, history, config, metadata, and training curves live in the `canopy-spacenet` Volume (logs themselves are not copied into the run directory).

For example, find the run folder and download the smoke artifacts locally:

```sh
uv run --locked modal volume ls canopy-spacenet runs/modal-smoke-1
uv run --locked modal volume get canopy-spacenet \
  runs/modal-smoke-1 \
  ./modal-smoke-1-results
```

Add a `cloud-run-notes.md` file to the run directory with the provider, Modal GPU/region, start/end time, and total cost. Do not copy credentials into it. Record the run ID, snapshot ID, commit, and command. Check `run.json`, these notes, and the saved history before evaluating.

### 5. Evaluate, review, and collect outputs

- Review validation metrics and the prediction gallery first. Model selection and any threshold choice belong on validation.
- Use the wrapper with `--action evaluate --split validation` first. Once the checkpoint and settings are frozen, run it with `--split test` exactly once for the benchmark result.
- After evaluation, download the run directory from the Volume and verify the config, metadata, history, checkpoint, metrics, and galleries are readable. The evaluator's returned path points to `evaluation/<split>/metrics.json`; the prediction gallery is beside it.
- In the PR, attach the split map, training curves, and selected validation/test examples with captions that state the snapshot, split, run/config/checkpoint, and what to inspect. Clearly label smoke outputs versus full-AOI results.

### 6. Clean up

- Confirm all required outputs are persisted in the Modal Volume and any needed local copies are collected.
- Stop compute when the run completes. Modal functions scale to zero after the invocation; retain or remove the persistent Volume only after reviewing its contents and storage cost.

## Completion evidence for issue #3

- [ ] A full-AOI snapshot and reviewed/frozen split are recorded.
- [ ] The Modal wrapper completes on one CUDA GPU and records run provenance, hardware, software, settings, and history.
- [ ] An interrupted run resumes from the latest optimizer-bearing checkpoint.
- [ ] Best validation weights are distinct from the resume checkpoint.
- [ ] Validation and post-selection test metrics/galleries are saved and traceable.
- [ ] Modal Volume outputs persist, are readable back, and match the recorded run. If S3 export is chosen, verify the private prefix and artifacts separately.
- [ ] PR comments show the important graphs/results with context; model-quality conclusions are not drawn from the tiny smoke fixture.
