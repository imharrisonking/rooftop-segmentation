# Cloud training run plan

**Status: planned; no AWS resources have been launched.** This plan covers the first full SpaceNet 2 U-Net run on one AWS GPU and the checks needed to complete [issue #3](https://github.com/imharrisonking/canopy/issues/3). The four-tile fixture verifies the software path only; it is not suitable for model benchmarking.

## Platform recommendation

**The platform choice is still open.** EC2 is the straightforward choice if we want to satisfy issue #3 literally and keep the single-GPU run on the same cloud planned for the later two-node experiment. Canopy already reads a local snapshot, runs as a normal command, and can sync artifacts to S3 without an AWS SDK dependency in the training loop.

[Modal](https://modal.com/docs/guide/gpu) is a credible alternative—and probably the smoother developer experience for a one-off single-GPU run. A thin Modal wrapper could mount a persistent volume and invoke the existing `canopy train` command; the model and training code need not become Modal-specific. Modal also bills GPU/CPU/memory by active use and supports persisted volumes and checkpoint/resume patterns, so it avoids managing an EC2 VM. The trade-offs are an extra wrapper, staging the dataset and outputs into Modal or configuring AWS credentials from Modal to use S3, and a provider-specific run path. Modal function calls have a 24-hour maximum timeout; checkpoints are the documented way to make longer work resumable.

At the current published list rates, an A10 on Modal is about $0.99/GPU-hour before CPU, memory, or region adjustments. For illustration, adding 2 physical CPU cores and 16 GiB of RAM comes to roughly $1.21/hour before any region multiplier. That's the same general cost range as a `g5.xlarge`, but not an apples-to-apples GPU or billing model: AWS bundles that instance's CPU and RAM into its instance-hour price. See [Modal pricing](https://modal.com/pricing) and [Modal volumes](https://modal.com/docs/guide/volumes) for current rates and storage terms.

**My recommendation:** use Modal for the first baseline if the priority is learning the model/training workflow with minimal cloud operations, and keep AWS EC2 for issue #12's two-node experiment. If keeping issue #3's original AWS acceptance criteria and an AWS-first workflow is more important, use EC2 instead. Do not run both platforms just to compare them unless we decide that comparison is worth the extra time/cost. SageMaker is another option if managed, repeated training jobs become valuable; its jobs require configuration such as an execution role, compute selection, S3 inputs, and output configuration ([SageMaker training-job guide](https://docs.aws.amazon.com/sagemaker/latest/dg/customizing-models-training-jobs.html)). Hugging Face is better treated as a later model-distribution/demo destination: keep training independent, then publish reviewed weights to a [model repository](https://huggingface.co/docs/hub/models-the-hub) and build an app separately with [Spaces](https://huggingface.co/docs/hub/spaces) if needed.

Do not choose an instance type until the target AWS account, region, GPU quota, available budget, and desired runtime are known. Compare the available one-GPU types and current regional cost, then verify the instance's NVIDIA driver is compatible with the project's locked PyTorch CUDA wheel. AWS's [GPU instance guide](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/gpu-instances-started.html) describes supported software requirements; its [driver compatibility guide](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/install-nvidia-driver.html) lists supported drivers by instance type.

### Initial size and cost estimate

The current model has about 1.96 million parameters, trains on 650 × 650 RGB tiles with batch size 2, and uses AdamW. Its FP32 Adam moment tensors are roughly 16 MB; activation/workspace memory is the larger unknown. **I would plan for at least 16 GB of GPU memory; 24 GB gives comfortable headroom** for this configuration and follow-up experiments. A provisional, cost-conscious candidate is `g5.xlarge`: one NVIDIA A10G (24 GB marketed GPU memory), 4 vCPUs, and 16 GiB host RAM. This is a starting point, not a final selection; measure actual peak CUDA memory and loading throughput on the smoke run. The [G5 specifications](https://aws.amazon.com/ec2/instance-types/g5/) list the GPU memory and instance sizes.

For a rough compute-only estimate, Linux shared-tenancy `g5.xlarge` in US East (N. Virginia) is listed at about **$1.006 per instance-hour** in public price-list data last fetched 2026-12-08 ([price-list-derived reference](https://gpu.gl/provider/aws/)). That is about **$4 for 4 hours**, **$8 for 8 hours**, or **$10 for 10 hours**. A first-run budget window of 4–8 hours would therefore be roughly $4–$8 for compute, but it is not a runtime prediction: we have not benchmarked a full Paris epoch on CUDA. Measure one full-AOI epoch before deciding whether the 30-epoch config fits that window. Check the [AWS Pricing Calculator](https://calculator.aws/#/createCalculator/ec2-enhancement) for the chosen region and configuration. EBS, S3, data transfer where applicable, taxes, and reruns are additional; idle running time also counts.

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
