"""Reproducible single-device U-Net training and resumable checkpoints."""

from __future__ import annotations

import json
import logging
import random
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from torch import nn

from canopy.evaluation.metrics import BinaryCounts
from canopy.evaluation.runner import evaluate_model
from canopy.models.unet import UNet
from canopy.training.config import (
    ExperimentConfig,
    load_experiment_config,
    validate_spatial_split_matches_manifest,
)
from canopy.training.data import SpaceNetDataset, SplitName, build_data_loader
from canopy.training.losses import masked_binary_cross_entropy_sum
from canopy.training.run_artifacts import (
    append_epoch_record,
    create_run_directory,
    save_best_model,
    save_resume_checkpoint,
    write_json_atomically,
)
from canopy.visualisation.training import render_training_curves

logger = logging.getLogger(__name__)


class TrainingError(RuntimeError):
    """Raised when a requested training or evaluation setup is unavailable."""


def _reset_peak_cuda_memory(device: torch.device) -> None:
    """Reset CUDA high-water marks before measuring a training run."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)


def _log_peak_cuda_memory(device: torch.device) -> None:
    """Log CUDA allocator high-water memory in GiB when training on CUDA."""
    if device.type != "cuda":
        return
    torch.cuda.synchronize(device)
    gib = 1024**3
    logger.info(
        "CUDA peak memory so far: allocated=%.2f GiB reserved=%.2f GiB",
        torch.cuda.max_memory_allocated(device) / gib,
        torch.cuda.max_memory_reserved(device) / gib,
    )


def resolve_device(name: str) -> torch.device:
    """Validate and return an explicitly requested PyTorch device.

    Args:
        name: ``cpu``, ``mps``, ``cuda``, or an indexed CUDA device name.

    Returns:
        The requested device when it is available.

    Raises:
        TrainingError: If the device name is invalid or unavailable.
    """
    try:
        device = torch.device(name)
    except (RuntimeError, ValueError) as error:
        raise TrainingError(f"Unsupported device {name!r}") from error
    if device.type == "cuda" and not torch.cuda.is_available():
        raise TrainingError(
            f"CUDA device {name!r} was requested, but CUDA is unavailable; "
            "choose --device cpu explicitly for a CPU run"
        )
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise TrainingError(
            "MPS device was requested, but PyTorch MPS is unavailable; "
            "choose --device cpu explicitly for a CPU run"
        )
    if device.type not in {"cpu", "cuda", "mps"}:
        raise TrainingError(f"Unsupported device type {device.type!r}")
    return device


def train_model(
    manifest_path: Path,
    config_path: Path,
    *,
    device_name: str,
    runs_dir: Path,
    resume_checkpoint: Path | None = None,
    checkpoint_callback: Callable[[Path], None] | None = None,
) -> Path:
    """Train the configured binary U-Net and save a traceable run directory.

    Validation is performed after every epoch. The best weights are selected
    by validation IoU (with lower validation loss as a tie-break), while the
    latest checkpoint separately preserves optimizer and resume state.

    Args:
        manifest_path: Prepared snapshot manifest used for all data splits.
        config_path: Versioned TOML experiment configuration.
        device_name: Explicit CPU, MPS, or CUDA device name.
        runs_dir: Parent directory for newly created training runs.
        resume_checkpoint: Optional latest checkpoint from an existing run.
        checkpoint_callback: Optional storage hook called after each resume
            checkpoint is written.

    Returns:
        The run directory containing configs, metadata, history, and weights.

    Raises:
        TrainingError: If the selected device is unavailable or resume state
            does not match the requested run.
        ValueError: If the config, manifest, or data splits are invalid.
        OSError: If source data or run outputs cannot be read or written.
    """
    training_started = time.perf_counter()
    logger.info(
        "Starting training setup: manifest=%s config=%s requested_device=%s",
        manifest_path,
        config_path,
        device_name,
    )
    config = load_experiment_config(config_path)
    config_path = config_path.resolve(strict=True)
    device = resolve_device(device_name)
    seed = int(config["experiment"]["seed"])
    _seed_random_generators(seed, device)
    manifest_path = manifest_path.resolve(strict=True)
    validate_spatial_split_matches_manifest(config, manifest_path)
    logger.info("Loading training and validation tiles from %s", manifest_path)
    train_dataset = _make_dataset(manifest_path, "train", config)
    validation_dataset = _make_dataset(manifest_path, "validation", config)
    logger.info(
        "Dataset ready: snapshot=%s train_tiles=%d validation_tiles=%d",
        train_dataset.snapshot_id,
        len(train_dataset),
        len(validation_dataset),
    )

    if resume_checkpoint is None:
        run_dir = create_run_directory(
            runs_dir, config, config_path, train_dataset, device
        )
    else:
        resume_checkpoint = resume_checkpoint.resolve(strict=True)
        run_dir = resume_checkpoint.parent
        saved_config_path = run_dir / "resolved-config.json"
        if not saved_config_path.is_file():
            raise TrainingError(f"Resume run is missing {saved_config_path.name}")
        saved_config = json.loads(saved_config_path.read_text(encoding="utf-8"))
        if saved_config != config:
            raise TrainingError("Resume config differs from the original run config")
        run_metadata_path = run_dir / "run.json"
        run_metadata = json.loads(run_metadata_path.read_text(encoding="utf-8"))
        if run_metadata.get("dataset_snapshot_id") != train_dataset.snapshot_id:
            raise TrainingError(
                "Resume manifest does not match the original dataset snapshot"
            )

    train_generator = torch.Generator().manual_seed(seed)
    train_loader = build_data_loader(
        train_dataset,
        batch_size=int(config["dataset"]["batch_size"]),
        num_workers=int(config["dataset"]["num_workers"]),
        shuffle=True,
        generator=train_generator,
        pin_memory=device.type == "cuda",
    )
    model = UNet(base_channels=int(config["model"]["base_channels"])).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"].get("weight_decay", 0.0)),
    )
    start_epoch = 1
    best_iou = -1.0
    best_loss = float("inf")
    if resume_checkpoint is not None:
        logger.info("Resuming training from checkpoint: %s", resume_checkpoint)
        checkpoint = torch.load(
            resume_checkpoint, map_location=device, weights_only=True
        )
        required_state = {
            "model_state_dict",
            "optimizer_state_dict",
            "epoch",
            "best_validation_iou",
            "best_validation_loss",
            "data_loader_rng_state",
            "torch_rng_state",
        }
        if not required_state.issubset(checkpoint):
            raise TrainingError(
                "Resume file is not a Canopy latest training checkpoint"
            )
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_iou = float(checkpoint["best_validation_iou"])
        best_loss = float(checkpoint["best_validation_loss"])
        train_generator.set_state(checkpoint["data_loader_rng_state"])
        torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
        if device.type == "cuda" and "cuda_rng_states" in checkpoint:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_states"])

    total_epochs = int(config["training"]["epochs"])
    logger.info(
        "Training run ready: run_dir=%s device=%s epochs=%d batch_size=%d "
        "num_workers=%d resume=%s",
        run_dir,
        device,
        total_epochs,
        int(config["dataset"]["batch_size"]),
        int(config["dataset"]["num_workers"]),
        resume_checkpoint is not None,
    )
    if start_epoch > total_epochs:
        raise TrainingError(
            f"Checkpoint is already at epoch {start_epoch - 1}, which reaches "
            f"the configured total of {total_epochs} epochs"
        )

    _reset_peak_cuda_memory(device)
    history_path = run_dir / "history.jsonl"
    for epoch in range(start_epoch, total_epochs + 1):
        epoch_started = time.perf_counter()
        logger.info("Epoch %d/%d started", epoch, total_epochs)
        train_metrics = _train_epoch(
            model,
            train_loader,
            optimizer,
            device,
            positive_weight=float(config["training"]["positive_weight"]),
            threshold=float(config["training"]["threshold"]),
        )
        validation_metrics, _ = evaluate_model(
            model,
            validation_dataset,
            device=device,
            batch_size=int(config["dataset"]["batch_size"]),
            num_workers=int(config["dataset"]["num_workers"]),
            threshold=float(config["training"]["threshold"]),
            positive_weight=float(config["training"]["positive_weight"]),
        )
        val_iou = float(validation_metrics["iou"])
        val_loss = float(validation_metrics["loss"])
        is_best = val_iou > best_iou or (val_iou == best_iou and val_loss < best_loss)
        if is_best:
            best_iou, best_loss = val_iou, val_loss
            save_best_model(model, run_dir / "best_model.pt")
            write_json_atomically(
                {
                    "epoch": epoch,
                    "selection_metric": "validation_iou",
                    "selection_tiebreak": "validation_loss",
                    "validation": validation_metrics,
                },
                run_dir / "best_model.json",
            )
            logger.info(
                "New best model: epoch=%d validation_iou=%.5f validation_loss=%.5f",
                epoch,
                val_iou,
                val_loss,
            )

        epoch_record = {
            "epoch": epoch,
            "train": train_metrics,
            "validation": validation_metrics,
            "best_model_updated": is_best,
        }
        append_epoch_record(history_path, epoch_record)
        checkpoint_interval = int(config["training"]["checkpoint_interval"])
        if epoch % checkpoint_interval == 0 or epoch == total_epochs:
            checkpoint_path = run_dir / "latest_checkpoint.pt"
            save_resume_checkpoint(
                checkpoint_path,
                model,
                optimizer,
                epoch,
                best_iou,
                best_loss,
                train_generator,
            )
            logger.info(
                "Saved resume checkpoint: epoch=%d path=%s", epoch, checkpoint_path
            )
            if checkpoint_callback is not None:
                checkpoint_callback(checkpoint_path)
        logger.info(
            "Epoch %d/%d complete in %.1fs: train_loss=%.5f validation_loss=%.5f "
            "validation_iou=%.5f",
            epoch,
            total_epochs,
            time.perf_counter() - epoch_started,
            float(train_metrics["loss"]),
            val_loss,
            val_iou,
        )
        _log_peak_cuda_memory(device)
    render_training_curves(history_path, run_dir / "training-curves.png")
    logger.info("Saved training curves: %s", run_dir / "training-curves.png")
    logger.info(
        "Training complete: run_dir=%s epochs=%d elapsed=%.1fs",
        run_dir,
        total_epochs,
        time.perf_counter() - training_started,
    )
    return run_dir


def _make_dataset(
    manifest_path: Path, split: SplitName, config: ExperimentConfig
) -> SpaceNetDataset:
    """Create a split dataset using the experiment's fixed normalization.

    Args:
        manifest_path: Prepared snapshot manifest.
        split: Split name to load.
        config: Validated experiment configuration.

    Returns:
        Dataset configured with the saved normalization and augmentation policy.
    """
    return SpaceNetDataset(
        manifest_path,
        split,
        image_scale=float(config["dataset"]["image_scale"]),
        augment=bool(config["dataset"].get("augment", False)),
    )


def _train_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader[
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[str]]
    ],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    positive_weight: float,
    threshold: float,
) -> dict[str, float | int]:
    """Run one optimizer epoch and return valid-pixel-weighted loss.

    Args:
        model: Segmentation model to update.
        loader: Training samples and their valid-pixel masks.
        optimizer: Optimizer that updates model weights.
        device: Explicit compute device.
        positive_weight: Weight applied to building pixels in BCE loss.
        threshold: Probability threshold used for epoch metrics.

    Returns:
        Valid-pixel-weighted loss and micro-aggregated foreground counts/metrics.

    Raises:
        ValueError: If the split contains no observed pixels.
    """
    model.train()
    loss_total = 0.0
    valid_total = 0
    counts = BinaryCounts()
    for images, targets, valid, _ in loader:
        images = images.to(device, non_blocking=device.type == "cuda")
        targets = targets.to(device, non_blocking=device.type == "cuda")
        valid = valid.to(device, non_blocking=device.type == "cuda")
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss_sum, valid_count = masked_binary_cross_entropy_sum(
            logits,
            targets,
            valid,
            positive_weight=positive_weight,
        )
        if not valid_count:
            continue
        loss = loss_sum / valid_count
        loss.backward()
        optimizer.step()
        loss_total += float(loss.detach().item()) * valid_count
        valid_total += valid_count
        counts.update(logits.detach(), targets, valid, threshold=threshold)
    if not valid_total:
        raise ValueError("Training split contains no observed pixels")
    return {"loss": loss_total / valid_total, **counts.as_metrics()}


def _seed_random_generators(seed: int, device: torch.device) -> None:
    """Seed Python, NumPy, and PyTorch random number generators.

    Args:
        seed: Non-negative seed recorded in the experiment configuration.
        device: Selected compute device; accelerator generators are seeded only
            when that accelerator is selected.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
