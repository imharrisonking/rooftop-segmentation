"""Run validation or test evaluation on a prepared SpaceNet split."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Literal, TypedDict, cast

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from canopy.evaluation.metrics import BinaryCounts
from canopy.models.unet import UNet
from canopy.training.config import (
    ExperimentConfig,
    validate_experiment_config,
    validate_guard_band_matches_manifest,
)
from canopy.training.data import SpaceNetDataset, build_data_loader
from canopy.training.losses import masked_binary_cross_entropy_sum

logger = logging.getLogger(__name__)


class PredictionExample(TypedDict):
    """One tile's imagery, reference and prediction for visual review."""

    tile_id: str
    image: NDArray[np.float32]
    target: NDArray[np.float32]
    valid: NDArray[np.bool_]
    prediction: NDArray[np.bool_]


class EvaluationReport(TypedDict):
    """Metrics and provenance for an evaluated checkpoint."""

    dataset_snapshot_id: str
    imagery_product: str
    split: Literal["validation", "test"]
    checkpoint: str
    best_epoch: int | None
    device: str
    threshold: float
    aggregation: str
    empty_foreground_policy: str
    metrics: dict[str, float | int]


def evaluate_model(
    model: nn.Module,
    dataset: SpaceNetDataset,
    *,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    threshold: float,
    positive_weight: float,
    capture_count: int = 0,
) -> tuple[dict[str, float | int], list[PredictionExample]]:
    """Evaluate a model using nodata-aware micro-aggregated pixel metrics.

    Args:
        model: Model returning one building logit channel per pixel.
        dataset: Non-augmented validation or test dataset.
        device: Explicit device used for inference.
        batch_size: Number of images per evaluation batch.
        num_workers: Number of data-loader worker processes.
        threshold: Probability threshold used to classify foreground.
        positive_weight: Positive-class weight used to report BCE loss.
        capture_count: Maximum number of ordered examples to retain for a gallery.

    Returns:
        Aggregate loss/metrics and optional input, target, validity, and
        prediction arrays for the first selected samples.
    """
    loader = build_data_loader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
        pin_memory=device.type == "cuda",
    )
    counts = BinaryCounts()
    loss_total = 0.0
    valid_total = 0
    examples: list[PredictionExample] = []
    model.eval()
    with torch.inference_mode():
        for images, targets, valid, tile_ids in loader:
            images = images.to(device, non_blocking=device.type == "cuda")
            targets = targets.to(device, non_blocking=device.type == "cuda")
            valid = valid.to(device, non_blocking=device.type == "cuda")
            logits = model(images)
            loss_sum, valid_count = masked_binary_cross_entropy_sum(
                logits,
                targets,
                valid,
                positive_weight=positive_weight,
            )
            if valid_count:
                loss_total += float(loss_sum.item())
                valid_total += valid_count
            counts.update(logits, targets, valid, threshold)
            for index, tile_id in enumerate(tile_ids):
                if capture_count and len(examples) >= capture_count:
                    break
                if not capture_count:
                    break
                examples.append(
                    {
                        "tile_id": tile_id,
                        "image": images[index].cpu().numpy(),
                        "target": targets[index, 0].cpu().numpy(),
                        "valid": valid[index, 0].cpu().numpy().astype(bool),
                        "prediction": (torch.sigmoid(logits[index, 0]) >= threshold)
                        .cpu()
                        .numpy(),
                    }
                )
    if valid_total == 0:
        raise ValueError(f"The {dataset.split!r} split contains no observed pixels")
    metrics: dict[str, float | int] = {
        "loss": loss_total / valid_total,
        "sample_count": len(dataset),
        **counts.as_metrics(),
    }
    return metrics, examples


def evaluate_checkpoint(
    manifest_path: Path,
    checkpoint_path: Path,
    *,
    device: torch.device,
    split: Literal["validation", "test"],
    gallery_count: int = 12,
) -> tuple[EvaluationReport, list[PredictionExample]]:
    """Load a saved best model and evaluate it without running training.

    The resolved experiment config is read from the checkpoint's run folder,
    ensuring the architecture, normalization, threshold, and batch settings
    match the original run.

    Args:
        manifest_path: Prepared snapshot manifest to evaluate.
        checkpoint_path: Run-local ``best_model.pt`` state-dictionary file.
        device: Explicit device used for inference.
        split: Validation split, or frozen test split after model selection.
        gallery_count: Maximum number of ordered examples to return for review.

    Returns:
        A report containing snapshot/checkpoint provenance and aggregate
        metrics, plus examples for an optional prediction gallery.

    Raises:
        ValueError: If run metadata, configuration, or split inputs are invalid.
        OSError: If the manifest, checkpoint, config, or raster files cannot be read.
    """
    logger.info(
        "Starting checkpoint evaluation: split=%s checkpoint=%s device=%s",
        split,
        checkpoint_path,
        device,
    )
    checkpoint_path = checkpoint_path.resolve(strict=True)
    run_dir = checkpoint_path.parent
    config_path = run_dir / "resolved-config.json"
    if not config_path.is_file():
        raise ValueError(f"Checkpoint run is missing {config_path.name}")
    config = cast(ExperimentConfig, json.loads(config_path.read_text(encoding="utf-8")))
    validate_experiment_config(config)
    validate_guard_band_matches_manifest(config, manifest_path)
    best_metadata_path = run_dir / "best_model.json"
    best_metadata = (
        json.loads(best_metadata_path.read_text(encoding="utf-8"))
        if best_metadata_path.is_file()
        else None
    )
    dataset = SpaceNetDataset(
        manifest_path,
        split,
        image_scale=float(config["dataset"]["image_scale"]),
        augment=False,
    )
    logger.info(
        "Evaluation data ready: snapshot=%s split=%s tiles=%d",
        dataset.snapshot_id,
        split,
        len(dataset),
    )
    model = UNet(base_channels=int(config["model"]["base_channels"])).to(device)
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    metrics, examples = evaluate_model(
        model,
        dataset,
        device=device,
        batch_size=int(config["dataset"]["batch_size"]),
        num_workers=int(config["dataset"]["num_workers"]),
        threshold=float(config["training"]["threshold"]),
        positive_weight=float(config["training"]["positive_weight"]),
        capture_count=gallery_count,
    )
    report: EvaluationReport = {
        "dataset_snapshot_id": dataset.snapshot_id,
        "imagery_product": dataset.imagery_product,
        "split": split,
        "checkpoint": str(checkpoint_path),
        "best_epoch": best_metadata["epoch"] if best_metadata else None,
        "device": str(device),
        "threshold": float(config["training"]["threshold"]),
        "aggregation": "micro over all observed pixels in the selected split",
        "empty_foreground_policy": (
            "A zero denominator scores 1.0; nodata pixels are excluded."
        ),
        "metrics": metrics,
    }
    logger.info(
        "Evaluation complete: split=%s samples=%d loss=%.5f iou=%.5f "
        "precision=%.5f recall=%.5f dice=%.5f",
        split,
        int(metrics["sample_count"]),
        float(metrics["loss"]),
        float(metrics["iou"]),
        float(metrics["precision"]),
        float(metrics["recall"]),
        float(metrics["dice"]),
    )
    return report, examples
