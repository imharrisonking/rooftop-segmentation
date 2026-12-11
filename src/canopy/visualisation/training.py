"""Saved training curves and prediction galleries for review."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from canopy.visualisation import FIGURE_DPI
from canopy.visualisation.data import load_pyplot, stretch_rgb_for_display

if TYPE_CHECKING:
    from canopy.evaluation.runner import PredictionExample

GALLERY_PREVIEW_TILES_PER_PAGE = 4


def render_training_curves(history_path: Path, output_path: Path) -> None:
    """Plot train/validation loss and validation foreground metrics.

    Args:
        history_path: JSON Lines file with one training record per epoch.
        output_path: Destination PNG path; parent directories are created.

    Raises:
        ValueError: If the history contains no epoch records.
        OSError: If the history cannot be read or the figure cannot be written.
    """
    records = [
        json.loads(line)
        for line in history_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not records:
        raise ValueError(f"Training history has no epoch records: {history_path}")
    plt = load_pyplot()
    epochs = [record["epoch"] for record in records]
    figure, (loss_axis, score_axis) = plt.subplots(1, 2, figsize=(11, 4.5))
    loss_axis.plot(
        epochs,
        [record["train"]["loss"] for record in records],
        marker="o",
        label="train",
    )
    loss_axis.plot(
        epochs,
        [record["validation"]["loss"] for record in records],
        marker="o",
        label="validation",
    )
    loss_axis.set_title("Pixel-weighted BCE loss")
    loss_axis.set_xlabel("Epoch")
    loss_axis.set_ylabel("Loss")
    loss_axis.legend()
    for metric in ("iou", "precision", "recall", "dice"):
        score_axis.plot(
            epochs,
            [record["validation"][metric] for record in records],
            marker="o",
            label=metric,
        )
    score_axis.set_title("Validation foreground metrics")
    score_axis.set_xlabel("Epoch")
    score_axis.set_ylabel("Score")
    score_axis.set_ylim(0, 1)
    score_axis.legend()
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(figure)


def render_prediction_gallery(
    examples: list[PredictionExample], output_dir: Path, *, split: str
) -> list[Path]:
    """Save RGB, reference, prediction, and error-overlay panels.

    Error overlays use green for true positives, red for false positives, and
    blue for false negatives. Invalid pixels are shown in gray in the reference
    panel and excluded from the error overlay.

    Render four tile rows per square JPEG page; unused rows stay blank.

    Args:
        examples: Ordered model predictions and matching image/target arrays.
        output_dir: Split-specific evaluation directory.
        split: Evaluated split name used in the figure title.

    Returns:
        Numbered JPEG paths in display order.

    Raises:
        ValueError: If there are no examples to render.
        OSError: If the figure cannot be written.
    """
    if not examples:
        raise ValueError("No prediction examples are available for the gallery")
    output_dir.mkdir(parents=True, exist_ok=True)
    pages = []
    for start in range(0, len(examples), GALLERY_PREVIEW_TILES_PER_PAGE):
        page = start // GALLERY_PREVIEW_TILES_PER_PAGE + 1
        preview_path = output_dir / f"prediction-gallery-preview-{page:02d}.jpg"
        _render_prediction_panels(
            examples[start : start + GALLERY_PREVIEW_TILES_PER_PAGE],
            preview_path,
            split=f"{split} · page {page}",
        )
        pages.append(preview_path)
    for existing in output_dir.glob("prediction-gallery-preview-*.jpg"):
        if existing.stem.rsplit("-", 1)[-1].isdecimal() and existing not in pages:
            existing.unlink()
    return pages


def _render_prediction_panels(
    examples: list[PredictionExample], output_path: Path, *, split: str
) -> None:
    """Render one four-column page directly from prediction arrays."""
    plt = load_pyplot()
    columns = 4
    figure, axes = plt.subplots(
        GALLERY_PREVIEW_TILES_PER_PAGE, columns, figsize=(16, 16)
    )
    for axis in axes.flat:
        axis.set_axis_off()
    for row, example in enumerate(examples):
        image = np.asarray(example["image"])
        target = np.asarray(example["target"], dtype=bool)
        valid = np.asarray(example["valid"], dtype=bool)
        prediction = np.asarray(example["prediction"], dtype=bool)
        rgb = stretch_rgb_for_display(image, valid)
        reference_rgb = np.full((*target.shape, 3), 0.94, dtype=np.float32)
        reference_rgb[target] = (0.08, 0.55, 0.27)
        reference_rgb[~valid] = (0.55, 0.55, 0.55)
        prediction_rgb = np.full((*prediction.shape, 3), 0.94, dtype=np.float32)
        prediction_rgb[prediction & valid] = (0.08, 0.55, 0.27)
        prediction_rgb[~valid] = (0.55, 0.55, 0.55)

        error_rgb = np.zeros((*target.shape, 3), dtype=np.float32)
        true_positive = target & prediction & valid
        false_positive = ~target & prediction & valid
        false_negative = target & ~prediction & valid
        error_rgb[true_positive] = (0.08, 0.65, 0.24)
        error_rgb[false_positive] = (0.9, 0.15, 0.12)
        error_rgb[false_negative] = (0.12, 0.3, 0.9)
        visible_error = true_positive | false_positive | false_negative
        error_overlay = rgb.copy()
        error_overlay[visible_error] = (
            0.4 * rgb[visible_error] + 0.6 * error_rgb[visible_error]
        )

        panels = (rgb, reference_rgb, prediction_rgb, error_overlay)
        titles = (
            f"RGB · {example['tile_id']}",
            "Reference",
            "Prediction",
            "Errors · green=TP red=FP blue=FN",
        )
        for axis, panel, title in zip(axes[row], panels, titles, strict=True):
            axis.imshow(panel)
            axis.set_title(title)
    figure.suptitle(f"SpaceNet 2 {split} predictions")
    figure.tight_layout()
    try:
        figure.savefig(
            output_path,
            dpi=FIGURE_DPI,
            facecolor="white",
            pil_kwargs={"quality": 92, "subsampling": 0, "optimize": True},
        )
    finally:
        plt.close(figure)
