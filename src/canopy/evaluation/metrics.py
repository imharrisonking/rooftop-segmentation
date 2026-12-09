"""Pixel-level binary segmentation metrics with nodata-aware aggregation."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class BinaryCounts:
    """Aggregated foreground confusion counts over observed pixels.

    Attributes:
        true_positive: Observed building pixels predicted as building.
        false_positive: Observed background pixels predicted as building.
        false_negative: Observed building pixels predicted as background.
    """

    true_positive: int = 0
    false_positive: int = 0
    false_negative: int = 0

    def update(
        self, logits: Tensor, target: Tensor, valid: Tensor, threshold: float
    ) -> None:
        """Add one batch of thresholded predictions to the counts.

        Args:
            logits: Raw model outputs with one channel per pixel.
            target: Binary reference mask with the same shape as the logits.
            valid: Mask identifying pixels included in scoring.
            threshold: Foreground probability threshold between zero and one.
        """
        prediction = torch.sigmoid(logits) >= threshold
        reference = target >= 0.5
        observed = valid >= 0.5
        self.true_positive += int((prediction & reference & observed).sum().item())
        self.false_positive += int((prediction & ~reference & observed).sum().item())
        self.false_negative += int((~prediction & reference & observed).sum().item())

    def as_metrics(self) -> dict[str, float | int]:
        """Return micro-aggregated IoU, precision, recall, and Dice scores.

        For a denominator of zero, return 1.0: in particular, an evaluation
        set with no foreground and no predicted foreground scores perfectly on
        all four foreground metrics.

        Returns:
            Confusion counts and their derived foreground metrics.
        """
        tp, fp, fn = self.true_positive, self.false_positive, self.false_negative
        union = tp + fp + fn
        predicted = tp + fp
        actual = tp + fn
        dice_denominator = 2 * tp + fp + fn
        return {
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": fn,
            "iou": tp / union if union else 1.0,
            "precision": tp / predicted if predicted else 1.0,
            "recall": tp / actual if actual else 1.0,
            "dice": 2 * tp / dice_denominator if dice_denominator else 1.0,
        }
