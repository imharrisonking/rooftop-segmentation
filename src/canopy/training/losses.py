"""Loss functions for geospatial segmentation with unobserved pixels."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional


def masked_binary_cross_entropy_sum(
    logits: Tensor,
    target: Tensor,
    valid: Tensor,
    *,
    positive_weight: float,
) -> tuple[Tensor, int]:
    """Sum weighted binary cross entropy over observed pixels only.

    Args:
        logits: Raw model outputs with one channel per pixel.
        target: Binary reference mask with the same shape as the logits.
        valid: Mask identifying observed pixels; nodata pixels are false/zero.
        positive_weight: Weight applied to building pixels.

    Returns:
        Differentiable loss sum and the count of included pixels. A zero count
        returns a zero-valued tensor connected to the logits.

    Raises:
        ValueError: If input shapes differ or the positive weight is invalid.
    """
    if logits.shape != target.shape or logits.shape != valid.shape:
        raise ValueError("logits, target, and valid masks must have identical shapes")
    if positive_weight <= 0:
        raise ValueError("positive_weight must be positive")
    valid_pixels = valid >= 0.5
    valid_count = int(valid_pixels.sum().item())
    if not valid_count:
        return logits.sum() * 0, 0
    pixel_loss = functional.binary_cross_entropy_with_logits(
        logits,
        target,
        pos_weight=torch.tensor(
            [positive_weight], dtype=logits.dtype, device=logits.device
        ),
        reduction="none",
    )
    return (pixel_loss * valid_pixels).sum(), valid_count
