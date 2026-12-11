"""Unit coverage for deterministic evaluation-gallery selection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

from canopy.evaluation.policy import DEFAULT_GALLERY_COUNT, DEFAULT_GALLERY_SEED
from canopy.evaluation.runner import evaluate_model
from canopy.visualisation.training import render_prediction_gallery


class _MemoryDataset:
    """Small map-style dataset for gallery and full-metric checks."""

    split = "validation"

    def __init__(self) -> None:
        self.samples: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]] = []
        for index in range(40):
            target = torch.zeros((1, 2, 2), dtype=torch.float32)
            if index < 24:
                target[0, 0, 0] = 1.0
            self.samples.append(
                (
                    torch.zeros((3, 2, 2), dtype=torch.float32),
                    target,
                    torch.ones((1, 2, 2), dtype=torch.bool),
                    f"tile-{index:02d}",
                )
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, ...]:
        return self.samples[index]


class _ZeroLogitModel(nn.Module):
    """Return neutral logits for each pixel in a sample batch."""

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return torch.zeros((images.shape[0], 1, *images.shape[-2:]), dtype=images.dtype)


def test_default_gallery_is_seeded_balanced_and_keeps_full_split_metrics(
    tmp_path: Path,
) -> None:
    """Sample 12 foreground and 4 empty tiles without subsampling metrics."""
    dataset = _MemoryDataset()
    model = _ZeroLogitModel()

    metrics, examples = evaluate_model(
        model,
        dataset,  # type: ignore[arg-type]
        device=torch.device("cpu"),
        batch_size=5,
        num_workers=0,
        threshold=0.5,
        positive_weight=1.0,
    )
    repeated_metrics, repeated_examples = evaluate_model(
        model,
        dataset,  # type: ignore[arg-type]
        device=torch.device("cpu"),
        batch_size=5,
        num_workers=0,
        threshold=0.5,
        positive_weight=1.0,
    )
    _, alternate_examples = evaluate_model(
        model,
        dataset,  # type: ignore[arg-type]
        device=torch.device("cpu"),
        batch_size=5,
        num_workers=0,
        threshold=0.5,
        positive_weight=1.0,
        gallery_seed=DEFAULT_GALLERY_SEED + 1,
    )

    selected_ids = [example["tile_id"] for example in examples]
    repeated_ids = [example["tile_id"] for example in repeated_examples]
    alternate_ids = [example["tile_id"] for example in alternate_examples]
    foreground_count = sum(bool(np.any(example["target"] > 0)) for example in examples)

    assert len(examples) == DEFAULT_GALLERY_COUNT
    assert foreground_count == 12
    assert len(examples) - foreground_count == 4
    assert metrics["sample_count"] == len(dataset)
    assert metrics == repeated_metrics
    assert selected_ids == repeated_ids
    assert selected_ids != alternate_ids

    output_path = tmp_path / "prediction-gallery.png"
    render_prediction_gallery(examples, output_path, split="validation")
    with Image.open(tmp_path / "prediction-gallery-preview-01.jpg") as preview:
        assert preview.format == "JPEG"
        assert 0 < preview.width <= 1200
        assert 0 < preview.height <= 2000
    assert output_path.is_file()
    assert len(list(tmp_path.glob("prediction-gallery-preview*.jpg"))) == 4
