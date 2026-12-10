"""Manifest-backed SpaceNet samples and joint geometric augmentation."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
import torch
from torch import Tensor
from torch.utils.data import Dataset

from canopy.data.spacenet_manifest import SplitName

type TileSample = tuple[Tensor, Tensor, Tensor, str]


@dataclass(frozen=True)
class _Sample:
    """Resolved source and target paths for one manifest sample."""

    tile_id: str
    image_path: Path
    mask_path: Path


class SpaceNetDataset(Dataset[TileSample]):
    """Read aligned RGB images and binary masks from a prepared snapshot.

    Images are converted to float32 and divided by ``image_scale``. Labels
    remain binary; value 255 and the raster dataset mask are excluded from
    loss and metrics. Augmentation uses flips and right-angle rotations only,
    so image and target pixels move together without interpolation.
    """

    def __init__(
        self,
        manifest_path: Path,
        split: SplitName,
        *,
        image_scale: float,
        augment: bool = False,
    ) -> None:
        """Index all samples for one split and validate image/mask alignment.

        Args:
            manifest_path: Path to the prepared snapshot's ``manifest.json``.
            split: Dataset split to load.
            image_scale: Divisor that converts source digital numbers to floats.
            augment: Whether to apply random joint flips and, for square tiles,
                quarter turns.

        Raises:
            ValueError: If the manifest is malformed or selected pairs do not
                share image dimensions, transform, and coordinate system.
            OSError: If the manifest or raster files cannot be read.
        """
        if image_scale <= 0:
            raise ValueError("image_scale must be positive")
        self.root = manifest_path.resolve(strict=True).parent
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise TypeError(f"Snapshot manifest must be a JSON object: {manifest_path}")
        entries = manifest.get("samples")
        if not isinstance(entries, list) or not all(
            isinstance(entry, dict) for entry in entries
        ):
            raise TypeError(
                f"Manifest samples must be a list of objects: {manifest_path}"
            )
        self.snapshot_id = str(manifest.get("snapshot_id", "unknown"))
        preparation = manifest.get("preparation", {})
        if not isinstance(preparation, dict):
            raise TypeError("Manifest preparation metadata must be an object")
        self.imagery_product = str(preparation.get("image_product", "unknown"))
        self.split_counts = {
            name: sum(sample.get("split") == name for sample in entries)
            for name in ("train", "validation", "test")
        }
        self.split = split
        self.image_scale = image_scale
        self.augment = augment and split == "train"
        self.samples = [
            self._resolve_sample(entry)
            for entry in entries
            if entry.get("split") == split
        ]
        if not self.samples:
            raise ValueError(f"Snapshot has no samples in the {split!r} split")
        self.resolution: tuple[int, int] | None = None
        for sample in self.samples:
            with (
                rasterio.open(sample.image_path) as image,
                rasterio.open(sample.mask_path) as mask,
            ):
                if image.count != 3:
                    raise ValueError(
                        f"{sample.image_path} must have exactly three bands"
                    )
                if (
                    image.shape != mask.shape
                    or image.transform != mask.transform
                    or image.crs != mask.crs
                ):
                    raise ValueError(
                        f"Image/mask grids are not aligned for {sample.tile_id}"
                    )
                if self.resolution is None:
                    self.resolution = image.shape
                elif image.shape != self.resolution:
                    raise ValueError(
                        "All samples in a split must share one image resolution"
                    )

    def _resolve_sample(self, entry: dict[str, object]) -> _Sample:
        """Resolve manifest-relative image and mask paths safely.

        Args:
            entry: Manifest record containing tile ID and relative file paths.

        Returns:
            Paths to the sample's image and rasterized mask.

        Raises:
            ValueError: If required paths are missing or resolve outside the snapshot.
        """
        try:
            tile_id = str(entry["tile_id"])
            image = entry["image"]
            mask = entry["mask"]
            if not isinstance(image, str) or not isinstance(mask, str):
                raise TypeError("Image and mask paths must be strings")
            image_path = (self.root / image).resolve(strict=True)
            mask_path = (self.root / mask).resolve(strict=True)
        except (KeyError, OSError, TypeError) as error:
            raise ValueError(
                f"Invalid sample entry in {self.root / 'manifest.json'}"
            ) from error
        if not image_path.is_relative_to(self.root) or not mask_path.is_relative_to(
            self.root
        ):
            raise ValueError(f"Sample paths must stay inside snapshot: {tile_id}")
        return _Sample(tile_id, image_path, mask_path)

    def __len__(self) -> int:
        """Return the number of paired samples in the selected split.

        Returns:
            Number of image/mask pairs indexed by this dataset.
        """
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, Tensor, str]:
        """Load an image, target mask, valid-pixel mask, and tile ID.

        Args:
            index: Position of the sample in this split.

        Returns:
            Image tensor, binary target tensor, validity tensor, and stable tile ID.
        """
        sample = self.samples[index]
        with rasterio.open(sample.image_path) as image_source:
            image_array = image_source.read([1, 2, 3]).astype(np.float32)
            observed = image_source.dataset_mask() > 0
        with rasterio.open(sample.mask_path) as mask_source:
            mask_array = mask_source.read(1)
        image = torch.from_numpy(image_array / self.image_scale)
        target = torch.from_numpy((mask_array == 1).astype(np.float32))[None, ...]
        valid = torch.from_numpy(((mask_array != 255) & observed).astype(np.float32))[
            None, ...
        ]
        if self.augment:
            if torch.rand(()) < 0.5:
                image, target, valid = (
                    torch.flip(value, (-1,)) for value in (image, target, valid)
                )
            if torch.rand(()) < 0.5:
                image, target, valid = (
                    torch.flip(value, (-2,)) for value in (image, target, valid)
                )
            turns = (
                int(torch.randint(0, 4, ()).item())
                if image.shape[-2] == image.shape[-1]
                else 0
            )
            if turns:
                image, target, valid = (
                    torch.rot90(value, turns, (-2, -1))
                    for value in (image, target, valid)
                )
        return image, target, valid, sample.tile_id


def build_data_loader(
    dataset: SpaceNetDataset,
    *,
    batch_size: int,
    num_workers: int,
    shuffle: bool,
    generator: torch.Generator | None = None,
    pin_memory: bool = False,
) -> torch.utils.data.DataLoader[tuple[Tensor, Tensor, Tensor, list[str]]]:
    """Create a loader with seeded worker initialization and optional shuffling.

    Args:
        dataset: Manifest-backed split to iterate over.
        batch_size: Number of complete images in each batch.
        num_workers: Number of worker processes used to load samples.
        shuffle: Whether to reshuffle sample order each epoch.
        generator: Generator controlling shuffle order and worker seeds.
        pin_memory: Whether to pin host tensors for accelerator transfers.

    Returns:
        A PyTorch data loader that collates image, target, validity, and tile IDs.
    """
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        worker_init_fn=seed_data_worker if num_workers else None,
        generator=generator,
        pin_memory=pin_memory,
    )


def seed_data_worker(worker_id: int) -> None:
    """Seed Python and NumPy random generators inside a data-loader worker.

    Args:
        worker_id: Worker index assigned by the data loader.
    """
    del worker_id
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)
