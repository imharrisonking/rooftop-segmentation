"""Saved QA figures for prepared geospatial datasets."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import rasterio


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def render_split_map(
    manifest: dict[str, Any], snapshot_dir: Path, output_path: Path
) -> None:
    """Save a map of image tile bounds colored by their assigned split."""
    plt = _pyplot()
    colors = {"train": "#2d8a57", "validation": "#e2a72e", "test": "#bb4b4b"}
    fig, axis = plt.subplots(figsize=(10, 8))
    block_size = manifest["preparation"]["spatial_split"]["block_size_m"]
    guard_band = manifest["preparation"]["spatial_split"]["guard_band_m"]
    cells = {
        sample["spatial_group"]: (sample["cell_bounds_m"], sample["split"])
        for sample in manifest["samples"]
    }
    for tile in manifest["excluded_tiles"]:
        cells.setdefault(tile["spatial_group"], (tile["cell_bounds_m"], None))
    for cell_bounds, split in cells.values():
        left, bottom, right, top = cell_bounds
        cell_color = colors[split] if split is not None else "#888888"
        axis.add_patch(
            plt.Rectangle(
                (left, bottom),
                right - left,
                top - bottom,
                facecolor=cell_color,
                edgecolor=cell_color,
                alpha=0.12,
                linestyle="--",
                linewidth=0.8,
            )
        )
        axis.add_patch(
            plt.Rectangle(
                (left + guard_band, bottom + guard_band),
                block_size - 2 * guard_band,
                block_size - 2 * guard_band,
                fill=False,
                edgecolor="#777777",
                linestyle=":",
                linewidth=0.6,
            )
        )
    for sample in manifest["samples"]:
        left, bottom, right, top = _tile_bounds(snapshot_dir / sample["image"])
        axis.add_patch(
            plt.Rectangle(
                (left, bottom),
                right - left,
                top - bottom,
                facecolor=colors[sample["split"]],
                edgecolor="white",
                linewidth=0.5,
                alpha=0.8,
            )
        )
    for tile in manifest["excluded_tiles"]:
        left, bottom, right, top = tile["bounds_m"]
        axis.add_patch(
            plt.Rectangle(
                (left, bottom),
                right - left,
                top - bottom,
                facecolor="none",
                edgecolor="#555555",
                hatch="///",
                linewidth=0.8,
            )
        )
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=colors[split], label=split)
        for split in ("train", "validation", "test")
    ]
    handles.append(
        plt.Rectangle(
            (0, 0),
            1,
            1,
            facecolor="white",
            edgecolor="#555555",
            hatch="///",
            label="excluded · guard band",
        )
    )
    axis.legend(handles=handles)
    axis.set_aspect("equal", adjustable="datalim")
    axis.set_xlabel(f"Easting ({manifest['crs']})")
    axis.set_ylabel("Northing (m)")
    axis.set_title(
        f"{manifest['aoi']} spatial split · "
        f"{len(manifest['samples'])} RGB tiles · {manifest['snapshot_id'][:12]}"
    )
    cell_bounds = [bounds for bounds, _ in cells.values()]
    margin = block_size * 0.04
    axis.set_xlim(
        min(bounds[0] for bounds in cell_bounds) - margin,
        max(bounds[2] for bounds in cell_bounds) + margin,
    )
    axis.set_ylim(
        min(bounds[1] for bounds in cell_bounds) - margin,
        max(bounds[3] for bounds in cell_bounds) + margin,
    )
    axis.grid(alpha=0.2)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _tile_bounds(image_path: Path) -> tuple[float, float, float, float]:
    with rasterio.open(image_path) as image:
        return (
            image.bounds.left,
            image.bounds.bottom,
            image.bounds.right,
            image.bounds.top,
        )


def _display_rgb(image: np.ndarray, valid: np.ndarray) -> np.ndarray:
    rgb = np.moveaxis(image.astype(np.float32), 0, -1)
    selected = rgb[valid]
    if selected.size == 0:
        return np.zeros_like(rgb)
    low, high = np.percentile(selected, [2, 98], axis=0)
    high = np.where(high <= low, low + 1, high)
    display = np.clip((rgb - low) / (high - low), 0, 1)
    display[..., high <= low + 1] = 0.5
    display[~valid] = 0
    return display


def render_label_gallery(
    manifest: dict[str, Any],
    snapshot_dir: Path,
    output_path: Path,
    *,
    max_samples: int = 9,
    seed: int = 42,
) -> None:
    """Save image, footprint-mask and overlay examples from every split."""
    plt = _pyplot()
    samples = manifest["samples"]
    by_split = {
        split: sorted(
            (sample for sample in samples if sample["split"] == split),
            key=lambda sample: sample["tile_id"],
        )
        for split in ("train", "validation", "test")
    }
    selected: list[dict[str, Any]] = []
    for split in ("train", "validation", "test"):
        group = by_split[split]
        if group:
            index = seed % len(group)
            selected.append(group[index])
    remaining = [
        sample
        for split in ("train", "validation", "test")
        for sample in by_split[split]
        if sample not in selected
    ]
    selected.extend(remaining[: max(0, max_samples - len(selected))])
    selected = selected[:max_samples]

    columns = 3
    rows = len(selected)
    fig, axes = plt.subplots(
        rows, columns, figsize=(columns * 4.5, rows * 4.5), squeeze=False
    )
    for index, sample in enumerate(selected):
        image_axis, mask_axis, overlay_axis = axes[index]
        with rasterio.open(snapshot_dir / sample["image"]) as image_source:
            image = image_source.read([1, 2, 3])
            valid = image_source.dataset_mask() > 0
        with rasterio.open(snapshot_dir / sample["mask"]) as mask_source:
            mask = mask_source.read(1)
        rgb = _display_rgb(image, valid)
        foreground = mask == 1
        image_axis.imshow(rgb)
        image_axis.set_title(f"{sample['tile_id']} · {sample['split']} · image")
        mask_rgb = np.full((*foreground.shape, 3), 0.94, dtype=np.float32)
        mask_rgb[foreground] = (0.08, 0.55, 0.27)
        mask_rgb[mask == 255] = (0.55, 0.55, 0.55)
        mask_axis.imshow(mask_rgb)
        mask_axis.set_title(
            f"reference mask · gray=nodata · {sample['annotation_count']} polygons · "
            f"{sample['building_pixels']} foreground pixels"
        )
        overlay_axis.imshow(rgb)
        overlay_axis.imshow(
            np.ma.masked_where(~foreground, foreground), cmap="autumn", alpha=0.55
        )
        overlay_axis.set_title("image + reference footprints")
        for axis in (image_axis, mask_axis, overlay_axis):
            axis.set_axis_off()

    fig.suptitle(
        f"{manifest['aoi']} SpaceNet 2 label QA · {manifest['snapshot_id'][:12]}"
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
