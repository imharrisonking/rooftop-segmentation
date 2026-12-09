"""Command-line entry point for Canopy workflows."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from canopy.data.spacenet2 import SpaceNetPreparationError, prepare_spacenet2


def _prepare_spacenet2(args: argparse.Namespace) -> int:
    """Run SpaceNet preparation and report the resulting snapshot.

    Convert expected preparation and filesystem errors into a concise CLI
    message. On success, print the snapshot ID, split counts, and preview paths.

    Args:
        args: Parsed command-line options for the preparation subcommand.

    Returns:
        The process status code: zero on success and two on preparation failure.
    """
    try:
        manifest = prepare_spacenet2(
            images_dir=args.images_dir,
            labels_dir=args.labels_dir,
            output_dir=args.output_dir,
            aoi=args.aoi,
            image_product=args.image_product,
            source_split=args.source_split,
            block_size_m=args.block_size_m,
            guard_band_m=args.guard_band_m,
            validation_fraction=args.validation_fraction,
            test_fraction=args.test_fraction,
            seed=args.seed,
            gallery_count=args.gallery_count,
            max_tiles=args.max_tiles,
        )
    except (OSError, SpaceNetPreparationError) as error:
        print(f"canopy: {error}", file=sys.stderr)
        return 2

    counts = {
        split: sum(sample["split"] == split for sample in manifest["samples"])
        for split in ("train", "validation", "test")
    }
    print(f"Prepared {len(manifest['samples'])} tiles for {manifest['aoi']}")
    print(f"Snapshot: {manifest['snapshot_id']}")
    print(f"Output: {args.output_dir}")
    print("Splits: " + ", ".join(f"{key}={value}" for key, value in counts.items()))
    print(f"Split map: {args.output_dir / manifest['visualisations']['split_map']}")
    print(
        f"Label gallery: {args.output_dir / manifest['visualisations']['label_gallery']}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for Canopy's command-line interface.

    Returns:
        A parser with the available subcommands and their options.
    """
    parser = argparse.ArgumentParser(prog="canopy")
    subcommands = parser.add_subparsers(dest="command", required=True)
    prepare = subcommands.add_parser(
        "prepare-spacenet2",
        help="build a versioned RGB imagery and footprint-mask snapshot",
    )
    prepare.add_argument("--images-dir", type=Path, required=True)
    prepare.add_argument("--labels-dir", type=Path, required=True)
    prepare.add_argument("--output-dir", type=Path, required=True)
    prepare.add_argument("--aoi", required=True, help="e.g. AOI_3_Paris")
    prepare.add_argument("--image-product", default="PS-RGB")
    prepare.add_argument("--source-split", default="train", choices=("train", "test"))
    prepare.add_argument("--block-size-m", type=float, default=5000)
    prepare.add_argument("--guard-band-m", type=float, default=200)
    prepare.add_argument("--validation-fraction", type=float, default=0.15)
    prepare.add_argument("--test-fraction", type=float, default=0.15)
    prepare.add_argument("--seed", type=int, default=42)
    prepare.add_argument("--gallery-count", type=int, default=9)
    prepare.add_argument(
        "--max-tiles",
        type=int,
        help="deterministically sample across splits for a quick local preparation run",
    )
    prepare.set_defaults(handler=_prepare_spacenet2)
    return parser


def main() -> int:
    """Parse command-line arguments and dispatch to the selected command.

    Returns:
        The selected command's process status code.
    """
    args = build_parser().parse_args()
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
