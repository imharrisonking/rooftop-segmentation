"""Export binary rooftop masks from LabelMe polygons in image coordinates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path, PureWindowsPath
from typing import TypedDict, cast

from PIL import Image, ImageDraw


class LabelMeShape(TypedDict):
    """An annotated shape and its image coordinates."""

    label: str
    shape_type: str
    points: list[list[float]]


class LabelMeAnnotation(TypedDict):
    """The image metadata and shapes used by the mask exporter."""

    imagePath: str
    imageWidth: int
    imageHeight: int
    shapes: list[LabelMeShape]


def rasterize_roofs(
    annotation: LabelMeAnnotation, size: tuple[int, int]
) -> Image.Image:
    """Rasterize roof polygons from one LabelMe annotation.

    Only shapes labelled ``roof`` are included. Their points are interpreted
    in source-image pixel coordinates.

    Args:
        annotation: Parsed LabelMe object containing image shapes.
        size: Output mask dimensions in width, height order.

    Returns:
        A single-channel mask with roof pixels set to 255 and other pixels zero.

    Raises:
        ValueError: If a roof shape is not a polygon with at least three points.
        KeyError: If required LabelMe shape fields are missing.
    """
    mask = Image.new("L", size, 0)
    draw = ImageDraw.Draw(mask)
    for shape in annotation["shapes"]:
        if shape["label"] != "roof":
            continue
        points = shape["points"]
        if shape["shape_type"] != "polygon" or len(points) < 3:
            raise ValueError(
                "Each roof annotation must be a polygon with at least three points"
            )
        draw.polygon([tuple(point) for point in points], fill=255)
    return mask


def main() -> None:
    """Export masks for matching LabelMe annotations and source images.

    Read annotation files from the command-line directory, validate their
    corresponding image names and dimensions, and save one PNG mask per file.

    Raises:
        SystemExit: If arguments are invalid or an input cannot be processed.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "annotations", type=Path, help="Directory of LabelMe *_mask.json files"
    )
    parser.add_argument("images", type=Path, help="Directory of matching source images")
    parser.add_argument(
        "output", type=Path, help="Separate directory for the generated PNGs"
    )
    args = parser.parse_args()

    if args.output.resolve() in (args.images.resolve(), args.annotations.resolve()):
        parser.error("Use a separate output directory for binary masks")
    annotations = sorted(args.annotations.glob("*_mask.json"))
    if not annotations:
        parser.error(f"No *_mask.json files found in {args.annotations}")
    args.output.mkdir(parents=True, exist_ok=True)

    empty_masks = 0
    for path in annotations:
        try:
            annotation = cast(
                LabelMeAnnotation, json.loads(path.read_text(encoding="utf-8"))
            )
            image_name = PureWindowsPath(annotation["imagePath"]).name
            if Path(image_name).stem != path.stem.removesuffix("_mask"):
                raise ValueError(
                    f"Annotation filename does not match image {image_name}"
                )
            with Image.open(args.images / image_name) as image:
                annotated_size = (annotation["imageWidth"], annotation["imageHeight"])
                if image.size != annotated_size:
                    raise ValueError(
                        f"Annotation size {annotated_size} does not match image size {image.size}"
                    )
                mask = rasterize_roofs(annotation, image.size)
            empty_masks += mask.getbbox() is None
            mask.save(args.output / f"{path.stem}.png")
        except (OSError, ValueError, KeyError, TypeError) as error:
            parser.exit(1, f"{path}: {error}\n")

    print(
        f"Exported {len(annotations)} masks to {args.output} ({empty_masks} without roof foreground)"
    )


if __name__ == "__main__":
    main()
