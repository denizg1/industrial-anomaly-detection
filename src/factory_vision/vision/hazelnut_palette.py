"""Recolor local MVTec hazelnuts using the measured camera palette."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from .train import read_training_image


# Shell RGB medians from 79 archive validation images and four camera crops.
REFERENCE_RGB = (134, 74, 58)
CAMERA_RGB = (192.5, 115.5, 23)
PALETTE_RGB = (182, 101, 27)
CAMERA_CAPTURES = ("050331fdc1", "d9ac08593a", "525d821264", "d09776f7ce")
PALETTE_VERSION = "camera-shell-palette-v2"


def recolor_shell(image, strength=1.0):
    """Shift warm shell pixels toward the camera palette, keeping local pixel differences."""
    pixels = np.asarray(image, dtype=np.float32)
    red, green, blue = np.moveaxis(pixels, -1, 0)
    # Fade the transform into the neutral/dark background without an object mask.
    warmth = np.clip((red - blue - 8) / 36, 0, 1)
    warmth *= np.clip((red - green - 4) / 28, 0, 1)
    shadow_weight = np.clip((red - 32) / 72, 0, 1)
    weight = strength * warmth * shadow_weight
    ref = np.array(REFERENCE_RGB, dtype=np.float32)
    target = np.array(PALETTE_RGB, dtype=np.float32)
    # Map each channel through the measured middle tone while retaining endpoints.
    lower = pixels * (target / ref)
    upper = target + (pixels - ref) * ((255 - target) / (255 - ref))
    shifted = np.where(pixels <= ref, lower, upper)
    result = pixels + weight[:, :, None] * (shifted - pixels)
    return Image.fromarray(np.rint(np.clip(result, 0, 255)).astype(np.uint8))


def export_palette(dataset, manifest, output):
    if output.exists():
        raise ValueError(f"Palette export already exists: {output}")
    dataset = dataset.resolve()
    records = [row for row in json.loads(manifest.read_text())["records"] if row["category"] == "hazelnut"]
    if not records:
        raise ValueError("The manifest has no Hazelnut images.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / "palette"
        staged.mkdir()
        for row in records:
            path = staged / row["image_path"]
            path.parent.mkdir(parents=True, exist_ok=True)
            recolor_shell(read_training_image(dataset, row)).save(path)
        for name in ("ground_truth", "license.txt", "readme.txt"):
            source = dataset / "hazelnut" / name
            target = staged / "hazelnut" / name
            if source.is_dir():
                shutil.copytree(source, target)
            else:
                shutil.copy2(source, target)
        metadata = {
            "palette_version": PALETTE_VERSION, "reference_shell_rgb": REFERENCE_RGB,
            "camera_shell_rgb": CAMERA_RGB, "palette_rgb": PALETTE_RGB, "camera_capture_prefixes": CAMERA_CAPTURES,
            "images": len(records),
        }
        (staged / "palette.json").write_text(json.dumps(metadata, indent=2) + "\n")
        staged.rename(output)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        metadata = export_palette(args.dataset, args.manifest, args.output)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(f"Exported {metadata['images']} recolored Hazelnut images: {args.output}")


if __name__ == "__main__":
    main()
