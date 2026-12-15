"""Export Metal Nut color variants from a frozen MVTec dataset."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageFilter

from .camera_scene import border_background
from .metal_nut import bore_interior
from .train import read_training_image


# Median RGB of the metal surface outside the bore, excluding the lightest
# reflections and darkest shadows. The last two camera checks are held out.
REFERENCE_RGB = (64, 71.5, 69.5)
CAMERA_PALETTES = {
    "mousepad": (207, 209, 184.5),
    "wood": (86, 98.5, 107.5),
}
DEVELOPMENT_CAPTURES = {
    "mousepad": ("5402cea0a3", "a696801ee0", "50c22dd292", "84f7a2ae43"),
    "wood": ("f6262dd080", "e8f8f0ed1e"),
}
PALETTE_VERSION = "metal-detail-v2"


def recolor_metal(image, palette):
    """Map the metal midtones to a measured palette without replacing background or bore pixels."""
    sample = image.copy()
    sample.thumbnail((256, 256), Image.Resampling.BOX)
    foreground = Image.fromarray(np.where(border_background(sample) < .5, 255, 0).astype(np.uint8))
    bore = bore_interior(sample, foreground)
    foreground.paste(0, mask=bore)
    metal = np.asarray(foreground.resize(image.size, Image.Resampling.NEAREST), dtype=np.float32) / 255
    pixels = np.asarray(image, dtype=np.float32)
    ref = np.asarray(REFERENCE_RGB, dtype=np.float32)
    target = np.asarray(CAMERA_PALETTES[palette], dtype=np.float32)
    # Estimate the broad metal tone separately so fine scratches keep their local contrast.
    tone = np.asarray(image.filter(ImageFilter.GaussianBlur(max(1, min(image.size) / 120))), dtype=np.float32)
    mapped_tone = np.where(
        tone <= ref, tone * (target / ref), target + (tone - ref) * ((255 - target) / (255 - ref)),
    )
    # Apply a bounded tone shift to the original pixels, leaving room for bright detail.
    weight = metal * np.clip((pixels.max(axis=2) - 16) / 40, 0, 1)
    shift = .70 * weight[:, :, None] * (mapped_tone - tone)
    recolored = pixels + np.minimum(shift, np.maximum(0, 245 - pixels))
    return Image.fromarray(np.rint(np.clip(recolored, 0, 255)).astype(np.uint8))


def export_palette(dataset, manifest, output):
    if output.exists():
        raise ValueError(f"Palette export already exists: {output}")
    dataset = dataset.resolve()
    records = [row for row in json.loads(manifest.read_text())["records"] if row["category"] == "metal_nut"]
    if not records:
        raise ValueError("The manifest has no Metal Nut images.")
    output.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "palette_version": PALETTE_VERSION,
        "reference_rgb": REFERENCE_RGB,
        "reference_partition": "validation",
        "camera_palettes": CAMERA_PALETTES,
        "development_captures": DEVELOPMENT_CAPTURES,
        "images_per_palette": len(records),
    }
    with TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / "palette"
        staged.mkdir()
        for row in records:
            source = read_training_image(dataset, row)
            for palette in CAMERA_PALETTES:
                path = staged / palette / row["image_path"]
                path.parent.mkdir(parents=True, exist_ok=True)
                recolor_metal(source, palette).save(path)
        for palette in CAMERA_PALETTES:
            category = staged / palette / "metal_nut"
            shutil.copytree(dataset / "metal_nut" / "ground_truth", category / "ground_truth")
            for name in ("license.txt", "readme.txt"):
                shutil.copy2(dataset / "metal_nut" / name, category / name)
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
    print(f"Exported {metadata['images_per_palette']} Metal Nut images per palette: {args.output}")


if __name__ == "__main__":
    main()
