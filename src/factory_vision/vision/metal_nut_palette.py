"""Export Metal Nut color variants from a frozen MVTec dataset."""

from functools import partial

import numpy as np
from PIL import Image, ImageFilter

from .camera_scene import border_background
from .metal_nut import bore_interior
from .palette_export import export_cli, export_variants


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
    variants = {key: partial(recolor_metal, palette=key) for key in CAMERA_PALETTES}
    return export_variants(dataset, manifest, output, "metal_nut", variants, {
        "palette_version": PALETTE_VERSION,
        "reference_rgb": REFERENCE_RGB,
        "reference_partition": "validation",
        "camera_palettes": CAMERA_PALETTES,
        "development_captures": DEVELOPMENT_CAPTURES,
    }, "images_per_palette")


def main():
    export_cli(__doc__, export_palette, "Exported {images_per_palette} Metal Nut images per palette: {output}")


if __name__ == "__main__":
    main()
