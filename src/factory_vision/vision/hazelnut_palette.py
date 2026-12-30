"""Recolor local MVTec hazelnuts using the measured camera palette."""

import numpy as np
from PIL import Image

from .palette_export import export_cli, export_variants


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
    return export_variants(dataset, manifest, output, "hazelnut", {"": recolor_shell}, {
        "palette_version": PALETTE_VERSION, "reference_shell_rgb": REFERENCE_RGB,
        "camera_shell_rgb": CAMERA_RGB, "palette_rgb": PALETTE_RGB, "camera_capture_prefixes": CAMERA_CAPTURES,
    }, "images")


def main():
    export_cli(__doc__, export_palette, "Exported {images} recolored Hazelnut images: {output}")


if __name__ == "__main__":
    main()
