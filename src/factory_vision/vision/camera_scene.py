"""Deterministic background and soft shadow augmentation for camera references."""

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps


def border_background(image):
    """Estimate replaceable background connected to the frame border."""
    pixels = np.asarray(image, dtype=np.int16)
    edges = np.concatenate((pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]))
    reference = np.median(edges, axis=0)
    noise = np.max(np.abs(edges - reference), axis=1)
    cutoff = np.clip(np.percentile(noise, 75) + 14, 18, 34)
    eligible = np.max(np.abs(pixels - reference), axis=2) <= cutoff

    # A padded exterior connects all sides. Matching enclosed detail stays intact.
    mask = ImageOps.expand(Image.fromarray(eligible.astype(np.uint8)), 1, fill=1)
    ImageDraw.floodfill(mask, (0, 0), 255)
    mask = np.asarray(mask)[1:-1, 1:-1] == 255
    feather = Image.fromarray(mask.astype(np.uint8) * 255).filter(ImageFilter.GaussianBlur(1.1))
    return np.asarray(feather, dtype=np.float32) / 255 * mask


def scene_variant(image, variant):
    """Apply one synthetic lighting and background condition without moving any pixels."""
    sample = image.copy()
    sample.thumbnail((256, 256), Image.Resampling.LANCZOS)
    pixels = np.asarray(sample, dtype=np.float32)
    h, w = pixels.shape[:2]
    y, x = np.ogrid[-1:1:complex(0, h), -1:1:complex(0, w)]
    if variant == "warm":
        color, strength, axis = (45, 38, 27), .30, x + .40 * y + .24
    elif variant == "cool":
        color, strength, axis = (129, 137, 148), .34, -x + .55 * y - .12
    elif variant == "held_out":
        color, strength, axis = (65, 59, 48), .32, .45 * x - y + .18
    else:
        raise ValueError(f"Unknown camera scene: {variant}")

    grain = np.random.default_rng(271).normal(0, 4, (h, w))
    texture = (3 * np.sin(51 * x + 27 * y) + 2 * np.cos(32 * x - 72 * y) + grain).astype(np.float32)
    replacement = np.array(color, dtype=np.float32) + texture[:, :, None]
    background = border_background(sample)[:, :, None]
    mixed = pixels + background * (replacement - pixels)
    illumination = 1 - strength * (.5 + .5 * np.tanh(axis / .34))
    return Image.fromarray(np.rint(np.clip(mixed * illumination[:, :, None], 0, 255)).astype(np.uint8))
