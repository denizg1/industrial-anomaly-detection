"""Center bottle mouths and suppress distant background for hybrid inspection."""

from functools import lru_cache

import numpy as np
from PIL import Image

from ..domain import UnscorableImage


SIZE = 224
RIM_RADIUS = 86


@lru_cache(maxsize=4)
def _ring_sampling_grid(width, height):
    """Precompute pixel coordinates shared by frames with the same resized dimensions."""
    offsets = np.arange(-16, 17, 4)
    cx, cy = np.meshgrid(width / 2 + offsets, height / 2 + offsets)
    theta = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    radii = np.arange(25, 64)
    xs, ys = np.cos(theta), np.sin(theta)

    def indices(radius):
        x = np.rint(cx[..., None, None] + radius[:, None] * xs).astype(int)
        y = np.rint(cy[..., None, None] + radius[:, None] * ys).astype(int)
        valid = (x >= 0) & (y >= 0) & (x < width) & (y < height)
        return np.where(valid, y * width + x, width * height)

    return cx, cy, radii, indices(radii + 2), indices(radii - 2)


def align_bottle(image):
    """Fit a circle from coherent outward edges, then translate and scale uniformly."""
    width, height = image.size
    scale = min(width, height) / 128
    sample = image.convert("L").resize((round(width / scale), round(height / scale)), Image.Resampling.BILINEAR)
    cx, cy, radii, outer, inner = _ring_sampling_grid(*sample.size)
    # Outside-image samples share the final slot and invalidate that circle candidate.
    gray = np.empty(sample.width * sample.height + 1, dtype=np.float32)
    gray[:-1] = np.asarray(sample).ravel()
    gray[-1] = np.nan

    # A local chip or fracture can weaken a subset of rays without setting the fitted radius.
    contrast = gray[outer] - gray[inner]
    # Dark glass on light material and specular glass on dark material can have opposite edge polarities.
    signed = np.stack((contrast, -contrast))
    support = (signed >= 7).mean(axis=-1)
    strength = np.clip(np.nan_to_num(signed), 0, 48).mean(axis=-1)
    score = np.where((support >= .66) & np.isfinite(signed).all(axis=-1), strength, -1)
    score = np.maximum(score[0], .82 * score[1])
    row, column, index = np.unravel_index(score.argmax(), score.shape)
    if score[row, column, index] < 9:
        raise UnscorableImage("bottle_rim_not_visible")
    x, y, radius = cx[row, column] * scale, cy[row, column] * scale, radii[index] * scale
    if radius < 24:
        raise UnscorableImage("bottle_rim_not_visible")

    step = radius / RIM_RADIUS
    left, top = x - SIZE / 2 * step, y - SIZE / 2 * step
    aligned = image.transform((SIZE, SIZE), Image.Transform.AFFINE, (step, 0, left, 0, step, top),
                              Image.Resampling.BICUBIC, fillcolor=image.getpixel((0, 0)))
    return aligned, (left, top, step)


def relative_radius():
    axis = (np.arange(SIZE) - (SIZE - 1) / 2) / RIM_RADIUS
    return np.hypot(axis[:, None], axis)


def prepare_bottle_view(aligned):
    """Suppress the distant background without flattening or filling any rim or interior pixels."""
    alpha = np.clip((relative_radius() - 1.10) / .15, 0, 1)[..., None]
    pixels = np.asarray(aligned, dtype=np.float32)
    return Image.fromarray(np.rint(pixels + alpha * (218 - pixels)).astype(np.uint8))
