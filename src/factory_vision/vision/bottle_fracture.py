"""Local fracture evidence on a diameter-normalized bottle mouth."""

from decimal import Decimal
from functools import lru_cache

import numpy as np

from ..domain import CategoryThreshold, UnscorableImage

from .bottle_view import RIM_RADIUS, SIZE

# About one angular sample per pixel at the lip. Exclude the center and
# the outer silhouette, whose contrast depends on the background.
ANGLES = 480
RADII = np.arange(41, RIM_RADIUS - 4)
# Empirical operating band for this sampling resolution, not a probability.
THRESHOLD = CategoryThreshold(Decimal("0.95"), Decimal("0.15"))
MIN_RIM_CONTRAST = 40


@lru_cache(maxsize=1)
def _grid():
    theta = np.arange(ANGLES) * (2 * np.pi / ANGLES)
    radii = np.arange(RADII[0], RIM_RADIUS + 18)[:, None]
    x, y = (SIZE / 2 + radii * f(theta) for f in (np.cos, np.sin))
    i, j = x.astype(int), y.astype(int)
    return i, j, x - i, y - j


def _unwrap(aligned):
    gray = np.asarray(aligned.convert("L"), dtype=float)
    i, j, u, v = _grid()
    return ((1 - v) * ((1 - u) * gray[j, i] + u * gray[j, i + 1])
            + v * ((1 - u) * gray[j + 1, i] + u * gray[j + 1, i + 1]))


def _continuity(rim):
    # Compare neighboring rays from this bottle, allowing small shifts in
    # ring position. Centering and normalization remove gain and offset.
    rays = rim - rim.mean(axis=0)
    neighbor = np.roll(rays, 12, axis=1)
    # Compare only overlapping radii, never wrap the inner edge to the outer.
    pairs = []
    a = rays[3:-3]
    length = np.linalg.norm(a, axis=0)
    for shift in range(-3, 4):
        b = neighbor[3 + shift:len(rays) - 3 + shift]
        norm = length * np.linalg.norm(b, axis=0)
        pairs.append((a * b).sum(axis=0) / np.maximum(norm, 1e-6))
    similarity = np.maximum.reduce(pairs)
    return sum(np.roll(similarity, i) for i in range(-16, 5)) / 21


def _sector(edges, support, half_width, cap, scale):
    # Wrap across zero degrees. Saturating each radius limits the effect
    # of a bright glint confined to a thin circular track.
    mean = sum(np.roll(edges, offset, axis=1) for offset in range(-half_width, half_width + 1))
    weights = np.minimum(mean / (2 * half_width + 1), cap)
    scores = weights.sum(axis=0) * support / scale
    angle = int(scores.argmax())
    return scores[angle], angle, weights[:, angle]


def rim_contrast(rim):
    return float(np.median(np.ptp(rim, axis=0)))


def _short_break(rim):
    """A short radial gap must stay darker than both flanks across six radii."""
    flank = np.minimum(np.roll(rim, 4, axis=1), np.roll(rim, -4, axis=1))
    depth = np.clip(flank - rim, 0, 100)
    runs = np.lib.stride_tricks.sliding_window_view(depth, 6, axis=0)
    # Use the weakest point so a single bright ring cannot dominate.
    strength = runs.min(axis=-1)
    start, angle = np.unravel_index(strength.argmax(), strength.shape)
    weights = np.zeros(len(rim))
    weights[start:start+6] = depth[start:start+6, angle]
    depth_floor = strength[start, angle]
    return (depth_floor / 70 if depth_floor >= 60 else 0), angle, weights


def aligned_fracture_score(aligned):
    """Return the rim score and peak in aligned image coordinates.

    The hybrid scorer samples PatchCore support at that peak before
    converting it to the original camera coordinates. A zero score
    has no peak. An obscured rim raises UnscorableImage.
    """
    polar = _unwrap(aligned)
    rim = polar[:len(RADII)]
    if rim_contrast(rim) < MIN_RIM_CONTRAST:
        raise UnscorableImage("bottle_rim_low_contrast")
    # Tangential changes cut across concentric rings. Discount radial
    # gradients from the rings themselves, along with weak sensor noise.
    across = abs(np.roll(rim, -2, axis=1) - np.roll(rim, 2, axis=1))
    radial = 2 * abs(np.gradient(rim, axis=0))
    edges = np.clip(across - .65 * radial - 5, 0, 40)
    # Wider support for chips, narrower support for thin radial cracks.
    support = np.clip(.8 + 1.5 * (.85 - _continuity(rim)), .8, 1.5)
    score, angle, weights = max(_sector(edges, support, 8, 12, 120), _sector(edges, support, 2, 14, 180),
                                 _short_break(rim),
                                 key=lambda result: result[0])
    if not score:
        return Decimal(0), []
    # A feature continuing onto an otherwise uniform background, or a
    # saturated streak across almost the entire rim, can hide the glass.
    sector = (angle + np.arange(-22, 23)) % ANGLES
    outside = polar[-12:-6].mean(axis=0)
    deviation = abs(outside - np.median(outside))
    saturated = (rim[:, sector].max(axis=1) > 240) & (np.median(rim, axis=1) < 180)
    if ((np.median(deviation) < 8 and deviation[sector].max() > 90)
            or saturated.mean() > .75):
        raise UnscorableImage("bottle_rim_obscured")
    radius = np.average(RADII, weights=weights)
    theta = angle * (2 * np.pi / ANGLES)
    x, y = (SIZE / 2 + radius * f(theta) for f in (np.cos, np.sin))
    return Decimal(str(float(score))), [[float(x), float(y)]]
