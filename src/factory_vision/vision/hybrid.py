"""Fuse local fracture geometry with spatially matched PatchCore evidence."""

from decimal import Decimal
from math import isqrt

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from ..domain import Category, CategoryThreshold, UnscorableImage
from .models import RegionScorer
from .bore import bore_interior
from .bottle_fracture import THRESHOLD, aligned_fracture_score, RADII
from .bottle_view import align_bottle, prepare_bottle_view, SIZE


# All three analyses use the same normalized image size.
_Y, _X = np.ogrid[:SIZE, :SIZE]
_INTERIOR = (_X >= 10) & (_Y >= 10) & (_X < SIZE - 10) & (_Y < SIZE - 10)
_RADIUS = np.hypot(_X - SIZE / 2, _Y - SIZE / 2)
_BOTTLE_RING = (_RADIUS >= RADII[0]) & (_RADIUS <= RADII[-1])
_DIRECTIONS = tuple((np.cos(a), np.sin(a)) for a in np.arange(8) * np.pi / 8)


def _background_distance(pixels):
    border = np.concatenate((pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]))
    return np.abs(pixels - np.median(border, axis=0)).max(axis=2)


def _open_to_background(sample, x, y):
    # A bent tab can expose a wedge of background resembling a fissure.
    # Only count pixels connected to the outside, never an enclosed groove.
    distance = _background_distance(np.asarray(sample, dtype=np.float32))
    background = Image.fromarray((distance <= 24).astype(np.uint8) * 255)
    padded = ImageOps.expand(background, 1, fill=255)
    ImageDraw.floodfill(padded, (0, 0), 128)
    window = np.asarray(padded)[y-5:y+8, x-5:x+8]
    return (window == 128).mean() > .15


def _surface(category, sample, mask):
    """Keep narrow dark gaps inside the material, excluding silhouette and bore."""
    if mask is None:
        pixels = np.asarray(sample, dtype=np.float32)
        if category == Category.HAZELNUT:
            r, g, b = pixels.transpose(2, 0, 1)
            inside = (r - g >= 10) & (r - b >= 28)
        else:
            inside = _background_distance(pixels) > 24
    else:
        inside = np.asarray(mask) > 127
    # Closing followed by erosion, using separable square windows.
    for radius, reduce in ((4, np.any), (9, np.all)):
        for axis in (0, 1):
            padding = [(0, 0), (0, 0)]
            padding[axis] = (radius, radius)
            padded = np.pad(inside, padding, mode="edge")
            inside = reduce(np.lib.stride_tricks.sliding_window_view(
                padded, 2 * radius + 1, axis=axis), axis=-1)
    if category == Category.METAL_NUT:
        box = bore_interior(sample, mask if mask is not None else Image.new("L", sample.size, 255)).getbbox()
        if not box:
            raise UnscorableImage("metal_bore_not_visible")
        l, t, r, b = box
        # Threads and concentric machined edges are normal features.
        dx, dy = _X - (l+r)/2, _Y - (t+b)/2
        radius = np.hypot(dx, dy)
        inside &= radius > max(r-l, b-t) * .76
    inside &= _INTERIOR
    if inside.mean() < .045:
        raise UnscorableImage("surface_not_visible")
    return inside


def _valleys(sample, inside, metal):
    """Look for elongated dark fissures with brighter material on BOTH sides."""
    gray = np.asarray(sample.convert("L").filter(ImageFilter.GaussianBlur(.35 if metal else .65)), dtype=np.float32)
    response = np.zeros_like(gray)
    directions = []
    level = np.median(gray[inside])
    for x, y in _DIRECTIONS:
        valley = np.zeros_like(gray)
        for width in ((2, 4) if metal else (2, 4, 7)):
            offset = round(width*y), round(width*x)
            a = np.roll(gray, offset, (0, 1))
            b = np.roll(gray, tuple(-i for i in offset), (0, 1))
            # Limit bright markings and highlights as evidence for a dark gap.
            flank = np.minimum(np.minimum(a, b), level * 1.12)
            contrast = 100 * (flank - gray) / (flank + 20)
            valley = np.maximum(valley, contrast)
        directions.append(valley)
    for i, valley in enumerate(directions):
        x, y = _DIRECTIONS[i]
        # Round dark pits also have bright flanks along the line itself.
        valley = np.maximum(0, valley - (.4 if metal else .2) * directions[(i+4) % 8])
        valley[~inside] = 0
        line = sum(np.roll(valley, (round(k*x), round(-k*y)), (0, 1))
                   for k in range(-6, 7, 2)) / 7
        response = np.maximum(response, line)
    response[~inside] = 0
    return response


def _thin_fissure(sample, inside, x, y):
    """Check for a continuous slender trace around the strongest valley."""
    window = np.s_[y-9:y+10, x-9:x+10]
    if not inside[y, x] or not inside[window].all():
        return 0.
    gray = np.asarray(sample.convert("L"))[window]
    level = np.median(gray)
    pixels = np.argwhere(gray < .65 * level)
    if len(pixels) < 9 or len(pixels) > 48:
        return 0.
    # Principal axes distinguish a thin, possibly tilted line from a compact pit.
    _, axes = np.linalg.eigh(np.cov(pixels.T))
    across, along = ((pixels - 9) @ axes).T
    if (np.std(across) > 1 or abs(np.mean(across)) > 1 or
            np.ptp(along) < 8 or np.diff(np.sort(along)).max() > 1.5):
        return 0.
    return float((level - np.median(gray[tuple(pixels.T)])) / (level + 20))


def _isolated_pit(sample, x, y):
    """A point-like hole has no dark continuation outside its immediate core."""
    radius = np.hypot(_X - x, _Y - y)
    gray = np.asarray(sample.convert("L"))
    ring = gray[(radius >= 9) & (radius < 16)]
    level = np.median(ring)
    return (np.percentile(gray[radius < 4], 5) < .55 * level
            and np.percentile(ring, 3) > .7 * level)


def _patch_support(base, category, sample, inside):
    """Measure local novelty relative to other patches on the same part."""
    patches = base.extractor.patches([sample])[0]
    side = isqrt(len(patches))
    xs, ys = base._patch_center_axes(sample.size, side)
    valid = inside[np.ix_(ys.astype(int), xs.astype(int))]
    if valid.sum() < 8:
        raise UnscorableImage("surface_not_visible")
    distances = base.banks[category].nearest_squared(patches[valid.ravel()])
    distances = np.sqrt(np.maximum(distances, 0))
    if not np.isfinite(distances).all():
        raise ValueError("Invalid PatchCore distances")
    # Uniform increases caused by an unfamiliar finish do not add evidence.
    median, upper = np.percentile(distances, [50, 95])
    support = np.zeros((side, side), dtype=np.float32)
    support[valid] = np.clip((distances - median) / max(upper - median, .15), 0, 1)
    # Each image location uses its nearest patch center, never a global peak.
    indices = np.arange(SIZE)
    cols = np.abs(xs[:, None] - indices).argmin(axis=0)
    rows = np.abs(ys[:, None] - indices).argmin(axis=0)
    return support[np.ix_(rows, cols)]


class HybridModel(RegionScorer):
    hybrid = True
    aligned_bottle = True

    def __init__(self, base):
        self.base = base
        self.identifier = f"hybrid-fracture-v1-{base.identifier}"
        self.thresholds = {
            Category.BOTTLE: THRESHOLD,
            Category.HAZELNUT: CategoryThreshold(Decimal(".875"), Decimal(".225")),
            Category.METAL_NUT: CategoryThreshold(Decimal("1.00"), Decimal(".20")),
        }

    def score_with_regions(self, category, image, mask=None):
        if category == Category.BOTTLE:
            sample, (left, top, step) = align_bottle(image.convert("RGB"))
            geometry, points = aligned_fracture_score(sample)
            # Keep raw glass for geometry. The fitted circle is more reliable
            # than a foreground silhouette for transparent bottles.
            view = prepare_bottle_view(sample) if mask is not None else sample
            support = _patch_support(self.base, category, view, _BOTTLE_RING)
            if not points:
                return Decimal(0), []
            x, y = points[0]
            # Keep strong angular breaks decisive even on unfamiliar glass.
            score = float(geometry) * (.96 + .16 * float(support[round(y), round(x)]))
            point = [left + step*x, top + step*y]
        else:
            sample = image.convert("RGB").resize((SIZE, SIZE))
            view = sample
            if mask is not None:
                mask = mask.convert("L").resize(sample.size, Image.Resampling.NEAREST)
                view = Image.composite(sample, sample.filter(ImageFilter.GaussianBlur(5)), mask)
            inside = _surface(category, sample, mask)
            support = _patch_support(self.base, category, view, inside)
            scale = 35 if category == Category.HAZELNUT else 54
            evidence = _valleys(sample, inside, category == Category.METAL_NUT) / scale * (.78 + .48 * support)
            y, x = divmod(int(evidence.argmax()), SIZE)
            score = float(evidence[y, x])
            if category == Category.HAZELNUT:
                depth = _thin_fissure(sample, inside, x, y)
                if depth:
                    score = max(score, depth * 100 / scale * (.78 + .48 * float(support[y, x])))
                elif score >= .65 and _isolated_pit(sample, x, y):
                    raise UnscorableImage("ambiguous_shell_opening")
            if category == Category.METAL_NUT and score >= .8 and _open_to_background(sample, x, y):
                raise UnscorableImage("ambiguous_metal_edge")
            point = [(x + .5) * image.width / SIZE, (y + .5) * image.height / SIZE]
        return Decimal(str(score)), [[float(v) for v in point]] if score else []
