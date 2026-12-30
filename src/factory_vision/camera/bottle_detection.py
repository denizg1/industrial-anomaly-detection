"""Locate visible bottle mouths in contrast and paper-backed views."""

from itertools import groupby
from statistics import median

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps

from .components import filled_outline, product_candidates


def bottle_background_visible(contrast):
    """Require a view of the background around the mouth for top-down inspection."""
    width, height = contrast.size
    rim = max(1, min(width, height) // 30)
    bands = (
        (0, 0, width, rim), (0, height - rim, width, height),
        (0, rim, rim, height - rim), (width - rim, rim, width, height - rim),
    )
    near_background = sum(sum(contrast.crop(box).histogram()[:25]) for box in bands)
    return near_background >= .60 * (2 * rim * (width + height - 2 * rim))


def paper_span(gray):
    """Find the continuous light strip present at both opposing frame edges."""
    width, height = gray.size
    rim = max(2, height // 24)
    pixels = gray.load()
    light = [
        min(median(pixels[x, y] for y in range(rim)),
            median(pixels[x, y] for y in range(height - rim, height))) >= 155
        for x in range(width)
    ]
    spans = []
    for is_light, indices in groupby(range(width), key=light.__getitem__):
        if is_light:
            group = list(indices)
            spans.append((group[0], group[-1] + 1))
    left, right = max(spans, key=lambda span: span[1] - span[0], default=(0, 0))
    return (left, right) if right - left >= .5 * width else None


def paper_bottle_mouths(sample):
    """Find glass on a light sheet even when the surrounding table is visible."""
    gray = sample.convert("L")
    horizontal = paper_span(gray)
    vertical = paper_span(gray.transpose(Image.Transpose.TRANSPOSE))
    if horizontal is None and vertical is None:
        return []
    left, right = horizontal or (0, gray.width)
    top, bottom = vertical or (0, gray.height)
    paper = gray.crop((left, top, right, bottom))
    # Estimate the local paper tone across soft shadows while retaining the thin rim.
    illumination = paper.filter(ImageFilter.MaxFilter(9)).filter(ImageFilter.MinFilter(9))
    contrast = ImageChops.subtract(illumination, paper)
    return [([(y + top, x + left) for y, x in component], (l + left, t + top, r + left, b + top))
            for component, (l, t, r, b) in transparent_bottle_mouths(contrast, paper)]


def bottle_mouth_candidates(candidates, size):
    """Keep mouth-shaped outlines and suppress separate reflections inside them."""
    def box_area(candidate):
        _, (left, top, right, bottom) = candidate
        return (right - left) * (bottom - top)

    mouths = []
    for component, box in sorted(candidates, key=box_area, reverse=True):
        left, top, right, bottom = box
        width, height = right - left, bottom - top
        if min(width, height) < .66 * max(width, height):
            continue
        outline = filled_outline(component, size)
        coverage = outline.histogram()[255] / (width * height)
        if not .62 <= coverage <= .94:
            continue
        if any(l <= left and t <= top and r >= right and b >= bottom for _, (l, t, r, b) in mouths):
            continue
        mouths.append((component, box))
    return mouths


def transparent_bottle_mouths(contrast, reference):
    """Recover an enclosed low-contrast rim using absolute RGB contrast."""
    light = reference.convert("L").resize((1, 1), Image.Resampling.BOX).getpixel((0, 0)) >= 155
    threshold = 14 if light else 10
    edges = contrast.point(lambda value: 255 if value >= threshold else 0)
    closed = edges.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.MinFilter(3))
    padded = ImageOps.expand(closed, 1, fill=0)
    ImageDraw.floodfill(padded, (0, 0), 128)
    enclosed = padded.crop((1, 1, contrast.width + 1, contrast.height + 1))
    width, height = contrast.size
    filled = {divmod(index, width) for index, value in enumerate(enclosed.getdata()) if value != 128}
    candidates = product_candidates(filled, width, height, include_edges=False)
    mouths = []
    for component, box in bottle_mouth_candidates(candidates, contrast.size):
        left, top, right, bottom = box
        if min(left, top, width - right, height - bottom) < 2:
            continue
        outline = filled_outline(component, contrast.size)
        border = ImageChops.subtract(outline.filter(ImageFilter.MaxFilter(7)), outline)
        surroundings = contrast.histogram(border)
        if sum(surroundings[:threshold]) >= .70 * sum(surroundings):
            mouths.append((component, box))
    return mouths
