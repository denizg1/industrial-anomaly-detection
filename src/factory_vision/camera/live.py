"""Locate the dominant foreground part against the station's background."""

from dataclasses import dataclass, field
from io import BytesIO
from math import ceil, hypot
from statistics import median

from PIL import Image, ImageChops, ImageDraw, ImageFilter

from ..domain import Category


# Approximate apparent part width in the corresponding MVTec AD reference view.
PART_FRACTION = {Category.HAZELNUT: .66, Category.METAL_NUT: .86, Category.BOTTLE: .90}


@dataclass(frozen=True)
class ProductRegion:
    circle: tuple[float, float, float]
    box: tuple[float, float, float, float]
    silhouette: Image.Image = field(default=None, compare=False, repr=False)

    def analysis_box(self, image, category):
        left, top, right, bottom = self.box
        side = max(right - left, bottom - top) / PART_FRACTION[category]
        side = min(ceil(side), *image.size)
        x = min(max(0, round((left + right - side) / 2)), image.width - side)
        y = min(max(0, round((top + bottom - side) / 2)), image.height - side)
        # Keep a wide or tall product intact if a square could clip it.
        if x > left or y > top or x + side < right or y + side < bottom:
            return 0, 0, image.width, image.height
        return x, y, x + side, y + side


def sample_frame(image):
    sample = image.copy()
    sample.thumbnail((160, 160), Image.Resampling.BOX)
    return sample


def locate_product(image, category, background_sample=None):
    candidates, sample = product_components(image, category, background_sample)
    return scaled_region(max(candidates, key=lambda item: len(item[0])), image, *sample.size) if candidates else None


def locate_products(image, category, background_sample=None):
    candidates, sample = product_components(image, category, background_sample, multiple=True)
    margin = 1 if category == Category.HAZELNUT else None
    return [scaled_region(candidate, image, *sample.size, with_silhouette=True, margin=margin)
            for candidate in candidates]


def is_hazelnut_shell(pixel):
    red, green, blue = pixel
    return red - green >= 10 and red - blue >= 28


def product_components(image, category, background_sample, *, multiple=False):
    sample = sample_frame(image)
    width, height = sample.size
    if min(width, height) < 8:
        return [], sample

    has_reference = background_sample is not None and background_sample.size == sample.size
    reference = background_sample if has_reference else None
    if reference is None:
        reference, cutoff = border_reference(sample)
    else:
        cutoff = 36
    red, green, blue = ImageChops.difference(sample, reference).split()
    contrast = ImageChops.lighter(ImageChops.lighter(red, green), blue)
    foreground = {divmod(index, width) for index, value in enumerate(contrast.getdata()) if value >= cutoff}
    if category == Category.HAZELNUT:
        # Orange-brown shell pixels separate the nut from neutral shadows and fabric.
        # An empty reference also suppresses any fixed warm-colored background.
        warm = {divmod(index, width) for index, pixel in enumerate(sample.getdata())
                if is_hazelnut_shell(pixel)}
        if has_reference:
            warm &= foreground
        preferred = product_candidates(warm, width, height, include_edges=multiple)
        if not multiple and preferred:
            return preferred, sample
        if multiple:
            # Contrast alone also detects neutral fabric and shadows. A partly
            # dark shell can still qualify when enough of its pixels look warm.
            occupied = set().union(*(component for component, _ in preferred))
            other = product_candidates(foreground, width, height, include_edges=True)
            additional = [
                candidate for candidate in other
                if occupied.isdisjoint(candidate[0])
                and len(warm.intersection(candidate[0])) >= max(4, ceil(.12 * len(candidate[0])))
            ]
            return preferred + additional, sample

    return product_candidates(foreground, width, height, include_edges=multiple), sample


def product_candidates(foreground, width, height, *, include_edges):
    minimum = max(24, width * height * .003)
    candidates = []
    while foreground:
        component = [foreground.pop()]
        for y, x in component:
            for neighbor in ((y, x - 1), (y, x + 1), (y - 1, x), (y + 1, x)):
                if neighbor in foreground:
                    foreground.remove(neighbor)
                    component.append(neighbor)
        if not minimum <= len(component) <= .78 * width * height:
            continue
        ys, xs = zip(*component)
        left, right = min(xs), max(xs)
        top, bottom = min(ys), max(ys)
        span_x, span_y = right - left + 1, bottom - top + 1
        if not include_edges and (left == 0 or top == 0 or right == width - 1 or bottom == height - 1):
            continue
        if min(span_x, span_y) < max(5, .42 * max(span_x, span_y)):
            continue
        if len(component) < .22 * span_x * span_y:
            continue
        candidates.append((component, (left, top, right + 1, bottom + 1)))
    return candidates


def scaled_region(candidate, image, width, height, *, with_silhouette=False, margin=None):
    component, (left, top, right, bottom) = candidate
    scale_x, scale_y = image.width / width, image.height / height
    center_x, center_y = (left + right) / 2, (top + bottom) / 2
    radius = max(hypot((x + .5 - center_x) * scale_x, (y + .5 - center_y) * scale_y) for y, x in component)
    silhouette = None
    if with_silhouette:
        spans = {}
        for y, x in component:
            low, high = spans.get(y, (x, x))
            spans[y] = min(low, x), max(high, x)
        silhouette = Image.new("L", (width, height))
        draw = ImageDraw.Draw(silhouette)
        for y, (low, high) in spans.items():
            draw.line((low, y, high, y), fill=255)
        # Include the outline and nearby pixels so edge defects still contribute.
        if margin is None:
            margin = max(2, ceil(.10 * max(right - left, bottom - top)))
        silhouette = silhouette.filter(ImageFilter.MaxFilter(2 * margin + 1))
    return ProductRegion(
        (center_x * scale_x, center_y * scale_y, radius * 1.08 + max(scale_x, scale_y)),
        (left * scale_x, top * scale_y, right * scale_x, bottom * scale_y),
        silhouette,
    )


def has_usable_detail(image):
    """Reject very soft frames before scoring fine surface detail."""
    return detail_fraction(image) >= .01


def detail_fraction(image):
    gray = image.convert("L").resize((96, 96), Image.Resampling.BILINEAR)
    neutral, min_contrast = 128, 12
    laplacian = ImageFilter.Kernel((3, 3), (0, -1, 0, -1, 4, -1, 0, -1, 0), scale=1, offset=neutral)
    levels = gray.filter(laplacian).crop((1, 1, 95, 95)).histogram()
    strong_edges = sum(levels[:neutral - min_contrast + 1]) + sum(levels[neutral + min_contrast:])
    return strong_edges / sum(levels)


def border_reference(sample):
    width, height = sample.size
    rim = max(1, min(width, height) // 24)
    edges = [
        *sample.crop((0, 0, width, rim)).getdata(),
        *sample.crop((0, height - rim, width, height)).getdata(),
        *sample.crop((0, rim, rim, height - rim)).getdata(),
        *sample.crop((width - rim, rim, width, height - rim)).getdata(),
    ]
    background = tuple(round(median(channel)) for channel in zip(*edges))
    noise = sorted(max(abs(value - base) for value, base in zip(pixel, background)) for pixel in edges)
    return Image.new("RGB", sample.size, background), max(28, noise[3 * len(noise) // 4] + 16)


def preview_jpeg(image, circle=None, *, tracked=(), anomaly_regions=(), analysis_box=None):
    preview = image.copy()
    preview.thumbnail((960, 720))
    draw = ImageDraw.Draw(preview)
    for (x, y, radius), label in ([(circle, None)] if circle else tracked):
        scale = preview.width / image.width
        x *= scale
        y *= scale
        radius *= scale
        for padding, color in ((2, (30, 0, 0)), (0, (255, 22, 36))):
            extent = radius + padding
            draw.ellipse((x - extent, y - extent, x + extent, y + extent),
                         outline=color, width=max(5, preview.width // 145))
        if label:
            draw.text((max(0, x - radius), max(0, y - radius - 14)), label,
                      fill="white", stroke_width=2, stroke_fill="black")
    if anomaly_regions:
        left, top, right, bottom = analysis_box or (0, 0, *image.size)
        scale_x, scale_y = preview.width / image.width, preview.height / image.height
        radius = max(4, min(10, min((right - left) * scale_x, (bottom - top) * scale_y) * .045))
        for index, (x, y) in reversed(list(enumerate(anomaly_regions))):
            x, y = (left + x) * scale_x, (top + y) * scale_y
            color = "#ff2439" if index == 0 else "#ffd129"
            draw.ellipse((x - radius - 1, y - radius - 1, x + radius + 1, y + radius + 1),
                         outline="#171717", width=4)
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), outline=color, width=2)
    output = BytesIO()
    preview.save(output, "JPEG", quality=82)
    return output.getvalue()
