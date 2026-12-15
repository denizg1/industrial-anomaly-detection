"""Locate the dominant foreground part against the station's background."""

from dataclasses import dataclass, field
from io import BytesIO
from itertools import groupby
from math import atan2, ceil, hypot, tau
from statistics import median

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps

from ..domain import Category
from ..vision.bore import bore_interior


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
    return [scaled_region(candidate, image, *sample.size, with_silhouette=True, margin=margin,
                          exact_outline=category == Category.METAL_NUT)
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
    if has_reference:
        reference = align_background_light(sample, background_sample)
        cutoff = 36
    else:
        reference, cutoff = border_reference(sample)
    red, green, blue = ImageChops.difference(sample, reference).split()
    contrast = ImageChops.lighter(ImageChops.lighter(red, green), blue)
    if category == Category.BOTTLE and not bottle_background_visible(contrast):
        return paper_bottle_mouths(sample), sample
    foreground = {divmod(index, width) for index, value in enumerate(contrast.getdata()) if value >= cutoff}
    if category == Category.BOTTLE:
        candidates = product_candidates(foreground, width, height, include_edges=multiple)
        mouths = bottle_mouth_candidates(candidates, sample.size)
        if not mouths:
            mouths = transparent_bottle_mouths(contrast, reference) or paper_bottle_mouths(sample)
        return mouths, sample
    if category == Category.METAL_NUT:
        candidates = product_candidates(foreground, width, height, include_edges=multiple)
        return metal_nut_candidates(candidates, sample, reference), sample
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


def metal_nut_candidates(candidates, sample, reference):
    """Require a bore and refine the outer contour using the metal's local color."""
    width, height = sample.size
    pixels, base = sample.load(), reference.load()
    products = []
    for component, (left, top, right, bottom) in candidates:
        # A padded, filled mask lets the bore detector examine the dark opening.
        box = (max(0, left - 2), max(0, top - 2), min(width, right + 2), min(height, bottom + 2))
        outline = filled_outline(component, sample.size)
        l, t, r, b = bore_interior(sample.crop(box), outline.crop(box)).getbbox() or (0, 0, 0, 0)
        if min(r - l, b - t) < 4:
            continue
        cx, cy = (l + r) / 2 + box[0], (t + b) / 2 + box[1]
        rx, ry = (r - l) / 2, (b - t) / 2
        ring = [tuple(pixels[x, y][i] - base[x, y][i] for i in range(3))
                for y, x in component if 1.3**2 <= ((x + .5 - cx) / rx)**2 + ((y + .5 - cy) / ry)**2 <= 1.9**2]
        if not ring:
            continue
        color_axis = tuple(median(channel) for channel in zip(*ring))
        strength = sum(channel * channel for channel in color_axis)
        foreground = set(component)
        if strength >= 18**2:
            foreground = {
                (y, x) for y, x in foreground
                if sum((pixels[x, y][i] - base[x, y][i]) * color_axis[i] for i in range(3)) >= .34 * strength
            }
        parts = [part for part in product_candidates(foreground, width, height, include_edges=True)
                 if part[1][0] < cx < part[1][2] and part[1][1] < cy < part[1][3]]
        part = max(parts, key=lambda item: len(item[0]), default=(component, (left, top, right, bottom)))
        products.append(trim_metal_nut_shadow(part, sample, (cx, cy)))
    return products


def trim_metal_nut_shadow(candidate, sample, center):
    """Remove an extended one-sided projection relative to the bore-centered metal body."""
    component, _ = candidate
    cx, cy = center
    sector_count = 24
    extent = [0.0] * sector_count
    tips = [None] * sector_count
    observations = []
    for y, x in component:
        dx, dy = x + .5 - cx, y + .5 - cy
        sector = int((atan2(dy, dx) % tau) * sector_count / tau) % sector_count
        radius = hypot(dx, dy)
        if radius > extent[sector]:
            extent[sector] = radius
            tips[sector] = x, y, dx / radius, dy / radius
        observations.append((y, x, sector, radius))
    typical = median(extent)
    long = {i for i, radius in enumerate(extent) if radius > 1.65 * typical}
    # Require a wide, strongly elongated tail. An isolated bent tine must not trigger trimming.
    longest = max(extent)
    if not typical or longest < 2.2 * typical:
        return candidate
    width, height = sample.size
    pixels = sample.load()
    soft = set()
    for i in long:
        x, y, dx, dy = tips[i]
        ray = [(round(x + offset * dx), round(y + offset * dy)) for offset in (-1, 0, 1, 2)]
        if all(0 <= x < width and 0 <= y < height for x, y in ray):
            steps = [max(abs(a - b) for a, b in zip(pixels[before], pixels[after]))
                     for before, after in zip(ray, ray[1:])]
            if max(steps) <= 16:
                soft.add(i)
    if not any(all((i + shift) % sector_count in soft for shift in range(3)) for i in soft):
        return candidate
    # Include both shoulders of that projection, keeping the non-elongated metal outline intact.
    shoulders = {(i + shift) % sector_count for i in soft for shift in (-1, 1)}
    affected = soft | (shoulders - long)
    limit = 1.22 * typical + 1
    trimmed = {(y, x) for y, x, sector, radius in observations if sector not in affected or radius <= limit}
    parts = [part for part in product_candidates(trimmed, *sample.size, include_edges=True)
             if part[1][0] < cx < part[1][2] and part[1][1] < cy < part[1][3]]
    return max(parts, key=lambda part: len(part[0]), default=candidate)


def filled_outline(component, size):
    silhouette = Image.new("L", size)
    ImageDraw.Draw(silhouette).point([(x, y) for y, x in component], fill=255)
    padded = ImageOps.expand(silhouette, 1, fill=0)
    ImageDraw.floodfill(padded, (0, 0), 128)
    return padded.crop((1, 1, size[0] + 1, size[1] + 1)).point(lambda value: 0 if value == 128 else 255)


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


def scaled_region(candidate, image, width, height, *, with_silhouette=False, margin=None, exact_outline=False):
    component, (left, top, right, bottom) = candidate
    scale_x, scale_y = image.width / width, image.height / height
    center_x, center_y = (left + right) / 2, (top + bottom) / 2
    radius = max(hypot((x + .5 - center_x) * scale_x, (y + .5 - center_y) * scale_y) for y, x in component)
    silhouette = None
    if with_silhouette and exact_outline:
        # Keep a narrow band on both sides of the edge for the patch descriptor.
        edge_margin = max(1, ceil(max(right - left, bottom - top) / 28))
        silhouette = filled_outline(component, (width, height)).filter(ImageFilter.MaxFilter(2 * edge_margin + 1))
    elif with_silhouette:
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


def align_background_light(sample, reference):
    """Compensate a shared exposure or color shift in a saved empty frame."""
    width, height = sample.size
    rim = max(1, min(width, height) // 24)
    differences = ImageChops.subtract(sample, reference, offset=128)
    borders = (
        (0, 0, width, rim), (0, height - rim, width, height),
        (0, rim, rim, height - rim), (width - rim, rim, width, height - rim),
    )
    shifts = [tuple(round(median(channel)) - 128
                    for channel in zip(*differences.crop(box).getdata())) for box in borders]
    correction = tuple(round(median(channel)) for channel in zip(*shifts))
    agreeing = sum(max(abs(value - center) for value, center in zip(shift, correction)) <= 12
                   for shift in shifts)
    if agreeing < 3 or not any(correction) or max(map(abs, correction)) > 64:
        return reference
    lut = [max(0, min(255, value + shift)) for shift in correction for value in range(256)]
    return reference.point(lut)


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
