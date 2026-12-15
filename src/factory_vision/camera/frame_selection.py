"""Choose a scoreable belt frame before the simulated sorting deadline."""

from dataclasses import dataclass
from math import cos, sin, tau
from statistics import median
from typing import Optional

from PIL import Image, ImageChops, ImageDraw, ImageFilter

from ..domain import Category
from .live import detail_fraction, is_hazelnut_shell


FRAME_POLICIES = ("first", "fixed", "adaptive")
MAX_CANDIDATES = 3
MAX_WAIT_NS = 240_000_000
MIN_NEXT_FRAME_NS = 80_000_000
INITIAL_PROCESSING_NS = 80_000_000
MAX_SATURATED_FRACTION = .08


def frame_collection_cutoff(observations, travel_ns, reserve_ns):
    """Latest common capture cutoff that leaves a serial processing slot per product."""
    return min((observed_ns + travel_ns - index * reserve_ns
                for index, observed_ns in enumerate(sorted(observations), 1)), default=None)


@dataclass(frozen=True)
class Candidate:
    crop: Image.Image
    mask: Image.Image
    frame: int
    captured_ns: int
    acquisition_ns: int
    quality: float
    issue: Optional[str] = None
    glare_fraction: Optional[float] = None
    saturated_fraction: Optional[float] = None


def hazelnut_shell_mask(crop, mask):
    """Refine the detected outline without cutting dark gaps inside the shell."""
    sample = crop.copy()
    sample.thumbnail((192, 192), Image.Resampling.BOX)
    limit = mask.resize(sample.size, Image.Resampling.NEAREST)
    bounds = limit.getbbox()
    if bounds is None:
        return mask
    pixels, allowed = sample.load(), limit.load()
    refined = Image.new("L", sample.size)
    draw = ImageDraw.Draw(refined)
    left, top, right, bottom = bounds
    for y in range(top, bottom):
        xs = [x for x in range(left, right) if allowed[x, y] and is_hazelnut_shell(pixels[x, y])]
        if len(xs) >= 5:
            draw.line((xs[0], y, xs[-1], y), fill=255)
    if refined.getbbox() is None:
        return mask
    return refined.resize(crop.size, Image.Resampling.NEAREST)


def bottle_lip_mask(crop, mask, center):
    """Tighten a clear-glass outline when a complete dark lip is visible inside it."""
    width, height = crop.size
    radius = min(width, height) / 2
    if radius < 20:
        return mask
    cx, cy = center
    if min(cx, cy, width - cx, height - cy) < .90 * radius + 1:
        return mask
    pixels = crop.convert("L").filter(ImageFilter.GaussianBlur(.8)).load()
    directions = [(cos(i * tau / 32), sin(i * tau / 32)) for i in range(32)]

    def ring(fraction):
        return [pixels[round(cx + dx * radius * fraction), round(cy + dy * radius * fraction)]
                for dx, dy in directions]

    inside = ring(.45)
    for fraction in (.56, .60, .64, .68, .72):
        lip = ring(fraction)
        outside = ring(fraction + .16)
        if (median(inside) - median(lip) >= 16
                and median(outside) - median(lip) >= 13
                and sum(min(a - b, c - b) >= 8 for a, b, c in zip(inside, lip, outside)) >= 19):
            edge = radius * (fraction + .17)
            outline = Image.new("L", crop.size)
            ImageDraw.Draw(outline).ellipse((cx - edge, cy - edge, cx + edge, cy + edge), fill=255)
            return ImageChops.multiply(mask, outline)
    return mask


def highlight_fractions(crop, small_mask):
    """Measure bright, nearly white pixels inside the product silhouette."""
    product = small_mask.point(lambda pixel: 255 if pixel >= 128 else 0)
    interior = product.filter(ImageFilter.MinFilter(3))
    count = interior.histogram()[255]
    if not count:
        return 0.0, 0.0
    sample = crop.resize(small_mask.size)
    red, green, blue = sample.split()
    weakest = ImageChops.darker(ImageChops.darker(red, green), blue)
    bright_metal = weakest.point(lambda pixel: 255 if pixel >= 215 else 0)
    included = ImageChops.multiply(interior, bright_metal)
    luminance = sample.convert("L")
    bright = luminance.histogram(included)
    nearly_white = weakest.point(lambda pixel: 255 if pixel >= 232 else 0)
    saturated = luminance.histogram(ImageChops.multiply(included, nearly_white))
    return sum(bright[232:]) / count, sum(saturated[248:]) / count


def candidate_frame(image, region, box, frame, captured_ns, acquisition_ns, *, category, issue=None, glare_aware=False):
    crop = image.crop(box)
    detail = detail_fraction(crop)
    sx = region.silhouette.width / image.width
    sy = region.silhouette.height / image.height
    mask = region.silhouette.transform(crop.size, Image.Transform.AFFINE, (sx, 0, sx * box[0], 0, sy, sy * box[1]))
    if category == Category.HAZELNUT:
        mask = hazelnut_shell_mask(crop, mask)
    elif category == Category.BOTTLE:
        mask = bottle_lip_mask(crop, mask, (region.circle[0] - box[0], region.circle[1] - box[1]))
    small_mask = mask.resize((96, 96))
    histogram = crop.convert("L").resize((96, 96)).histogram(small_mask.point(lambda pixel: 255 if pixel >= 128 else 0))
    clipped = (sum(histogram[:8]) + sum(histogram[248:])) / max(1, sum(histogram))
    quality = detail - .25 * clipped
    glare = saturated = None
    if glare_aware and category == Category.METAL_NUT:
        glare, saturated = highlight_fractions(crop, small_mask)
        quality -= .8 * glare
        if issue is None and saturated >= MAX_SATURATED_FRACTION:
            issue = "frame_glare_excessive"
    if issue is None and detail < .01:
        issue = "frame_quality_insufficient"
    return Candidate(crop, mask, frame, captured_ns, acquisition_ns, quality, issue, glare, saturated)


@dataclass
class FrameSelection:
    first: Optional[Candidate] = None
    best: Optional[Candidate] = None
    image: Optional[Image.Image] = None
    box: Optional[tuple] = None
    circle: Optional[tuple] = None
    count: int = 0
    started_ns: Optional[int] = None

    def offer(self, candidate, image, box, circle):
        if self.started_ns is None:
            self.started_ns = candidate.captured_ns
        if self.first is None or (self.first.issue and not candidate.issue):
            self.first = candidate
        if not candidate.issue:
            self.count += 1
        if self.best is None or (not candidate.issue, candidate.quality) > (not self.best.issue, self.best.quality):
            self.best, self.image, self.box, self.circle = candidate, image, box, circle

    def reason(self, policy, now_ns, cutoff_ns, next_frame_ns, *, visible=True, finish_early=False):
        if self.best is None:
            return None
        if policy == "first":
            return "first" if not self.best.issue else None
        if not visible:
            return "left_view"
        limit_ns, limit_reason = self.timer_deadline(cutoff_ns)
        if now_ns >= limit_ns:
            return limit_reason
        if self.count >= MAX_CANDIDATES:
            return "candidate_limit"
        if (policy == "adaptive" or (finish_early and not self.best.issue)) and now_ns + next_frame_ns >= limit_ns:
            return limit_reason
        return None

    def timer_deadline(self, cutoff_ns):
        maximum = self.started_ns + MAX_WAIT_NS
        if cutoff_ns is not None and cutoff_ns <= maximum:
            return cutoff_ns, "deadline"
        return maximum, "wait_limit"
