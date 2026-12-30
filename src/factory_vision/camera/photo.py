"""Prepare a single isolated product identically for calibration and inspection."""

from dataclasses import dataclass
from typing import Optional

from .conveyor_tracking import isolated_analysis_box
from .frame_selection import Candidate, candidate_frame
from .live import locate_products


@dataclass(frozen=True)
class Photo:
    region_count: int
    circle: Optional[tuple] = None
    box: Optional[tuple] = None
    frame: Optional[Candidate] = None
    issue: Optional[str] = None


def prepare_photo(image, category, captured_ns=0, acquisition_ns=0):
    regions = locate_products(image, category)
    if not regions:
        return Photo(0, issue="frame_no_product")
    region = max(regions, key=lambda item: item.circle[2])
    return prepare_region(image, category, region, regions, captured_ns, acquisition_ns)


def prepare_region(image, category, region, regions, captured_ns, acquisition_ns):
    box = isolated_analysis_box(image, category, region, (r for r in regions if r is not region))
    if box is None:
        return Photo(len(regions), region.circle, issue="frame_not_isolated")
    frame = candidate_frame(image, region, box, 0, captured_ns, acquisition_ns, category=category)
    return Photo(len(regions), region.circle, box, None if frame.issue else frame, frame.issue)


def fitted_bottle_mask(image):
    """Use the fitted rim for a close-up with no separate silhouette."""
    from PIL import Image, ImageDraw
    from ..vision.bottle_view import align_bottle, RIM_RADIUS, SIZE

    _, (left, top, step) = align_bottle(image)
    x, y = left + SIZE / 2 * step, top + SIZE / 2 * step
    radius = RIM_RADIUS * step
    mask = Image.new("L", image.size)
    ImageDraw.Draw(mask).ellipse((x-radius, y-radius, x+radius, y+radius), fill=255)
    return mask
