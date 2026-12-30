"""Associate separated products across stationary and moving camera frames."""

from dataclasses import dataclass, field
from math import hypot
from statistics import median
from typing import Optional
from uuid import uuid4

from PIL import ImageChops

from .live import ProductRegion, align_background_light, sample_frame
from .frame_selection import FrameSelection


DIRECTIONS = {"right": (0, 1), "left": (0, -1), "down": (1, 1), "up": (1, -1)}
STATIONARY = "stationary"
REACQUIRE_NS = 750_000_000


@dataclass
class Track:
    product_id: str
    region: ProductRegion
    frame: int
    missing_since_ns: Optional[int] = None
    vacant_since_ns: Optional[int] = None
    background_rgb: Optional[tuple] = None
    velocity: tuple[float, float] = (0., 0.)
    result: Optional[dict] = None
    observed_ns: Optional[int] = None
    deadline_ns: Optional[int] = None
    selection: FrameSelection = field(default_factory=FrameSelection)
    pending_record: Optional[tuple] = None

    def observe(self, now_ns, direction, size, travel_ns):
        """Start timing at full entry, tightening the deadline if the product moves ahead."""
        if direction != STATIONARY:
            axis, sign = DIRECTIONS[direction]
            low, high = self.region.box[axis], self.region.box[axis + 2]
            span = size[axis]
            if self.observed_ns is None and (low <= 0 if sign > 0 else high >= span):
                return
            # Treat the full visible path as the configured travel distance.
            path = max(1, span - (high - low))
            left = span - high if sign > 0 else low
            deadline = now_ns + round(travel_ns * min(1, max(0, left / path)))
            self.deadline_ns = deadline if self.deadline_ns is None else min(self.deadline_ns, deadline)
        if self.observed_ns is None:
            self.observed_ns = now_ns

    @property
    def priority(self):
        return self.deadline_ns if self.deadline_ns is not None else self.observed_ns

    def predicted(self, frame):
        return tuple(p + v * (frame - self.frame) for p, v in zip(self.region.circle[:2], self.velocity))


class ConveyorTracker:
    def __init__(self, direction):
        self.stationary = direction == STATIONARY
        if not self.stationary:
            self.axis, self.sign = DIRECTIONS[direction]
        self.frame = 0
        self.tracks = []

    def update(self, regions, now_ns, image=None, background=None):
        self.frame += 1
        active, expired = [], []
        for track in self.tracks:
            absent_since = track.vacant_since_ns if self.stationary and image is not None else track.missing_since_ns
            if absent_since is None or now_ns - absent_since <= REACQUIRE_NS:
                active.append(track)
            elif track.result is None and track.selection.best is not None:
                expired.append(track)
        self.tracks = active + expired
        predictions = [track.predicted(self.frame) for track in active]
        candidates = []
        merged = set()
        for index, region in enumerate(regions):
            left, top, right, bottom = region.box
            if sum(left <= x <= right and top <= y <= bottom for x, y in predictions) > 1:
                merged.add(index)
                continue
            for ti, track in enumerate(active):
                previous = track.region.circle
                center = region.circle
                radius = max(previous[2], center[2])
                delta = [new - old for new, old in zip(center, previous)]
                elapsed = self.frame - track.frame
                distance = hypot(*delta[:2])
                if self.stationary:
                    if distance > .65 * radius and not mostly_overlapping(region.box, track.region.box):
                        continue
                elif (delta[self.axis] * self.sign < -.48 * radius
                      or abs(delta[1 - self.axis]) > .85 * radius
                      or distance > 3.0 * radius * elapsed):
                    continue
                predicted = predictions[ti]
                error = hypot(center[0] - predicted[0], center[1] - predicted[1]) / radius
                if not self.stationary and elapsed > 2 and error > 2:
                    continue
                candidates.append((error, ti, index))

        associated = {}
        taken = set()
        for _, ti, index in sorted(candidates):
            if ti in taken or index in associated:
                continue
            track = active[ti]
            region = regions[index]
            if not self.stationary:
                elapsed = self.frame - track.frame
                track.velocity = tuple((new - old) / elapsed
                                       for new, old in zip(region.circle[:2], track.region.circle[:2]))
            track.region, track.frame = region, self.frame
            track.missing_since_ns = None
            track.vacant_since_ns = None
            if self.stationary and image is not None:
                track.background_rgb = surrounding_tone(image, region.box)
            taken.add(ti)
            associated[index] = track

        reference_difference = None
        if self.stationary and image is not None and background is not None and len(taken) < len(active):
            sample = sample_frame(image)
            if background.size == sample.size:
                reference_difference = ImageChops.difference(sample, align_background_light(sample, background))
        for ti, track in enumerate(active):
            if ti in taken:
                continue
            if track.missing_since_ns is None:
                track.missing_since_ns = now_ns
            if self.stationary and image is not None:
                if region_is_vacant(image, track, reference_difference):
                    if track.vacant_since_ns is None:
                        track.vacant_since_ns = now_ns
                else:
                    track.vacant_since_ns = None
        for index, region in enumerate(regions):
            if index not in associated and index not in merged:
                track = Track(uuid4().hex, region, self.frame)
                if self.stationary and image is not None:
                    track.background_rgb = surrounding_tone(image, region.box)
                self.tracks.append(track)
                associated[index] = track
        return list(associated.values()), expired


def mostly_overlapping(box, previous):
    l, t, r, b = box
    x, y, u, v = previous
    overlap = max(0, min(r, u) - max(l, x)) * max(0, min(b, v) - max(t, y))
    area, previous_area = (r - l) * (b - t), (u - x) * (v - y)
    return min(area, previous_area) >= .45 * max(area, previous_area) and overlap >= .68 * min(area, previous_area)


def surrounding_tone(image, box):
    left, top, right, bottom = box
    margin = max(2, min(right - left, bottom - top) * .12)
    pixels = image.load()
    points = [(x, y) for x in (left - margin, right + margin)
              for y in (top + (bottom - top) * .25, top + (bottom - top) * .75)]
    points += [(x, y) for y in (top - margin, bottom + margin)
               for x in (left + (right - left) * .25, left + (right - left) * .75)]
    samples = [pixels[round(x), round(y)] for x, y in points
               if 0 <= round(x) < image.width and 0 <= round(y) < image.height]
    return tuple(median(channel) for channel in zip(*samples)) if len(samples) >= 4 else None


def region_is_vacant(image, track, reference_difference=None):
    if reference_difference is not None:
        sx = reference_difference.width / image.width
        sy = reference_difference.height / image.height
        l, t, r, b = track.region.box
        crop = reference_difference.crop((l * sx, t * sy, r * sx, b * sy))
        matches = sum(max(pixel) <= 18 for pixel in crop.getdata())
        return matches >= .985 * crop.width * crop.height
    tone = surrounding_tone(image, track.region.box)
    if tone is None or track.background_rgb is None:
        return False
    if max(abs(a - b) for a, b in zip(tone, track.background_rgb)) > 28:
        return False
    crop = image.crop(track.region.box)
    crop.thumbnail((32, 32))
    matches = sum(max(abs(a - b) for a, b in zip(pixel, tone)) <= 18 for pixel in crop.getdata())
    return matches >= .985 * crop.width * crop.height


def isolated_analysis_box(image, category, region, others):
    """Keep neighboring parts out of the crop while retaining this part's full outline."""
    left, top, right, bottom = region.analysis_box(image, category)
    own_l, own_t, own_r, own_b = region.box
    if own_l <= 0 or own_t <= 0 or own_r >= image.width or own_b >= image.height:
        return None
    for other in others:
        l, t, r, b = other.box
        if l >= right or r <= left or t >= bottom or b <= top:
            continue
        if r <= own_l:
            left = max(left, round(r))
        elif l >= own_r:
            right = min(right, round(l))
        elif b <= own_t:
            top = max(top, round(b))
        elif t >= own_b:
            bottom = min(bottom, round(t))
        else:
            return None
    return left, top, right, bottom
