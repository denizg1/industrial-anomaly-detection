"""Associate separated products across stationary and moving camera frames."""

from dataclasses import dataclass, field
from math import hypot
from typing import Optional
from uuid import uuid4

from .live import ProductRegion
from .frame_selection import FrameSelection


DIRECTIONS = {"right": (0, 1), "left": (0, -1), "down": (1, 1), "up": (1, -1)}
STATIONARY = "stationary"
MAX_MISSED_FRAMES = 4


@dataclass
class Track:
    product_id: str
    region: ProductRegion
    frame: int
    velocity: tuple[float, float] = (0., 0.)
    result: Optional[dict] = None
    observed_ns: Optional[int] = None
    selection: FrameSelection = field(default_factory=FrameSelection)
    pending_record: Optional[tuple] = None

    def predicted(self, frame):
        return tuple(p + v * (frame - self.frame) for p, v in zip(self.region.circle[:2], self.velocity))


class ConveyorTracker:
    def __init__(self, direction):
        self.stationary = direction == STATIONARY
        if not self.stationary:
            self.axis, self.sign = DIRECTIONS[direction]
        self.frame = 0
        self.tracks = []

    def update(self, regions):
        self.frame += 1
        self.tracks = [track for track in self.tracks
                       if track.pending_record or self.frame - track.frame <= MAX_MISSED_FRAMES + 1]
        predictions = [track.predicted(self.frame) for track in self.tracks]
        candidates = []
        merged = set()
        for index, region in enumerate(regions):
            left, top, right, bottom = region.box
            if sum(left <= x <= right and top <= y <= bottom for x, y in predictions) > 1:
                merged.add(index)
                continue
            for ti, track in enumerate(self.tracks):
                previous = track.region.circle
                center = region.circle
                radius = max(previous[2], center[2])
                delta = [new - old for new, old in zip(center, previous)]
                elapsed = self.frame - track.frame
                distance = hypot(*delta[:2])
                if self.stationary:
                    if distance > .65 * radius:
                        continue
                elif (delta[self.axis] * self.sign < -.48 * radius
                      or abs(delta[1 - self.axis]) > .85 * radius
                      or distance > 3.0 * radius * elapsed):
                    continue
                predicted = predictions[ti]
                error = hypot(center[0] - predicted[0], center[1] - predicted[1]) / radius
                candidates.append((error, ti, index))

        associated = {}
        taken = set()
        for _, ti, index in sorted(candidates):
            if ti in taken or index in associated:
                continue
            track = self.tracks[ti]
            region = regions[index]
            if not self.stationary:
                elapsed = self.frame - track.frame
                track.velocity = tuple((new - old) / elapsed
                                       for new, old in zip(region.circle[:2], track.region.circle[:2]))
            track.region, track.frame = region, self.frame
            taken.add(ti)
            associated[index] = track

        for index, region in enumerate(regions):
            if index not in associated and index not in merged:
                track = Track(uuid4().hex, region, self.frame)
                self.tracks.append(track)
                associated[index] = track
        return list(associated.values())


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
