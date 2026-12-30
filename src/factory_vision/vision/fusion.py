"""Bounded, product-weighted fusion of local geometry and camera PatchCore."""
from decimal import Decimal
import numpy as np
from PIL import Image, ImageFilter

from ..domain import Category, UnscorableImage
from .hybrid import SIZE, _surface, _BOTTLE_RING, align_bottle
from .models import RegionScorer


def _spot(category, image, mask, peak):
    """Find an enclosed dark area within one patch of the camera maximum."""
    if category == Category.BOTTLE:
        sample, (left, top, sx) = align_bottle(image.convert("RGB"))
        sy = sx
        inside = _BOTTLE_RING
    else:
        sample = image.convert("RGB").resize((SIZE, SIZE))
        if mask is not None:
            mask = mask.convert("L").resize(sample.size, Image.Resampling.NEAREST)
        inside = _surface(category, sample, mask)
        left = top = 0
        sx, sy = image.width / SIZE, image.height / SIZE
    x, y = (peak[0]-left)/sx, (peak[1]-top)/sy
    rows, cols = np.ogrid[:SIZE, :SIZE]
    valid = inside & ((cols-x)**2 + (rows-y)**2 <= 12**2)
    yy, xx = np.nonzero(valid)
    if not len(xx):
        return 0, []
    # Smooth sensor noise. At least seven of eight flanks must be brighter.
    gray = np.asarray(sample.convert("L").filter(ImageFilter.GaussianBlur(1.5)), dtype=float)
    padded = np.pad(gray, 16, mode="edge")
    contrast = np.zeros(len(xx))
    for r in (6, 11, 16):
        d = round(r * .707)
        ring = np.stack([padded[yy+16+dy, xx+16+dx] for dx, dy in
                         ((r,0), (-r,0), (0,r), (0,-r), (d,d), (-d,d), (d,-d), (-d,-d))])
        contrast = np.maximum(contrast, np.partition(ring, 1, axis=0)[1] - gray[yy, xx])
    i = contrast.argmax()
    return contrast[i], [[float(left+sx*xx[i]), float(top+sy*yy[i])]]


# The two input bands can differ by orders of magnitude. A floor on scale
# keeps a very narrow validation band from dominating both branches.
def _evidence(score, band):
    scale = max(band.delta, band.tau * Decimal(".08"))
    z = (score - band.tau) / scale
    return z / (1 + abs(z))


WEIGHTS = {Category.BOTTLE: Decimal(".55"), Category.HAZELNUT: Decimal(".50"),
           Category.METAL_NUT: Decimal(".40")}
RECOVERABLE = {
    Category.HAZELNUT: {"ambiguous_shell_opening"},
    Category.METAL_NUT: {"ambiguous_metal_edge", "metal_bore_not_visible"},
}


def components(fracture, camera, category, image, mask, *, adaptive=False):
    """Station inputs have already passed category and acquisition checks."""
    try:
        h, hp = fracture.score_with_regions(category, image, mask)
    except UnscorableImage as exc:
        if str(exc) not in RECOVERABLE.get(category, ()):
            raise
        # A missing bore can also indicate a blank or badly blurred frame.
        gray = np.asarray(image.convert("L").resize((96, 96)), dtype=float)
        if np.ptp(gray) < 40 or (np.abs(np.diff(gray, axis=1)) > 12).mean() < .01:
            raise
        h, hp = None, []
    th = fracture.thresholds[category]
    if h is not None and h > th.tau + th.delta:
        return "fracture", h, hp, None, [], 0, []
    extra = {"with_median": True} if adaptive else {}
    c, cp, *context = camera.score_with_regions(category, image, mask, **extra)
    if h is None:
        return "camera", None, [], c, cp, 0, []
    contrast, spot = 0, []
    if cp and c > camera.thresholds[category].tau:
        contrast, spot = _spot(category, image, mask, cp[0])
    return ("both", h, hp, c, cp, contrast, spot, *context)


def combine(parts, th, tc, weight):
    mode, h, hp, c, cp, contrast, spot = parts
    if mode == "fracture":
        # Above the maximum blended score, preserving fracture ordering.
        return Decimal("2.2") + _evidence(h, th), hp
    if mode == "camera":
        return 1 + _evidence(c, tc), cp
    geometry = weight * _evidence(h, th)
    camera = (1 - weight) * _evidence(c, tc)
    bonus = Decimal(".10") * Decimal(str(min(1., max(0., (contrast - 32) / 24))))
    points = (spot if bonus else cp) if camera + bonus > geometry else hp
    return 1 + geometry + camera + bonus, points or hp or cp


def adaptive_score(parts, th, tc, weight, profile):
    """Discount broad appearance shifts, while keeping localized peaks."""
    if parts[0] != "both":
        return combine(parts, th, tc, weight)
    mode, h, hp, c, cp, contrast, spot, median = parts
    # Only correct the excess above healthy patch distances. A local
    # maximum on an otherwise typical surface gets no such correction.
    excess = max(Decimal(0), Decimal(str(median)) - Decimal(profile["background"]))
    correction = min(excess * Decimal(profile["gain"]), Decimal(profile["cap"]))
    corrected = c - correction
    shift = min(Decimal(1), correction / (tc.tau * Decimal(".15")))
    local = max(Decimal(0), _evidence(corrected, tc))
    dark = Decimal(str(np.clip((contrast - 32) / 24, 0., 1.)))
    # Trust geometry more on unfamiliar surfaces. Strong residual peaks
    # and enclosed dark marks restore the camera contribution.
    confidence = max(local, dark)
    weight += (1 - weight) * Decimal(".65") * shift * (1 - confidence)
    weight -= Decimal(".15") * confidence * weight
    return combine((mode, h, hp, corrected, cp, contrast, spot), th, tc, weight)


def guarded_score(category, parts, th, tc, profile, image, mask):
    """Keep local damage from being canceled by global appearance adjustment."""
    from .fusion_surface import surface, surface_evidence

    weight = WEIGHTS[category]
    adjusted, points = adaptive_score(parts, th, tc, weight, profile)
    if parts[0] != "both":
        return adjusted, points
    value, location = surface(category, image, mask)
    evidence = surface_evidence(category, value, profile["surface"])
    fixed, fixed_points = combine(parts[:7], th, tc, weight)
    tau, delta = Decimal(profile["tau"]), Decimal(profile["delta"])
    # Express the fixed score on the current decision band before interpolation.
    margin = (fixed - Decimal(profile["fixed_tau"])) / Decimal(profile["fixed_delta"])
    mapped = tau + delta * max(Decimal(-2), min(Decimal(2), margin))
    excess = Decimal(str(parts[7])) - Decimal(profile["background"])
    shift = max(Decimal(0), min(Decimal(1), excess / (tc.tau * Decimal(".12"))))
    share = Decimal(".40") if category == Category.HAZELNUT else Decimal(".20")
    if category == Category.METAL_NUT:
        # A broad mismatch is not safe to discount without a typical collar.
        if evidence is None or evidence >= 0:
            shift = Decimal(0)
        elif value is not None:
            reference, camera = (np.asarray(profile["surface"][k]["center"])
                                 for k in ("normal", "dev"))
            if np.linalg.norm(reference-value) <= np.linalg.norm(camera-value):
                shift = Decimal(0)
    mix = 1 - shift * (1-share)
    if mapped > adjusted:
        adjusted += mix * (mapped-adjusted)
        if mix >= Decimal(".5"):
            points = fixed_points
    # A strong fixed reject cannot become an automatic pass when the
    # face is uncertain or a surface pit approaches the reference limit.
    if margin > 1 and adjusted < tau - delta:
        if category == Category.METAL_NUT or (
                category == Category.HAZELNUT and evidence is not None and evidence > -.5):
            adjusted, points = tau, fixed_points
    if evidence is not None and evidence >= 0 and parts[3] > tc.tau:
        floor = tau + delta * Decimal(str(min(2., evidence)))
        if floor > adjusted:
            return floor, location or points
    return adjusted, points


class FusionModel(RegionScorer):
    hybrid = aligned_bottle = True

    def __init__(self, fracture, camera, *, balanced=False):
        from ..camera.fusion_calibration import settings_for
        self.fracture, self.camera = fracture, camera
        self.base = fracture.base
        self.identifier, self.thresholds, self.profiles = settings_for(fracture, camera, balanced)
        self.balanced = balanced
        if hasattr(fracture, "category_guard"):
            self.category_guard = fracture.category_guard

    def score_with_regions(self, category, image, mask=None):
        parts = components(self.fracture, self.camera, category, image, mask,
                           adaptive=not self.balanced)
        th, tc = self.fracture.thresholds[category], self.camera.thresholds[category]
        if self.balanced:
            return combine(parts, th, tc, Decimal(".5"))
        result = guarded_score(category, parts, th, tc, self.profiles[category.value], image, mask)
        if category != Category.HAZELNUT:
            return result
        band = self.shell_band or self.thresholds[category]
        if result[0] >= band.tau - band.delta:
            return result

        from .shell_hole import shell_hole
        # Only a strong opening can override an otherwise automatic PASS.
        # Never transfer coordinates between moving views.
        for frame, crop, foreground in ((None, image, mask), *self.shell_views):
            point = shell_hole(crop, foreground)
            if point is None:
                continue
            if frame is not None and hasattr(self, "category_guard"):
                try:
                    self.category_guard(category, crop)
                except UnscorableImage:
                    continue
            if self.shell_log is not None:
                self.shell_log.update(frame=frame, center=point)
            return band.tau + 2*band.delta + Decimal(".000001"), [point] if frame is None else []
        return result

    shell_views = ()
    shell_band = shell_log = None

    def for_shell(self, views, band, log=None):
        """Bind only this product's observations. The shared scorer stays immutable."""
        from copy import copy
        scoped = copy(self)
        scoped.shell_views, scoped.shell_band, scoped.shell_log = views, band, log
        return scoped
