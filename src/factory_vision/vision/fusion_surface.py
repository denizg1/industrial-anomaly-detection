"""Local shell defects and a rotation-invariant profile of the metal collar."""
import numpy as np
from PIL import Image, ImageFilter

from .bore import bore_interior
from .hybrid import SIZE
from ..domain import Category


def _collar(sample, mask):
    box = bore_interior(sample, mask if mask is not None else Image.new("L", sample.size, 255)).getbbox()
    if not box:
        return None, []
    left, top, right, bottom = box
    cx, cy = (left+right)/2, (top+bottom)/2
    rx, ry = (right-left)/2, (bottom-top)/2
    angles = np.arange(96) * (2*np.pi/96)
    radii = np.linspace(.85, 2.15, 27)[:, None]
    x = np.rint(cx + rx*radii*np.cos(angles)).astype(int)
    y = np.rint(cy + ry*radii*np.sin(angles)).astype(int)
    if x.min() < 0 or y.min() < 0 or x.max() >= SIZE or y.max() >= SIZE:
        return None, []
    gray = np.asarray(sample.convert("L"), dtype=float)
    profile = np.median(gray[y, x], axis=1)
    if np.ptp(profile) < 24:
        return None, []
    profile = (profile - profile.min()) / np.ptp(profile)
    return profile.tolist(), [[float(cx+rx*1.25*np.cos(a)), float(cy+ry*1.25*np.sin(a))]
                              for a in angles[::24]]


def _shell(sample, mask):
    # Measure enclosed pits anywhere on the shell, including low-saturation holes.
    rgb = np.asarray(sample, dtype=float)
    r, g, b = rgb.transpose(2, 0, 1)
    shell = (r-b > 22) & (r-g > 6)
    if mask is not None:
        shell &= np.asarray(mask) > 127
    gray = np.asarray(sample.convert("L").filter(ImageFilter.GaussianBlur(1.4)), dtype=float)
    best, point = 0., []
    for radius in (6, 12, 20, 30):
        # A warm shell on seven flanks rejects background and silhouette boundaries.
        core = gray[radius:-radius:2, radius:-radius:2]
        ring = []
        for a in np.arange(8) * (np.pi/4):
            x = radius + round(radius*np.cos(a))
            y = radius + round(radius*np.sin(a))
            region = np.s_[y:y+2*len(core):2, x:x+2*len(core):2]
            ring.append(np.where(shell[region], gray[region], 0.))
        flank = np.partition(ring, 1, axis=0)[1]
        response = (flank-core)/(flank+30)
        y, x = np.unravel_index(response.argmax(), core.shape)
        if response[y, x] > best:
            best = float(response[y, x])
            point = [[float(radius+2*x), float(radius+2*y)]]
    return best, point


def surface(category, image, mask):
    if category == Category.BOTTLE:
        return None, []
    sample = image.convert("RGB").resize((SIZE, SIZE))
    if mask is not None:
        mask = mask.convert("L").resize(sample.size, Image.Resampling.NEAREST)
    measure = _collar if category == Category.METAL_NUT else _shell
    value, points = measure(sample, mask)
    return value, [[x*image.width/SIZE, y*image.height/SIZE] for x,y in points]


def fit_surface(category, rows):
    """Estimate normal variation separately for reference and camera products."""
    if category == Category.BOTTLE:
        return {}
    bands = {}
    for source in ("normal", "dev"):
        values = np.array([r[-1] for r in rows if r[0] == source and r[-1] is not None])
        if len(values) < 5:
            raise ValueError("Insufficient surface references")
        band = bands[source] = {}
        if category == Category.METAL_NUT:
            center = np.median(values, axis=0)
            band["center"] = center.tolist()
            values = np.sqrt(np.mean((values-center)**2, axis=1))
        band["review"], band["reject"] = np.quantile(values, [.90, .98]).tolist()
    return bands


def surface_evidence(category, measurement, bands):
    """Return a continuous margin with 0 at REVIEW and 1 at REJECT."""
    if measurement is None:
        return None
    margins = []
    for band in bands.values():
        distance = measurement
        if category == Category.METAL_NUT:
            distance = np.sqrt(np.mean((np.asarray(measurement)-band["center"])**2))
        width = max(.02, band["reject"]-band["review"])
        margins.append(float((distance-band["review"])/width))
    return min(margins)
