"""Local damage evidence for the experimental, standalone hazelnut camera."""
from decimal import Decimal

import numpy as np
from PIL import Image, ImageFilter

from ..vision.shell_hole import shell_hole

SIDE = 112
Y, X = np.ogrid[:SIDE, :SIDE]
CENTER = (Y - 55.5)**2 + (X - 55.5)**2 < 43**2
DIRECTIONS = tuple((np.sin(a), np.cos(a)) for a in np.arange(8)*np.pi/8)


def _shift(field, y, x):
    return np.roll(field, (round(y), round(x)), (0, 1))


def _oblique_hole(gray, allowed, cutoff):
    """A slanted opening can have a narrow dark core and a partly shadowed rim."""
    dark = (gray < cutoff) & allowed
    if not 5 <= dark.sum() <= .1 * dark.size:
        return None
    pixels = set(zip(*np.nonzero(dark)))
    for seed in sorted(pixels):
        if seed not in pixels:
            continue
        pixels.remove(seed)
        blob = [seed]
        for i,j in blob:
            for p in ((i-1,j), (i+1,j), (i,j-1), (i,j+1)):
                if p in pixels:
                    pixels.remove(p)
                    blob.append(p)
        if not 5 <= len(blob) <= 150:
            continue
        yy,xx = np.asarray(blob).T
        h,w = np.ptp(yy)+1, np.ptp(xx)+1
        if min(h,w)<2 or max(h,w)>4*min(h,w) or len(blob)<.42*w*h:
            continue
        level = np.median(gray[yy,xx])
        if level>18:
            continue
        cy,cx = yy.mean(),xx.mean()
        radius = max(h,w)*.72+1
        if radius >= min(cy,cx,SIDE-1-cy,SIDE-1-cx):
            continue
        ring = np.array([gray[round(cy+s*radius*y),round(cx+s*radius*x)]
                         for y,x in DIRECTIONS for s in (-1,1)])
        # A compact near-black cavity in shade can have a dim rim.
        shaded = (level <= 12 and np.median(ring) > 3 * level
                  and (ring > level+16).sum() >= 15 and min(h,w) >= 3)
        if shaded or ((ring > level+20).sum() >= 14 and np.median(ring) > level+42):
            return cx,cy
    return None


def local_damage(image, mask=None):
    """Find pits and sustained dark lines with illuminated material on both sides."""
    hole = shell_hole(image, mask)
    if hole is not None:
        return "hole", 1., hole
    sample = image.resize((SIDE, SIDE), Image.Resampling.BILINEAR)
    gray = np.asarray(sample.convert("L"), dtype=np.float32)
    r, g, b = np.asarray(sample, dtype=np.float32).transpose(2, 0, 1)
    shell = (r-g >= 10) & (r-b >= 24)
    allowed = CENTER
    if mask is not None:
        allowed = CENTER & (np.asarray(mask.resize(sample.size)) > 127)
    # Isolate the core again at lower exposure when it merges into a dark shadow.
    opening = _oblique_hole(gray, allowed, 26) or _oblique_hole(gray, allowed, 13)
    if opening is not None:
        x,y = opening
        return "oblique", .75, [float((x+.5)*image.width/SIDE), float((y+.5)*image.height/SIDE)]
    # Enforce support by brown shell near the candidate, not on the damaged pixels.
    support = Image.fromarray(shell.astype('uint8')*255).filter(ImageFilter.BoxBlur(6))
    # Brown wood grain can be dark but retains its red chroma.
    valid = allowed & (np.asarray(support) >= 85) & (gray < 80) & ((r-b < 20) | (gray < 25))
    if not valid.any():
        return None, 0., None
    best = np.zeros_like(gray)
    for dy, dx in DIRECTIONS:
        responses = []
        for width in (2, 4, 7):
            y, x = width*dy, width*dx
            flank = np.minimum(_shift(gray,y,x), _shift(gray,-y,-x))
            contrast = (np.minimum(flank,155) - gray)/(np.minimum(flank,155) + 25)
            # Natural base rims often have grey background on one side.
            brown = _shift(shell,y,x) & _shift(shell,-y,-x)
            responses.append(np.where(valid & brown, np.maximum(0,contrast), 0))
        valley = np.maximum.reduce(responses)
        line = sum(_shift(valley,k*dx,-k*dy) for k in range(-4,5))/9
        best = np.maximum(best, np.minimum(line, valley))
    y,x = np.unravel_index(best.argmax(), best.shape)
    point = [float((x+.5)*image.width/SIDE), float((y+.5)*image.height/SIDE)]
    return "line", float(best[y,x]), point


# Keep a margin above the maximum observed on normal development images.
REVIEW = .40
REJECT = .48


def strengthen(image, mask, threshold, score, points, log=None):
    """Promote only with independent local evidence. Never weaken a prior decision."""
    if score > threshold.tau + threshold.delta:
        return score, points
    kind, strength, point = local_damage(image, mask)
    if strength < REVIEW:
        return score, points
    if strength >= REJECT:
        floor = threshold.tau + threshold.delta + Decimal(str(.001 + strength - REJECT))
    else:
        floor = threshold.tau
    if floor <= score:
        return score, points
    if log is not None and kind in ("hole", "oblique"):
        log.update(frame=None, center=point)
    return floor, [point, *points[:3]]
