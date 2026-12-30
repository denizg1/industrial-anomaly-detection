"""Conservative, scale-normalized check for a small enclosed shell opening."""
import numpy as np
from PIL import Image

_ANGLE = np.arange(24) * np.pi / 12
_DX, _DY = np.cos(_ANGLE), np.sin(_ANGLE)


def shell_hole(image, mask=None):
    size = (224, 224)
    gray = np.asarray(image.resize(size).convert("L"))
    dark = gray < 32
    if mask is not None:
        inside = np.asarray(mask.convert("L").resize(size, Image.Resampling.NEAREST)) >= 128
        dark &= inside
    # A severely underexposed crop cannot provide reliable local evidence.
    if not 30 <= dark.sum() <= dark.size // 5:
        return None
    yy, xx = np.nonzero(dark)
    pending = set(zip(xx.tolist(), yy.tolist()))
    while pending:
        blob = [pending.pop()]
        for x, y in blob:
            for p in ((x-1, y), (x+1, y), (x, y-1), (x, y+1)):
                if p in pending:
                    pending.remove(p)
                    blob.append(p)
        if not 30 <= len(blob) <= 460:
            continue
        x, y = np.asarray(blob).T
        w, h = np.ptp(x)+1, np.ptp(y)+1
        if min(w, h) < 5 or min(w, h) < .52*max(w, h) or len(blob) < .54*w*h:
            continue
        cx, cy = x.mean(), y.mean()
        if (cx-112)**2 + (cy-112)**2 > 84**2:
            continue
        core = float(np.median(gray[y, x]))
        if core > 19:
            continue
        radius = 1.75 * np.sqrt(len(blob)/np.pi)
        ring = (np.rint(cy + radius*_DY).astype(int), np.rint(cx + radius*_DX).astype(int))
        if mask is not None and not inside[ring].all():
            continue
        rim = gray[ring]
        if np.count_nonzero(rim > core+34) >= 21 and np.median(rim) > core+54:
            return [float(cx*image.width/224), float(cy*image.height/224)]
    return None
