"""Standalone camera profile. Keep the original PatchCore instance for Fusion."""
import hashlib
from copy import copy
from decimal import Decimal
from math import isqrt
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from ..domain import Category, CategoryThreshold, UnscorableImage
from ..vision.models import RegionScorer
from ..vision.patchcore_model import PatchCoreBank

NUT = Category.HAZELNUT
ARTIFACT = Path("models/fv_camera_shell_v1.npz")


def shell_mask(image, supplied=None):
    """Use chroma only for the outline. Fill enclosed dark or pale damage."""
    from PIL import ImageDraw, ImageOps
    small = image.resize((128, 128), Image.Resampling.BILINEAR)
    r, g, b = np.asarray(small, dtype=np.int16).transpose(2, 0, 1)
    warm = (r-g >= 10) & (r-b >= 24)
    if supplied is not None:
        warm &= np.asarray(supplied.resize(small.size)) > 127
    outline = Image.fromarray(warm.astype('uint8') * 255)
    outline = outline.filter(ImageFilter.MaxFilter(7)).filter(ImageFilter.MinFilter(7))
    padded = ImageOps.expand(outline, 1)
    ImageDraw.floodfill(padded, (0, 0), 128)
    inside = np.asarray(padded)[1:-1, 1:-1] != 128
    if not .12 <= inside.mean() <= .94 or inside[48:80, 48:80].mean() < .5:
        return supplied
    return Image.fromarray(inside.astype('uint8') * 255).resize(image.size)


def regional(distances, valid):
    """Blend peak and adjacent evidence, discount diffuse appearance shift."""
    n = isqrt(len(distances))
    grid = distances.reshape(n, n)
    mask = valid.reshape(n, n)
    sums = np.pad(grid * mask, 1)
    counts = np.pad(mask.astype(float), 1)
    def total(a):
        return sum(a[i:i+n, j:j+n] for i in range(3) for j in range(3))
    local = total(sums) / np.maximum(1, total(counts))
    typical = float(np.median(distances[valid]))
    shift = .75 * np.clip(typical - 1.6, 0, .70)
    scores = .7 * grid + .3 * local - shift
    return np.where(mask, scores, -np.inf), typical


class ShellCamera(RegionScorer):
    recover_shell = True
    balanced = False
    shell_views = ()
    shell_band = shell_log = None

    def for_shell(self, views, band, log=None):
        scoped = copy(self)
        scoped.shell_views, scoped.shell_band, scoped.shell_log = tuple(views), band, log
        return scoped

    def __init__(self, prior, bank, threshold, version):
        self.prior = prior
        self.bank = bank
        self.thresholds = {**prior.thresholds, NUT: threshold}
        self.identifier = f"shell-local4-{version}-{prior.identifier}"
        self.manifest_sha256 = prior.manifest_sha256
        if hasattr(prior, "category_guard"):
            self.category_guard = prior.category_guard

    def score_with_regions(self, category, image, mask=None, *, with_median=False):
        if category != NUT:
            return self.prior.score_with_regions(category, image, mask, with_median=with_median)
        from .shell_damage import strengthen

        original = image
        outline = shell_mask(image, mask)
        if mask is not None:
            blurred = image.filter(ImageFilter.GaussianBlur(min(image.size)/45))
            image = Image.composite(image, blurred, outline)
        patches = self.prior.extractor.patches([image])[0]
        n = isqrt(len(patches))
        valid = (np.ones(len(patches), dtype=bool) if outline is None else
                 self.prior._foreground_patches(outline, n, shell_only=True))
        distances = np.sqrt(np.maximum(0, self.bank.nearest_squared(patches)))
        grid, median = regional(distances, valid)
        score = float(grid.max())
        xs, ys = self.prior._patch_center_axes(image.size, n)
        points = []
        for _ in range(4):
            i, j = divmod(int(grid.argmax()), n)
            if grid[i,j] < .9 * score:
                break
            points.append([float(xs[j]), float(ys[i])])
            grid[max(0,i-2):i+3, max(0,j-2):j+3] = -np.inf
        band = self.shell_band or self.thresholds[NUT]
        result, points = strengthen(original, mask, band, Decimal(str(score)), points, self.shell_log)
        if self.shell_views and result < band.tau - band.delta:
            from ..vision.shell_hole import shell_hole

            for frame, crop, foreground in self.shell_views:
                point = shell_hole(crop, foreground)
                if point is None:
                    continue
                if hasattr(self, "category_guard"):
                    try:
                        self.category_guard(NUT, crop)
                    except UnscorableImage:
                        continue
                if self.shell_log is not None:
                    self.shell_log.update(frame=frame, center=point)
                # Coordinates on a different frame cannot be drawn on this one.
                result, points = band.tau + 2*band.delta + Decimal(".000001"), []
                break
        return (result, points, *((median,) if with_median else ()))


def camera_only(pair, path=ARTIFACT):
    if not path.exists() or not hasattr(pair[0], "banks"):
        return pair
    with np.load(path, allow_pickle=False) as data:
        if list(data["profiles"]) != [m.identifier for m in pair]:
            return pair
        bank = PatchCoreBank(np.vstack([pair[0].banks[NUT].vectors, data["extra"]]))
        version = hashlib.sha256(path.read_bytes()).hexdigest()[:10]
        return tuple(ShellCamera(m, bank, CategoryThreshold(Decimal(t), Decimal(d)), version)
                     for m, (t,d) in zip(pair, data["limits"].tolist()))


def isolated_shell(image, photo):
    """Recover only a centered, complete single shell, never a group or clipped nut."""
    if photo.issue not in ("frame_not_isolated", "frame_no_product"):
        return photo
    from .photo import Photo
    from .frame_selection import Candidate
    from PIL import ImageDraw, ImageOps
    if min(image.size) < .8 * max(image.size):
        return photo
    # Reject competing components before attempting to merge fragmented detections.
    r,g,b = np.asarray(image.resize((96,96)), dtype=np.int16).transpose(2,0,1)
    seed = Image.fromarray(((r-g >= 18) & (r-b >= 35)).astype('uint8')*255)
    seed = seed.filter(ImageFilter.MedianFilter(5))
    points = np.argwhere(np.asarray(seed))
    if not len(points):
        return photo
    y,x = points[np.argmin(((points-48)**2).sum(axis=1))]
    ImageDraw.floodfill(seed,(int(x),int(y)),128)
    if (np.asarray(seed)==255).mean() > .02:
        return photo
    core = Image.fromarray((np.asarray(seed)==128).astype('uint8')*255)
    padded = ImageOps.expand(core,1)
    ImageDraw.floodfill(padded,(0,0),128)
    a = np.asarray(padded)[1:-1,1:-1] != 128
    if np.any(a[[0,-1],:]) or np.any(a[:,[0,-1]]) or not .20 <= a.mean() <= .77:
        return photo
    y,x = np.nonzero(a)
    if max(abs(x.mean()-48), abs(y.mean()-48)) > 10 or len(y) < .60 * (np.ptp(y)+1)*(np.ptp(x)+1):
        return photo
    mask = Image.fromarray(a.astype('uint8')*255).resize(image.size)
    box = (0,0,*image.size)
    return Photo(1, None, box, Candidate(image,mask,0,0,0,0))
