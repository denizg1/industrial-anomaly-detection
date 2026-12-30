"""Experimental standalone PatchCore with separate real and MVTec memories."""
import hashlib
import json
from copy import copy
from decimal import Decimal
from pathlib import Path

import numpy as np
from PIL import ImageEnhance

from ..domain import Category, CategoryThreshold, UnscorableImage
from ..vision.models import RegionScorer
from ..vision.patchcore_model import PatchCoreBank

SIZES = (224, 384)
MODES = ('joint', 'joint_camera', 'multi', 'multi_camera')


def artifact(size):
    return Path(f'models/fv_camera_v2_{size}.npz')


def extractor_for(base, size):
    if size not in SIZES:
        raise ValueError('Unsupported camera resolution')
    extractor = copy(base.extractor)
    extractor.preprocess = copy(extractor.preprocess)
    extractor.preprocess.crop_size = [size]
    extractor.preprocess.resize_size = [round(size * 256 / 224)]
    return extractor


def layers(extractor, image):
    """Pool the three residual stages onto the layer-2 grid in one forward pass."""
    torch = extractor.torch
    nn = torch.nn.functional
    net = extractor.backbone
    with torch.inference_mode():
        if extractor.saturation is not None:
            image = ImageEnhance.Color(image).enhance(extractor.saturation)
        x = extractor.preprocess(image).unsqueeze(0)
        first = net.layer1(net.maxpool(net.relu(net.bn1(net.conv1(x)))))
        second = net.layer2(first)
        third = net.layer3(second)
        aligned = (nn.avg_pool2d(first, 6, stride=2, padding=2),
                   nn.avg_pool2d(second, 3, stride=1, padding=1),
                   nn.interpolate(nn.avg_pool2d(third, 3, stride=1, padding=1),
                                  size=second.shape[-2:], mode='bilinear', align_corners=False))
        return tuple(t[0].flatten(1).T.contiguous().numpy() for t in aligned)


class Memory:
    def __init__(self, vectors):
        self.banks = [PatchCoreBank(v) for v in np.split(vectors, [64, 192], axis=1)]
        self.joint = PatchCoreBank(vectors[:, 64:])

    def distances(self, features, multi):
        if multi:
            squared = np.stack([b.nearest_squared(f) for b, f in zip(self.banks, features)])
        else:
            squared = self.joint.nearest_squared(np.hstack(features[1:]))[None, :]
        return np.sqrt(np.maximum(squared, 0))


def maps(memories, features, modes):
    for multi in (False, True):
        plain, camera = MODES[2*multi:2*multi+2]
        if plain not in modes and camera not in modes:
            continue
        common = memories['common'].distances(features, multi)
        for mode, source in ((plain, 'control'), (camera, 'camera')):
            if mode in modes:
                yield mode, np.minimum(common, memories[source].distances(features, multi))


def features_for(model, category, image, mask):
    features = layers(model.extractor, image)
    side = model.extractor.preprocess.crop_size[0] // 8
    if mask is None:
        return features, np.arange(side**2)
    from ..vision.bore import bore_interior
    bore = bore_interior(image, mask) if category == Category.METAL_NUT else None
    try:
        keep = model._foreground_patches(mask, side, shell_only=category == Category.HAZELNUT, bore=bore)
    except ValueError as exc:
        raise UnscorableImage('empty_foreground') from exc
    return tuple(f[keep] for f in features), np.flatnonzero(keep)


def combine(distances, scales):
    return (distances / np.asarray(scales)[:, None]).mean(axis=0)


class MultiCamera(RegionScorer):
    recover_shell = True

    def __init__(self, prior, memories, settings, tag, size, mode):
        self.geometry = copy(prior)
        self.geometry.extractor = extractor_for(prior, size)
        self.memories = memories
        self.mode = mode
        self.identifier = f'fv-camera-v2-{size}-{mode}-{tag}-{prior.identifier}'
        self.manifest_sha256 = prior.manifest_sha256
        if hasattr(prior, 'category_guard'):
            self.category_guard = prior.category_guard
        self.settings = settings
        self.thresholds = {}
        for cat in Category:
            t = settings[cat.value][mode]
            self.thresholds[cat] = CategoryThreshold(Decimal(t['tau']), Decimal(t['delta']))

    def evaluate(self, category, image, mask=None, modes=MODES):
        features, indices = features_for(self.geometry, category, image, mask)
        side = self.geometry.extractor.preprocess.crop_size[0] // 8
        xs, ys = self.geometry._patch_center_axes(image.size, side)
        result = {}
        for mode, dist in maps(self.memories[category], features, modes):
            response = combine(dist, self.settings[category.value][mode]['scale'])
            peak = float(response.max())
            grid = np.full(side**2, -np.inf)
            grid[indices] = response
            grid = grid.reshape(side, side)
            points = []
            for _ in range(4):
                y, x = divmod(int(grid.argmax()), side)
                if grid[y,x] < .9 * peak:
                    break
                points.append([float(xs[x]), float(ys[y])])
                grid[max(0,y-2):y+3, max(0,x-2):x+3] = -np.inf
            result[mode] = Decimal(str(peak)), points
        return result

    def score_with_regions(self, category, image, mask=None):
        return self.evaluate(category, image, mask, (self.mode,))[self.mode]


def load_pair(pair, size, mode='multi_camera'):
    path = artifact(size)
    with np.load(path, allow_pickle=False) as data:
        info = json.loads(data['metadata'].item())
        if (info['profiles'] != [p.identifier for p in pair] or info['size'] != size
                or info['manifest'] != pair[0].manifest_sha256 or mode not in MODES):
            raise ValueError('Incompatible FV Camera V2 calibration')
        memories = {c: {k: Memory(data[c.value+'_'+k]) for k in ('common','camera','control')}
                    for c in Category}
    tag = hashlib.sha256(path.read_bytes()).hexdigest()[:10]
    return tuple(MultiCamera(p, memories, info[key], tag, size, mode)
                 for p,key in zip(pair, ('raw','filtered')))
