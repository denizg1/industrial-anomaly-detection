"""Train isolated camera profiles. No test images are used to fit the banks or thresholds."""
import hashlib
import json
from copy import copy
from pathlib import Path

import numpy as np

from ..domain import Category, UnscorableImage
from ..vision.models import load_model
from ..vision.train import normal_split, read_training_image, validation_threshold
from .fusion_calibration import camera_samples
from .multiscale import (MODES, SIZES, Memory, artifact, combine, extractor_for,
                         features_for, layers, maps)
from .photo import prepare_photo
from .profile_thresholds import bind_profiles


def sample_bank(extractor, images, count, rng):
    blocks = []
    for image, n in zip(images, np.array_split(np.arange(count), len(images))):
        f = layers(extractor, image)
        indices = rng.choice(len(f[0]), len(n), replace=False)
        blocks.append(np.hstack([part[indices] for part in f]))
    return np.vstack(blocks)


def calibrate(measurements):
    # Normalize each feature layer by its normal-validation P95 peak before pooling.
    result = {}
    for mode in MODES:
        peaks = np.stack([row[mode].max(axis=1) for row in measurements])
        scale = np.maximum(np.quantile(peaks, .95, axis=0, method='higher'), 1e-8)
        scores = [float(combine(row[mode], scale).max()) for row in measurements]
        tau, delta = validation_threshold(scores)
        result[mode] = dict(scale=scale.tolist(), tau=f'{tau:.9f}', delta=f'{delta:.9f}',
                            count=len(scores))
    return result


def fit(size):
    root = Path('data/mvtec_ad').resolve()
    raw = Path('results/mvtec_ad_split.json').read_bytes()
    dev = json.loads(Path('configs/fusion_development.json').read_text())
    model = load_model('models/patchcore_camera_bottle_palette.npz')
    pair = bind_profiles(model, json.loads(Path(__file__).with_name('camera_thresholds.json').read_text()))
    if hashlib.sha256(raw).hexdigest() != model.manifest_sha256:
        raise ValueError('MVTec manifest changed')
    geom = copy(model)
    geom.extractor = extractor_for(model, size)
    info = dict(profiles=[p.identifier for p in pair], manifest=model.manifest_sha256,
                size=size, raw={}, filtered={}, development=dev)
    arrays = {}
    rng = np.random.default_rng(42)
    for cat in Category:
        train, val = normal_split(json.loads(raw)['records'], cat)
        real = [im for _, im, _ in camera_samples(dev, cat, False)]
        if len(real) < 5:
            raise ValueError('Insufficient development images')
        # Disjoint additional MVTec normals control for memory size.
        rng.shuffle(train)
        def load(rows):
            return [read_training_image(root, row) for row in rows]
        parts = {}
        for name, pics, count in [('common', load(train[:96]), 1536),
                                  ('control', load(train[96:96+len(real)]), 512),
                                  ('camera', real, 512)]:
            bank = sample_bank(geom.extractor, pics, count, rng)
            arrays[cat.value+'_'+name] = bank
            parts[name] = Memory(bank)
        observations = {'raw': [], 'filtered': []}
        for row in val:
            image = read_training_image(root, row)
            frame = prepare_photo(image, cat).frame
            for key in observations:
                if key == 'filtered' and frame is None:
                    continue
                sample = (image, None) if key == 'raw' else (frame.crop, frame.mask)
                try:
                    f, _ = features_for(geom, cat, *sample)
                except UnscorableImage:
                    continue
                observations[key].append(dict(maps(parts, f, MODES)))
        for key, obs in observations.items():
            if len(obs) < .8 * len(val):
                raise ValueError('Insufficient validation coverage')
            info[key][cat.value] = calibrate(obs)
        print(size, cat.value, len(real), [len(v) for v in observations.values()], flush=True)
    target = artifact(size)
    tmp = target.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, metadata=json.dumps(info), **arrays)
    tmp.replace(target)


if __name__ == '__main__':
    import sys
    for size in (map(int, sys.argv[1:]) if sys.argv[1:] else SIZES):
        fit(size)
