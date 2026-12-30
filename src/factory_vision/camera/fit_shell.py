"""Build the optional FV Camera extension from training and normal validation only."""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from .profile_thresholds import bind_profiles
from .shell_camera import ARTIFACT, NUT, ShellCamera, PatchCoreBank, shell_mask
from ..vision.models import load_model
from ..vision.train import normal_split, read_training_image, validation_threshold
from ..vision.camera_scene import lighting_variant, LIGHTING_CONDITIONS


def scene(image, index):
    rng = np.random.default_rng(index)
    im = image.resize((224, 224), Image.Resampling.LANCZOS)
    mask = shell_mask(im)
    if mask is None:
        return im
    canvas = np.zeros((224,224,3)) + rng.uniform(65,215) + np.array([8,0,-8])
    for size, strength in ((224,12), (32,12), (6,16)):
        noise = rng.normal(0, strength, (size,size)).astype('float32')
        canvas += np.asarray(Image.fromarray(noise).resize(im.size))[:,:,None]
    bg = Image.fromarray(np.clip(canvas,0,255).astype('uint8'))
    im = Image.composite(im,bg,mask)
    return lighting_variant(im,*list(LIGHTING_CONDITIONS.values())[index%3],angle=index)


def fit():
    from .photo import prepare_photo
    base = load_model("models/patchcore_camera_bottle_palette.npz")
    pair = bind_profiles(base, json.loads(Path(__file__).with_name("camera_thresholds.json").read_text()))
    manifest = Path("results/mvtec_ad_split.json").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != base.manifest_sha256:
        raise ValueError("Wrong validation manifest")
    train, val = normal_split(json.loads(manifest)["records"], NUT)
    root = Path("data/mvtec_ad").resolve()
    rng = np.random.default_rng(42)
    blocks = []
    for i,row in enumerate(train[::3]):
        im = scene(read_training_image(root,row),i)
        p = base.extractor.patches([im])[0]
        blocks.append(p[rng.choice(len(p),24,replace=False)])
    extra = np.vstack(blocks)
    bank = PatchCoreBank(np.vstack([base.banks[NUT].vectors, extra]))
    model = ShellCamera(pair[0],bank,pair[0].thresholds[NUT],"dev")
    scores = [[],[]]
    for row in val:
        original = read_training_image(root,row)
        scores[0].append(float(model.score(NUT,original)))
        frame = prepare_photo(original,NUT).frame
        if frame:
            scores[1].append(float(model.score_foreground(NUT,frame.crop,frame.mask)))
    if min(map(len,scores)) < .8*len(val):
        raise ValueError("Insufficient validation coverage")
    limits = [[format(x,'.9f') for x in validation_threshold(s)] for s in scores]
    print(len(blocks),len(extra),list(map(len,scores)),limits)
    tmp = ARTIFACT.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,extra=extra,profiles=[m.identifier for m in pair],limits=limits)
    tmp.replace(ARTIFACT)


if __name__ == "__main__":
    fit()
