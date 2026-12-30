"""Measure camera thresholds on the frozen normal validation split only."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from ..domain import Category, UnscorableImage
from ..vision.camera_scene import scene_variant
from ..vision.hybrid import HybridModel
from ..vision.models import load_model
from ..vision.train import normal_split, read_training_image, validation_threshold
from .photo import prepare_photo


def isolated_frame(image, category):
    return prepare_photo(image, category).frame


def measure(root, manifest, models, *, scene=None):
    root = root.resolve()
    raw = manifest.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    rows = json.loads(raw)["records"]
    results = {m.identifier: {} for m in models}
    for model in models:
        if getattr(model, "base", model).manifest_sha256 != digest:
            raise ValueError("Model and validation manifest do not match")
    for category in Category:
        _, validation = normal_split(rows, category)
        for model in models:
            results[model.identifier][category.value] = []
        for row in validation:
            image = read_training_image(root, row)
            if scene:
                image = scene_variant(image, scene)
            frame = isolated_frame(image, category)
            for model in models:
                pair = []
                for filtered in (False, True):
                    if filtered and frame is None:
                        pair.append(None)
                        continue
                    use_crop = filtered or (getattr(model, "aligned_bottle", False)
                                            and category == Category.BOTTLE and frame is not None)
                    sample = frame.crop if use_crop else image
                    try:
                        score = model.score_with_regions(category, sample, frame.mask if filtered else None)[0]
                        pair.append(float(score))
                    except UnscorableImage:
                        pair.append(None)
                results[model.identifier][category.value].append(pair)
        print(category.value, len(validation), flush=True)
    return {"manifest_sha256": digest, "scores": results}


def fit_profiles(result, scene, hybrid):
    """Calibrate each mode independently. Never treat a missing score as zero."""
    if result["manifest_sha256"] != scene["manifest_sha256"]:
        raise ValueError("Camera scene and validation splits differ")
    profiles = {}
    for identifier, groups in result["scores"].items():
        modes = profiles[identifier] = {}
        for index, mode in enumerate(("raw", "filtered")):
            settings = modes[mode] = {}
            for name, pairs in groups.items():
                scores = [pair[index] for pair in pairs]
                if identifier in scene["scores"]:
                    variants = scene["scores"][identifier][name]
                    if len(variants) != len(scores):
                        raise ValueError("Incomplete scene validation")
                    # One vote per source image, as in camera PatchCore training.
                    scores = [max((v for v in (score, variant[index]) if v is not None), default=None)
                              for score, variant in zip(scores, variants)]
                valid = [score for score in scores if score is not None]
                if len(valid) < max(20, .8 * len(scores)):
                    raise ValueError(f"Insufficient normal scores for {identifier}/{name}/{mode}")
                tau, delta = validation_threshold(valid)
                if identifier == hybrid.identifier:
                    # Cap automatic acceptance at the prior boundary. Keep a
                    # margin above P95 and cover every scorable validation normal.
                    prior = hybrid.thresholds[Category(name)]
                    q90 = float(np.quantile(valid, .90, method="higher"))
                    lower = min(q90, float(prior.tau - prior.delta))
                    upper = max(max(valid), tau + float(prior.delta))
                    tau, delta = (lower + upper) / 2, (upper - lower) / 2
                settings[name] = {"tau": format(tau, ".9f"), "delta": format(delta, ".9f"),
                                  "scored": len(valid), "total": len(scores)}
    return {"manifest_sha256": result["manifest_sha256"], "models": profiles}


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    root = Path("data/mvtec_ad")
    manifest = Path("results/mvtec_ad_split.json")
    camera = load_model("models/patchcore_camera_bottle_palette.npz")
    original = load_model("models/patchcore.npz")
    hybrid = HybridModel(camera)
    result = measure(root, manifest, [hybrid, camera, original])
    scene = measure(root, manifest, [camera], scene="held_out")
    settings = fit_profiles(result, scene, hybrid)
    Path("results/camera_profile_scores.json").write_text(json.dumps(result, allow_nan=False))
    Path("results/camera_profile_scene.json").write_text(json.dumps(scene, allow_nan=False))
    Path(__file__).with_name("camera_thresholds.json").write_text(
        json.dumps(settings, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
