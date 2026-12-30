"""Fit Fusion on MVTec validation normals and disjoint camera development crops."""
import hashlib
import json
from decimal import Decimal
from importlib.resources import files
from pathlib import Path

from ..domain import Category, CategoryThreshold, UnscorableImage


def settings_for(fracture, camera, balanced):
    data = json.loads(files(__package__).joinpath("fusion_thresholds.json").read_text())
    key = f"{fracture.identifier}|{camera.identifier}"
    if data["manifest"] != fracture.base.manifest_sha256 or key not in data["pairs"]:
        raise ValueError("Fusion calibration does not match camera profiles")
    variant = "balanced" if balanced else "guarded"
    entry = data["pairs"][key][variant]
    tag = hashlib.sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest()[:10]
    thresholds = {Category(k): CategoryThreshold(Decimal(v["tau"]), Decimal(v["delta"]))
                  for k, v in entry.items()}
    return f"fv-fusion-v2-{variant}-{tag}-{fracture.identifier}-{camera.identifier}", thresholds, entry


def fit_group(rows, category, hybrid, camera):
    import numpy as np
    from ..vision.fusion import WEIGHTS, adaptive_score
    th, tc = hybrid.thresholds[category], camera.thresholds[category]
    groups = {}
    for source in ("normal", "dev"):
        samples = [r[1:] for r in rows if r[0] == source and r[1] == "both"]
        if len(samples) < (20 if source == "normal" else 5):
            raise ValueError(f"Insufficient {category} {source} crops")
        groups[source] = samples
    normal, dev = groups.values()
    def quantile(values, q):
        return float(np.quantile(values, q, method="higher"))
    def midpoint(rows, index):
        return float(np.median([float(r[index]) for r in rows]))
    shift = midpoint(dev, 7) - midpoint(normal, 7)
    gain = (midpoint(dev, 3) - midpoint(normal, 3)) / max(.05, shift)
    gain = float(np.clip(gain, 0., 1.5))
    background = quantile([r[7] for r in normal], .95)
    cap = min(float(tc.tau)*.85, gain*max(0., quantile([r[7] for r in dev], .95)-background))
    profile = dict(background=str(background), gain=str(gain), cap=str(cap),
                   hybrid_weight=str(WEIGHTS[category]), validation=len(normal), camera=len(dev))
    def scores(group):
        values = []
        for row in group:
            mode, h, hp, c, cp, contrast, spot, median = row
            parts = (mode, Decimal(h), hp, Decimal(c), cp, float(contrast), spot, median)
            values.append(float(adaptive_score(parts, th, tc, WEIGHTS[category], profile)[0]))
        return values
    ref, field = scores(normal), scores(dev)
    # Separate quantiles prevent the larger validation set drowning out the camera sample.
    lower = max(quantile(ref, .95), min(quantile(ref, .95) + .10, float(np.quantile(field, .80))))
    upper = max(max(ref), min(max(ref) + .10, float(np.quantile(field, .95))), lower+.02) + .000001
    profile.update(tau=f"{(lower+upper)/2:.9f}", delta=f"{(upper-lower)/2:.9f}")
    return profile


def fit(records=None):
    from ..vision.models import load_model
    from ..vision.hybrid import HybridModel
    from .profile_thresholds import bind_profiles
    base = load_model(Path("models/patchcore_camera_bottle_palette.npz"))
    cal = json.loads(files(__package__).joinpath("camera_thresholds.json").read_text())
    data = json.loads(files(__package__).joinpath("fusion_thresholds.json").read_text())
    if data["manifest"] != base.manifest_sha256:
        raise ValueError("Manifest mismatch")
    if records is None:
        records = collect(base, cal)
    for h, c in zip(bind_profiles(HybridModel(base), cal), bind_profiles(base, cal)):
        key = f"{h.identifier}|{c.identifier}"
        entry = data["pairs"][key]
        from ..vision.fusion_surface import fit_surface
        guarded = entry["guarded"] = {}
        for cat in Category:
            rows = records[key][cat.value]
            profile = fit_group([row[:9] for row in rows], cat, h, c)
            fixed = entry["weighted"][cat.value]
            profile.update(surface=fit_surface(cat, rows), fixed_tau=fixed["tau"],
                           fixed_delta=fixed["delta"])
            guarded[cat.value] = profile
    return data


def camera_samples(dev, category, filtered):
    from PIL import Image
    for row in dev:
        if row["cat"] != category.value or (filtered and "mask" not in row):
            continue
        folder = Path("results/captures") / row["pid"]

        def checked(name, digest):
            path = folder / name
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Changed development image {path}")
            return Image.open(path)

        sample = checked("frame.png", row["sha"]).convert("RGB").crop(row["box"])
        mask = checked("selected-mask.png", row["mask"]).convert("L") if filtered else None
        yield "dev", sample, mask


def collect(base, cal):
    import torch
    from ..vision.train import normal_split, read_training_image
    from ..vision.fusion import components
    from ..vision.fusion_surface import surface
    from ..vision.hybrid import HybridModel
    from .photo import prepare_photo
    from .profile_thresholds import bind_profiles

    root = Path("data/mvtec_ad").resolve()
    manifest = Path("results/mvtec_ad_split.json").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != base.manifest_sha256:
        raise ValueError("Manifest mismatch")
    rows = json.loads(manifest)["records"]
    dev = json.loads(Path("configs/fusion_development.json").read_text())

    def samples(cat, filtered):
        for row in normal_split(rows, cat)[1]:
            image = read_training_image(root, row)
            frame = prepare_photo(image, cat).frame
            if filtered and not frame:
                continue
            sample = frame.crop if frame and (filtered or cat == Category.BOTTLE) else image
            yield "normal", sample, frame.mask if filtered else None
        yield from camera_samples(dev, cat, filtered)

    result = {}
    pairs = zip(bind_profiles(HybridModel(base), cal), bind_profiles(base, cal))
    with torch.inference_mode():
        for i, (hybrid, camera) in enumerate(pairs):
            entry = result[f"{hybrid.identifier}|{camera.identifier}"] = {}
            for category in Category:
                group = entry[category.value] = []
                for source, image, mask in samples(category, i):
                    try:
                        parts = components(hybrid, camera, category, image, mask, adaptive=True)
                    except UnscorableImage as exc:
                        parts = ("error", str(exc))
                    value, _ = surface(category, image, mask)
                    group.append([source, *parts, value])
    return result


if __name__ == "__main__":
    import torch
    torch.set_num_threads(4)
    Path(__file__).with_name("fusion_thresholds.json").write_text(
        json.dumps(fit(), indent=2, allow_nan=False) + "\n")
