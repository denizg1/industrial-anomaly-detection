"""Train and select a Metal Nut upgrade without opening the original test set."""

import argparse
import hashlib
import json
import tempfile
from dataclasses import replace
from io import BytesIO
from pathlib import Path, PurePosixPath
from typing import NamedTuple

import numpy as np
from PIL import Image, ImageDraw

from ..domain import Category
from .baseline import Baseline
from .metal_nut import SIZE, fit, locate


SEED = 1783
CATEGORY = Category.METAL_NUT
VARIANTS = ("profile", "texture", "hybrid", "shape_texture")
DEFECTS = ("scratch", "discoloration", "edge_notch")


class Scores(NamedTuple):
    label: str
    name: str
    profile: float
    texture: float
    baseline: float


def _manifest_split(manifest: dict) -> dict:
    partitions = {"train": [], "validation": []}
    for row in manifest["records"]:
        if row["category"] != CATEGORY.value or row["partition"] not in partitions:
            continue
        if (
            row["original_split"] != "train" or row["ground_truth"] != "normal"
            or PurePosixPath(row["image_path"]).parts[:3] != (CATEGORY.value, "train", "good")
        ):
            raise ValueError("Metal Nut development requires frozen original training normals.")
        partitions[row["partition"]].append(row)
    train = sorted(partitions["train"], key=lambda row: row["image_path"])
    training_hashes = {row["rgb_sha256"] for row in train}
    groups = {}
    for row in sorted(partitions["validation"], key=lambda row: row["image_path"]):
        groups.setdefault(row["rgb_sha256"], []).append(row)
    if not train or len(groups) < 12 or training_hashes & groups.keys():
        raise ValueError("Need a nonempty training set and at least 12 disjoint validation groups.")
    order = sorted(groups, key=lambda digest: hashlib.sha256(f"{SEED}:{digest}".encode()).digest())
    half = len(order) // 2
    quarter = len(order) // 4
    return {
        "train": train,
        "calibration": [row for digest in order[:half] for row in groups[digest]],
        "selection": [row for digest in order[half:half + quarter] for row in groups[digest]],
        "synthetic_holdout": [row for digest in order[half + quarter:] for row in groups[digest]],
    }


def _read(root: Path, row: dict) -> Image.Image:
    path = (root / row["image_path"]).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Image outside the dataset: {row['image_path']}")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != row["sha256"]:
        raise ValueError(f"Image differs from the frozen manifest: {row['image_path']}")
    with Image.open(BytesIO(data)) as image:
        return image.convert("RGB")


def _synthetic(image: Image.Image, path: str, role: str):
    raster, cx, cy, radius = locate(image)
    scale_x, scale_y = image.width / SIZE, image.height / SIZE
    seed = int.from_bytes(hashlib.sha256(f"{SEED}:{role}:{path}".encode()).digest()[:8], "big")
    rng = np.random.default_rng(seed)
    angle = float(rng.uniform(0, 2 * np.pi))
    ux, uy = np.cos(angle), np.sin(angle)
    x = (cx + 0.62 * radius * ux) * scale_x
    y = (cy + 0.62 * radius * uy) * scale_y
    length = radius * min(scale_x, scale_y)

    layer = Image.new("RGBA", image.size)
    draw = ImageDraw.Draw(layer)
    dx, dy = -uy * length * 0.15, ux * length * 0.15
    draw.line((x - dx, y - dy, x + dx, y + dy), fill=(224, 224, 215, 200), width=max(1, round(length * 0.014)))
    yield "scratch", Image.alpha_composite(image.convert("RGBA"), layer).convert("RGB")

    layer = Image.new("RGBA", image.size)
    draw = ImageDraw.Draw(layer)
    width = length * 0.11
    draw.ellipse((x - width, y - width * 0.7, x + width, y + width * 0.7), fill=(156, 72, 38, 150))
    yield "discoloration", Image.alpha_composite(image.convert("RGBA"), layer).convert("RGB")

    trial = np.arange(24) * (2 * np.pi / 24) + angle
    xs = np.clip((cx + radius * 0.91 * np.cos(trial)).astype(int), 0, SIZE - 1)
    ys = np.clip((cy + radius * 0.91 * np.sin(trial)).astype(int), 0, SIZE - 1)
    edge_index = int(raster[ys, xs].mean(axis=1).argmax())
    x, y = xs[edge_index] * scale_x, ys[edge_index] * scale_y
    notch = image.copy()
    background = tuple(np.rint(np.median(raster[:8], axis=(0, 1)) * 255).astype(int))
    width = length * 0.11
    ImageDraw.Draw(notch).ellipse((x - width, y - width, x + width, y + width), fill=background)
    yield "edge_notch", notch


def _probe(root, rows, role, bank, baseline):
    scored = []
    for row in rows:
        name = row["image_path"]
        normal = _read(root, row)
        cases = [("normal", normal), *_synthetic(normal, name, role)]
        for label, image in cases:
            scored.append(Scores(label, name, *bank.components(image), float(baseline.score(CATEGORY, image))))
    return scored


def _metrics(samples: list[Scores], values: list[float], threshold: float) -> dict:
    normal = np.array([value for row, value in zip(samples, values) if row.label == "normal"])
    defects = np.array([value for row, value in zip(samples, values) if row.label != "normal"])
    false_positives = int((normal >= threshold).sum())
    true_positives = int((defects >= threshold).sum())
    recall = true_positives / len(defects)
    false_rate = false_positives / len(normal)
    pairs = defects[:, None] - normal[None, :]
    return {
        "normal": len(normal), "synthetic_defects": len(defects),
        "false_reject_rate": false_rate, "defect_recall": recall,
        "balanced_accuracy": (recall + 1 - false_rate) / 2,
        "auroc": float(np.mean((pairs > 0) + 0.5 * (pairs == 0))),
        "detected_by_defect": {
            label: sum(value >= threshold for row, value in zip(samples, values) if row.label == label)
            for label in DEFECTS
        },
    }


def _calibrate(values: list[float]) -> tuple[float, float]:
    q90, tau = np.quantile(values, [0.90, 0.95], method="higher")
    return float(tau), float((tau - q90) / 2)


def upgrade(dataset: Path, manifest_file: Path, baseline_file: Path, output: Path, report_file: Path) -> dict:
    locations = {path.resolve() for path in (manifest_file, baseline_file, output, report_file)}
    if len(locations) != 4:
        raise ValueError("Manifest, baseline, upgraded artifact and report must have separate paths.")
    root = dataset.resolve()
    raw = manifest_file.read_bytes()
    manifest_hash = hashlib.sha256(raw).hexdigest()
    groups = _manifest_split(json.loads(raw))
    baseline_bytes = baseline_file.read_bytes()
    baseline = Baseline.load(BytesIO(baseline_bytes))
    if baseline.manifest_sha256 != manifest_hash:
        raise ValueError("Baseline and frozen manifest have different SHA-256 values.")
    with np.load(BytesIO(baseline_bytes), allow_pickle=False) as archive:
        metadata = json.loads(archive["metadata"].item())
        if "metal_nut_upgrade" in metadata:
            raise ValueError("Use the original RGB baseline as the input artifact.")
        inherited = {key: archive[key] for key in archive.files if key != "metadata"}

    bank = fit((_read(root, row) for row in groups["train"]), SEED)
    calibration = [_read(root, row) for row in groups["calibration"]]
    scores = [bank.components(image) for image in calibration]
    profile_unit, texture_unit = (max(float(value), 0.001) for value in np.median(scores, axis=0))
    bank = replace(bank, profile_unit=profile_unit, texture_unit=texture_unit)
    baseline_tau, _ = _calibrate([float(baseline.score(CATEGORY, image)) for image in calibration])
    selection = _probe(root, groups["selection"], "selection", bank, baseline)
    candidates = {}
    for variant in VARIANTS:
        candidate = replace(bank, variant=variant)
        tau, delta = _calibrate([candidate.combine(*score) for score in scores])
        values = [candidate.combine(row.profile, row.texture) for row in selection]
        candidates[variant] = {"tau": tau, "delta": delta, **_metrics(selection, values, tau)}
    winner = max(VARIANTS, key=lambda name: (candidates[name]["balanced_accuracy"], candidates[name]["auroc"]))
    chosen = replace(bank, variant=winner)
    threshold = candidates[winner]["tau"]

    metadata["identifier"] = f"metal-nut-polar-v2-{winner}-{manifest_hash[:12]}"
    metadata["metal_nut_upgrade"] = {
        "variant": winner, "profile_unit": profile_unit, "texture_unit": texture_unit, "seed": SEED,
        "baseline_sha256": hashlib.sha256(baseline_bytes).hexdigest(),
        "selection_protocol": "balanced_accuracy_then_auroc_on_separate_synthetic_validation",
    }
    metadata["categories"][CATEGORY.value] = {
        "train_count": len(groups["train"]), "validation_count": len(groups["calibration"]),
        "tau": threshold, "delta": candidates[winner]["delta"],
    }
    arrays = {**inherited, **{f"metal_v2_{name}": value for name, value in chosen.arrays().items()}}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / "model.npz"
        np.savez_compressed(staged, metadata=json.dumps(metadata, sort_keys=True), **arrays)
        staged.replace(output)

    holdout = _probe(root, groups["synthetic_holdout"], "holdout", chosen, baseline)
    report = {
        "model_id": metadata["identifier"], "manifest_sha256": manifest_hash,
        "seed": SEED, "selected_variant": winner,
        "split": {name: [row["image_path"] for row in rows] for name, rows in groups.items()},
        "development_candidates": candidates,
        "synthetic_holdout": {
            "baseline_recalibrated": _metrics(holdout, [row.baseline for row in holdout], baseline_tau),
            "upgrade": _metrics(holdout, [chosen.combine(row.profile, row.texture) for row in holdout], threshold),
        },
    }
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--baseline", type=Path, default=Path("models/baseline.npz"))
    parser.add_argument("--output", type=Path, default=Path("models/metal_nut_v2.npz"))
    parser.add_argument("--report", type=Path, default=Path("results/metal_nut_development.json"))
    args = parser.parse_args(argv)
    try:
        report = upgrade(args.dataset, args.manifest, args.baseline, args.output, args.report)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(f"Saved {report['model_id']} to {args.output}")
    print(json.dumps(report["synthetic_holdout"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
