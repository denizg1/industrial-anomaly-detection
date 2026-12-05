"""Run a frozen-model transfer check on published CAD-SD surface examples."""

import argparse
import json
import tempfile
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path, PurePosixPath
from statistics import mean
from time import perf_counter_ns
from zipfile import BadZipFile, ZipFile

from ..domain import Category
from ..exports import csv_text


SOURCE = "https://github.com/IshidaKengo/Co-occurrence-Anomaly-Detection-Screw-Dataset"
PAPER = "https://doi.org/10.1109/ACCESS.2023.3234745"
LABELS = {"0_good": "normal", "1_scratch": "scratch", "2_paint": "paint"}


def _archive_group(member: str):
    path = PurePosixPath(member)
    if len(path.parts) == 4 and path.parts[1] == "test" and path.suffix.lower() in (".jpg", ".jpeg"):
        return LABELS.get(path.parts[2])
    return None


def _summary(rows: list[dict]) -> dict:
    normal = [row for row in rows if row["label"] == "normal"]
    defects = [row for row in rows if row["label"] != "normal"]
    tp = sum(row["flagged"] for row in defects)
    fp = sum(row["flagged"] for row in normal)
    wins = ties = 0
    for defect in defects:
        for good in normal:
            wins += defect["score"] > good["score"]
            ties += defect["score"] == good["score"]
    return {
        "normal": len(normal),
        "surface_defects": len(defects),
        "true_positive": tp,
        "false_negative": len(defects) - tp,
        "false_positive": fp,
        "true_negative": len(normal) - fp,
        "defect_recall": tp / len(defects),
        "false_reject_rate": fp / len(normal),
        "auroc": (wins + ties / 2) / (len(normal) * len(defects)),
        "mean_inference_ms": mean(row["inference_ms"] for row in rows),
        "per_label": {
            label: {"images": sum(row["label"] == label for row in rows),
                    "flagged": sum(row["flagged"] and row["label"] == label for row in rows)}
            for label in LABELS.values()
        },
    }


def evaluate(archive_path: Path, reference_manifest: Path, model_paths: list[Path]) -> dict:
    from ..camera.captures import decode_frame
    from ..camera.sources import CaptureError
    from .baseline import Baseline

    reference_bytes = reference_manifest.read_bytes()
    reference_hash = sha256(reference_bytes).hexdigest()
    known_images = {row["rgb_sha256"] for row in json.loads(reference_bytes)["records"]}
    models = {}
    metadata = {}
    for path in model_paths:
        raw_model = path.read_bytes()
        model = Baseline.load(BytesIO(raw_model))
        if model.manifest_sha256 != reference_hash or model.identifier in models:
            raise ValueError("Each model must be distinct and match the frozen MVTec manifest.")
        models[model.identifier] = model
        threshold = model.thresholds[Category.METAL_NUT]
        metadata[model.identifier] = {
            "artifact_sha256": sha256(raw_model).hexdigest(),
            "tau": str(threshold.tau),
            "delta": str(threshold.delta),
        }

    counts = Counter()
    rows = []
    duplicates = []
    seen = {}
    with archive_path.open("rb") as archive_file:
        digest = sha256()
        for chunk in iter(lambda: archive_file.read(1024 * 1024), b""):
            digest.update(chunk)
        archive_file.seek(0)
        with ZipFile(archive_file) as archive:
            members = sorted((item for item in archive.infolist() if _archive_group(item.filename)),
                             key=lambda item: item.filename)
            for member in members:
                label = _archive_group(member.filename)
                if member.file_size > 24 * 1024 * 1024:
                    raise ValueError(f"Archive image exceeds the frame size limit: {member.filename}")
                try:
                    image = decode_frame(archive.read(member))
                except CaptureError as error:
                    raise ValueError(f"Invalid archive image {member.filename}: {error}") from error
                fingerprint = sha256(f"{image.width}x{image.height}\0".encode("ascii"))
                fingerprint.update(image.tobytes())
                rgb_hash = fingerprint.hexdigest()
                if rgb_hash in known_images:
                    raise ValueError(f"Archive image matches an image in MVTec AD: {member.filename}")
                if rgb_hash in seen:
                    original, original_label = seen[rgb_hash]
                    if original_label != label:
                        raise ValueError(f"Identical archive images have conflicting labels: {original}, {member.filename}")
                    duplicates.append({"image_path": member.filename, "duplicate_of": original})
                    continue
                seen[rgb_hash] = (member.filename, label)
                counts[label] += 1
                for identifier, model in models.items():
                    threshold = model.thresholds[Category.METAL_NUT]
                    started = perf_counter_ns()
                    score = model.score(Category.METAL_NUT, image)
                    inference_ms = (perf_counter_ns() - started) / 1_000_000
                    if not score.is_finite():
                        raise ValueError(f"Model returned a non-finite score: {member.filename}")
                    rows.append({
                        "archive_member": member.filename, "label": label, "rgb_sha256": rgb_hash,
                        "model": identifier, "score": score, "tau": threshold.tau,
                        "flagged": score >= threshold.tau, "inference_ms": inference_ms,
                    })
    if set(counts) != set(LABELS.values()):
        raise ValueError("Expected normal, scratch and paint CAD-SD test images.")
    return {
        "archive": "Co-occurrence Anomaly Detection Screw Dataset (CAD-SD)",
        "source": SOURCE,
        "paper": PAPER,
        "archive_sha256": digest.hexdigest(),
        "reference_manifest_sha256": reference_hash,
        "scope": "Cross-product transfer check on real screw-and-nut assemblies.",
        "label_scope": "Whole-image surface labels may apply to the threaded rod or to the hex nut.",
        "excluded_labels": ["over-coupling", "lacking"],
        "input": "Full published JPEG frame passed through the existing Metal Nut preprocessing.",
        "images_by_label": dict(counts),
        "exact_rgb_overlap_with_mvtec": 0,
        "same_label_duplicates_excluded": duplicates,
        "models": metadata,
        "metrics": {
            identifier: _summary([row for row in rows if row["model"] == identifier])
            for identifier in models
        },
        "records": rows,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("reference_manifest", type=Path)
    parser.add_argument("--model", type=Path, action="append", help="override default model artifacts")
    parser.add_argument("--output", type=Path, default=Path("results/metal_nut_archive"))
    args = parser.parse_args(argv)
    model_paths = args.model or [Path("models/baseline.npz"), Path("models/metal_nut_v2.npz")]
    try:
        if args.output.exists():
            raise ValueError(f"Choose a fresh output directory: {args.output}")
        report = evaluate(args.archive, args.reference_manifest, model_paths)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=args.output.parent) as temporary:
            staged = Path(temporary) / "report"
            staged.mkdir()
            (staged / "report.json").write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
            records = report["records"]
            (staged / "scores.csv").write_bytes(csv_text(records[0].keys(), records).encode("utf-8"))
            staged.rename(args.output)
    except (OSError, ValueError, KeyError, BadZipFile) as error:
        parser.error(str(error))
    print(json.dumps(report["metrics"], indent=2))
    print(f"Saved archive scores to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
