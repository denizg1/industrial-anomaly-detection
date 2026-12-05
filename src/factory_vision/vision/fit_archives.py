"""Calibrate separate models for CAD-SD assemblies and M14 side views."""

import argparse
import json
import subprocess
import tempfile
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import perf_counter_ns
from zipfile import BadZipFile, ZipFile

import numpy as np
from PIL import Image

from ..camera.captures import decode_frame
from ..domain import Category
from ..exports import csv_text
from .archive_check import _archive_group, _summary
from .archive_models import CAD_PROFILE, SIDE_PROFILE, SIDE_SCALES, FastenerArchiveBank, cad_features, side_features
from .baseline import Baseline


SEED = 5821
CATEGORY = Category.METAL_NUT


def _fingerprint(image: Image.Image) -> str:
    digest = sha256(f"{image.width}x{image.height}\0".encode("ascii"))
    digest.update(image.tobytes())
    return digest.hexdigest()


def _export_model(base_bytes, bank, profile_source, threshold, delta, output):
    with np.load(BytesIO(base_bytes), allow_pickle=False) as base:
        metadata = json.loads(base["metadata"].item())
        arrays = {name: base[name] for name in base.files
                  if name != "metadata" and not name.startswith(("metal_v2_", "archive_"))}
    metadata.pop("metal_nut_upgrade", None)
    metadata["identifier"] = f"{bank.profile}-v1-{profile_source[:12]}"
    metadata["fastener_archive"] = {"profile": bank.profile, "source_sha256": profile_source}
    metadata["categories"][CATEGORY.value] = {"tau": threshold, "delta": delta}
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        staged = Path(folder) / "model.npz"
        np.savez_compressed(
            staged, metadata=json.dumps(metadata, sort_keys=True), **arrays,
            archive_center=bank.center, archive_scale=bank.scale, archive_references=bank.references,
        )
        staged.replace(output)
    return Baseline.load(output)


def _cad_train(archive):
    pictures = {}
    for member in sorted(archive.namelist()):
        if "/train/0_good/" not in member or not member.lower().endswith((".jpg", ".jpeg")):
            continue
        image = decode_frame(archive.read(member))
        fingerprint = _fingerprint(image)
        if fingerprint not in pictures:
            pictures[fingerprint] = member, cad_features(image)
    if len(pictures) < 30:
        raise ValueError("Expected at least 30 distinct CAD-SD training normals.")
    order = sorted(pictures, key=lambda digest: sha256(f"{SEED}:{digest}".encode()).digest())
    validation_count = len(order) // 5
    validation = order[:validation_count]
    train = order[validation_count:]
    features = np.stack([pictures[key][1] for key in train])
    center = np.median(features, axis=0)
    scale = np.maximum(np.quantile(features, .90, axis=0) - center, .005)
    bank = FastenerArchiveBank(CAD_PROFILE, center, scale, np.zeros((1, features.shape[1])))
    calibrated = np.maximum((np.stack([pictures[key][1] for key in validation]) - center) / scale, 0).max(axis=1)
    q90, tau = np.quantile(calibrated, [.90, .95], method="higher")
    metadata = {
        "seed": SEED,
        "fit": [pictures[key][0] for key in train],
        "calibration": [pictures[key][0] for key in validation],
        "threshold": float(tau),
        "delta": float((tau - q90) / 2),
    }
    return bank, metadata, set(pictures)


def _row(model, image, label, path):
    threshold = model.thresholds[CATEGORY].tau
    started = perf_counter_ns()
    score = float(model.score(CATEGORY, image))
    return {
        "model": model.identifier,
        "image": path,
        "label": label,
        "score": score,
        "tau": float(threshold),
        "flagged": score >= float(threshold),
        "inference_ms": (perf_counter_ns() - started) / 1_000_000,
    }


def train_cad(source, base_bytes, models_dir):
    baseline = Baseline.load(BytesIO(base_bytes))
    archive_bytes = source.read_bytes()
    profile_source = sha256(archive_bytes).hexdigest()
    with ZipFile(BytesIO(archive_bytes)) as archive:
        bank, training, known = _cad_train(archive)
        artifact = models_dir / "metal_nut_cad_sd.npz"
        adapted = _export_model(base_bytes, bank, profile_source, training["threshold"], training["delta"], artifact)
        records = []
        failures = []
        seen = {}
        overlap = duplicates = 0
        for member in sorted(archive.namelist()):
            label = _archive_group(member)
            if label is None:
                continue
            image = decode_frame(archive.read(member))
            fingerprint = _fingerprint(image)
            if fingerprint in known:
                overlap += 1
                continue
            if fingerprint in seen:
                if seen[fingerprint] != label:
                    raise ValueError(f"Conflicting CAD-SD test labels: {member}")
                duplicates += 1
                continue
            seen[fingerprint] = label
            try:
                result = _row(adapted, image, label, member)
            except ValueError as error:
                failures.append({"image": member, "label": label, "reason": str(error)})
                continue
            records.extend((_row(baseline, image, label, member), result))
    report = {
        "protocol": "Retrospective paired archive comparison. Fit and calibration use the archive train split only.",
        "source_sha256": profile_source,
        "training": training,
        "training_rgb_overlap_excluded": overlap,
        "test_duplicates_excluded": duplicates,
        "review_rejected_inputs": failures,
        "metrics": {
            model.identifier: _summary([row for row in records if row["model"] == model.identifier])
            for model in (baseline, adapted)
        },
        "records": records,
    }
    return artifact, report


def _m14_images(pdf, reference):
    spec = json.loads(reference.read_bytes())
    if sha256(pdf.read_bytes()).hexdigest() != spec["source_pdf_sha256"]:
        raise ValueError("M14 PDF and crop manifest do not match.")
    page_number = str(spec["page_one_indexed"])
    with tempfile.TemporaryDirectory() as folder:
        prefix = Path(folder) / "page"
        subprocess.run([
            "pdftoppm", "-f", page_number, "-l", page_number, "-r", str(spec["render_dpi"]),
            "-png", "-singlefile", str(pdf), str(prefix),
        ], check=True)
        with Image.open(prefix.with_suffix(".png")) as page:
            if list(page.size) != spec["render_size"]:
                raise ValueError("M14 page render size does not match the crop manifest.")
            regions = {}
            for record in spec["records"]:
                key = record["label"], record["figure_column"]
                regions[key] = tuple(map(int, record["crop_xyxy_px"].split(",")))
            return {
                key: page.crop(box).convert("RGB") for key, box in sorted(regions.items())
            }, spec["source_pdf_sha256"]


def train_m14(pdf, reference, base_bytes, models_dir):
    pictures, profile_source = _m14_images(pdf, reference)
    normals = [(key, image) for key, image in pictures.items() if key[0] == "normal"]
    if len(normals) < 4:
        raise ValueError("Need at least four labeled normal M14 photos.")
    reference_vectors = np.stack([side_features(image) for _, image in normals]) / SIDE_SCALES
    distances = np.linalg.norm(reference_vectors[:, None] - reference_vectors, axis=2)
    np.fill_diagonal(distances, np.inf)
    leave_one_out = distances.min(axis=1)
    tau = float(leave_one_out.max())
    threshold = max(tau * 1.01, .001)
    delta = float((threshold - np.median(leave_one_out)) / 2)
    bank = FastenerArchiveBank(SIDE_PROFILE, np.zeros(len(SIDE_SCALES)), SIDE_SCALES, reference_vectors)
    artifact = models_dir / "metal_nut_m14_preview.npz"
    adapted = _export_model(base_bytes, bank, profile_source, threshold, delta, artifact)
    baseline = Baseline.load(BytesIO(base_bytes))
    rows = []
    for (label, column), image in pictures.items():
        name = f"figure-2/{label}/{column}"
        rows.append(_row(baseline, image, label, name))
        if label != "normal":
            rows.append(_row(adapted, image, label, name))

    return artifact, {
        "protocol": "Illustrative preview. Four normals for fitting and leave-one-out calibration; no independent normal test.",
        "source_sha256": profile_source,
        "fit_normals": len(normals),
        "calibration_leave_one_out": [
            {"figure_column": key[1], "score": float(score)}
            for (key, _), score in zip(normals, leave_one_out)
        ],
        "threshold": threshold,
        "delta": delta,
        "baseline_normal_flagged": sum(row["model"] == baseline.identifier and row["label"] == "normal"
                                       and row["flagged"] for row in rows),
        "defects": sum(key[0] != "normal" for key in pictures),
        "baseline_defects_flagged": sum(row["model"] == baseline.identifier and row["label"] != "normal"
                                        and row["flagged"] for row in rows),
        "adapted_defects_flagged": sum(row["model"] == adapted.identifier and row["flagged"] for row in rows),
        "records": rows,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cad_zip", type=Path)
    parser.add_argument("m14_pdf", type=Path)
    parser.add_argument("m14_reference", type=Path)
    parser.add_argument("--base", type=Path, default=Path("models/metal_nut_v2.npz"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--output", type=Path, default=Path("results/fastener_archive_adaptation"))
    args = parser.parse_args(argv)
    try:
        if args.output.exists():
            raise ValueError(f"Choose a fresh output directory: {args.output}")
        args.models_dir.mkdir(parents=True, exist_ok=True)
        base = args.base.read_bytes()
        artifacts = {"cad_sd": train_cad(args.cad_zip, base, args.models_dir),
                     "m14_side": train_m14(args.m14_pdf, args.m14_reference, base, args.models_dir)}
        args.output.mkdir(parents=True, exist_ok=False)
        for label, (model, report) in artifacts.items():
            report["artifact"] = model.name
            report["artifact_sha256"] = sha256(model.read_bytes()).hexdigest()
            (args.output / f"{label}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            rows = report["records"]
            (args.output / f"{label}.csv").write_bytes(csv_text(rows[0].keys(), rows).encode("utf-8"))
            print(f"{label}: saved {model}")
    except (OSError, ValueError, KeyError, BadZipFile, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
