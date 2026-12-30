"""Fit the local RGB baseline and calibrate it on normal validation images."""

import argparse
import hashlib
import json
import tempfile
from io import BytesIO
from pathlib import Path, PurePosixPath

from ..domain import Category


SEED = 42
BANK_SIZE = 2048


def normal_rows(records, category, partition):
    selected = [row for row in records if row["category"] == category.value and row["partition"] == partition]
    if not selected or any(
        row["original_split"] != "train" or row["ground_truth"] != "normal"
        or PurePosixPath(row["image_path"]).parts[:3] != (category.value, "train", "good")
        for row in selected
    ):
        raise ValueError(f"{category.value} needs original training normals in {partition}.")
    return sorted(selected, key=lambda row: row["image_path"])


def normal_split(records, category):
    training = normal_rows(records, category, "train")
    validation = normal_rows(records, category, "validation")
    hashes = {row["rgb_sha256"] for row in training}
    if any(row["rgb_sha256"] in hashes for row in validation):
        raise ValueError(f"Training and validation overlap for {category.value}.")
    return training, validation


def read_training_image(root, row):
    from PIL import Image

    path = (root / row["image_path"]).resolve()
    if not path.is_relative_to(root):
        raise ValueError("The manifest contains an image path outside the dataset.")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != row["sha256"]:
        raise ValueError(f"Image differs from the frozen manifest: {row['image_path']}")
    with Image.open(BytesIO(data)) as image:
        return image.convert("RGB")


def validation_threshold(scores):
    import numpy as np

    q90, tau = np.quantile(scores, [0.90, 0.95], method="higher")
    return float(tau), float((tau - q90) / 2)


def train(root: Path, manifest_path: Path, output: Path) -> dict:
    import numpy as np

    from .baseline import VERSION, PatchBank, descriptors

    raw_manifest = manifest_path.read_bytes()
    manifest = json.loads(raw_manifest)
    root = root.resolve()

    source_hash = hashlib.sha256(raw_manifest).hexdigest()
    identifier = f"{VERSION}-{source_hash[:12]}"
    metadata = {
        "version": VERSION,
        "identifier": identifier,
        "manifest_sha256": source_hash,
        "seed": SEED,
        "max_bank_patches": BANK_SIZE,
        "categories": {},
    }
    arrays = {}
    for category in Category:
        train_rows, validation = normal_split(manifest["records"], category)
        patches = np.concatenate([descriptors(read_training_image(root, row)) for row in train_rows])
        center = patches.mean(axis=0)
        scale = np.maximum(patches.std(axis=0), np.float32(0.01))
        indices = np.random.default_rng(SEED).choice(len(patches), min(len(patches), BANK_SIZE), replace=False)
        bank = PatchBank(center, scale, (patches[indices] - center) / scale)
        validation_scores = [bank.score(read_training_image(root, row)) for row in validation]
        tau, delta = validation_threshold(validation_scores)
        arrays.update({
            f"{category.value}_center": center,
            f"{category.value}_scale": scale,
            f"{category.value}_vectors": bank.vectors,
        })
        metadata["categories"][category.value] = {
            "train_count": len(train_rows),
            "validation_count": len(validation),
            "tau": tau,
            "delta": delta,
        }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / "baseline.npz"
        np.savez_compressed(staged, metadata=json.dumps(metadata, sort_keys=True), **arrays)
        staged.replace(output)
    return metadata


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, default=Path("models/baseline.npz"))
    args = parser.parse_args(argv)
    try:
        details = train(args.dataset, args.manifest, args.output)
    except ModuleNotFoundError as error:
        parser.error(f"{error}. Install with python -m pip install '.[analysis]'.")
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(json.dumps(details, indent=2))
    print(f"Saved local model: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
