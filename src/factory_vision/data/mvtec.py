"""Build a reproducible normal-only validation split for MVTec AD."""

from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import Optional

from PIL import Image

from ..domain import Category


@dataclass(frozen=True)
class ImageRecord:
    product_id: str
    category: str
    image_path: str
    original_split: str
    partition: str
    ground_truth: str
    defect_type: str
    width: int
    height: int
    source_mode: str
    sha256: str
    rgb_sha256: str
    mask_path: Optional[str]
    mask_sha256: Optional[str]


def _read_image(path: Path, root: Path, *, mask: bool = False) -> dict:
    relative = path.relative_to(root).as_posix()
    if path.resolve() != path:
        raise ValueError(f"Image paths must refer directly to local files: {relative}")
    try:
        raw = path.read_bytes()
        with Image.open(BytesIO(raw), formats=["PNG"]) as image:
            if image.n_frames != 1:
                raise ValueError("expected a single frame")
            image.load()
            metadata = {
                "width": image.width,
                "height": image.height,
                "source_mode": image.mode,
                "sha256": sha256(raw).hexdigest(),
            }
            if not mask:
                rgb_hash = sha256(f"{image.width}x{image.height}\0".encode("ascii"))
                rgb_hash.update(image.convert("RGB").tobytes())
                metadata["rgb_sha256"] = rgb_hash.hexdigest()
            return metadata
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
        raise ValueError(f"Invalid PNG {relative}: {error}") from error


def _scan(root: Path, category: Category) -> list[ImageRecord]:
    category_path = root / category.value
    if not category_path.is_dir():
        raise ValueError(f"Missing category directory: {category_path}")

    records = []
    for original_split in ("train", "test"):
        split_path = category_path / original_split
        if not (split_path / "good").is_dir():
            raise ValueError(f"Missing normal image directory: {split_path / 'good'}")
        labels = sorted(
            path for path in split_path.iterdir()
            if path.is_dir() and not path.name.startswith(".")
        )
        if original_split == "train" and any(path.name != "good" for path in labels):
            raise ValueError(f"Expected only normal images in {split_path}")
        if original_split == "test" and len(labels) < 2:
            raise ValueError(f"Missing defect classes in {split_path}")

        for label in labels:
            paths = sorted(
                path for path in label.iterdir()
                if not path.name.startswith(".") and path.suffix.lower() == ".png"
            )
            if not paths:
                raise ValueError(f"No PNG images in {label}")
            for path in paths:
                normal = label.name == "good"
                relative = path.relative_to(root).as_posix()
                image = _read_image(path, root)
                mask_path = None
                mask_sha256 = None
                if not normal:
                    mask = category_path / "ground_truth" / label.name / f"{path.stem}_mask.png"
                    if mask.exists() or mask.is_symlink():
                        mask_image = _read_image(mask, root, mask=True)
                        if (mask_image["width"], mask_image["height"]) != (
                            image["width"], image["height"]
                        ):
                            raise ValueError(f"Mask dimensions differ from image: {mask}")
                        mask_path = mask.relative_to(root).as_posix()
                        mask_sha256 = mask_image["sha256"]

                records.append(
                    ImageRecord(
                        product_id=f"mvtec_ad/{relative}",
                        category=category.value,
                        image_path=relative,
                        original_split=original_split,
                        partition="train" if original_split == "train" else "final_test",
                        ground_truth="normal" if normal else "anomalous",
                        defect_type=label.name,
                        mask_path=mask_path,
                        mask_sha256=mask_sha256,
                        **image,
                    )
                )
    return records


def build_manifest(root: Path, seed: int = 42) -> dict:
    """Scan the three project categories and reject cross-partition duplicates."""
    root = root.resolve()
    if not root.is_dir():
        raise ValueError(f"Dataset directory does not exist: {root}")

    records = []
    for category in Category:
        category_records = _scan(root, category)
        groups = {r.rgb_sha256 for r in category_records if r.original_split == "train"}
        if len(groups) < 2:
            raise ValueError(f"{category.value} needs at least two distinct training images")
        ranked = sorted(
            sorted(groups),
            key=lambda key: sha256(f"{seed}:{category.value}:{key}".encode("ascii")).digest(),
        )
        # Reserve ceil(20% of distinct normal training images) for validation.
        validation = set(ranked[: (len(ranked) + 4) // 5])
        records.extend(
            replace(record, partition="validation")
            if record.original_split == "train" and record.rgb_sha256 in validation
            else record
            for record in category_records
        )

    paths = set()
    fingerprints = {}
    counts = defaultdict(lambda: defaultdict(lambda: {"normal": 0, "anomalous": 0}))
    for record in records:
        path_key = record.image_path.casefold()
        if path_key in paths:
            raise ValueError(f"Duplicate image path: {record.image_path}")
        paths.add(path_key)
        previous = fingerprints.setdefault(record.rgb_sha256, record)
        if previous.partition != record.partition:
            raise ValueError(
                f"Identical RGB images cross partitions: "
                f"{previous.image_path} ({previous.partition}) and "
                f"{record.image_path} ({record.partition})"
            )
        if previous.ground_truth != record.ground_truth:
            raise ValueError(
                f"Identical RGB images have conflicting labels: "
                f"{previous.image_path} and {record.image_path}"
            )
        counts[record.category][record.partition][record.ground_truth] += 1

    return {
        "schema_version": 1,
        "dataset": "MVTec AD",
        "license": "CC BY-NC-SA 4.0",
        "split": {"strategy": "normal_only_sha256_rank_v1", "seed": seed, "validation_fraction": 0.2},
        "preprocessing": {"color_mode": "RGB", "resized": False, "normalized": False},
        "counts": counts,
        "records": [asdict(record) for record in records],
    }
