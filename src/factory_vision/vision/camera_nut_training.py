"""Extend the local camera profile with explicitly selected normal metal nuts."""

import argparse
import hashlib
import json
from math import hypot, isqrt
from pathlib import Path
from statistics import median
from uuid import UUID

import numpy as np
from PIL import Image, ImageEnhance

from ..camera.conveyor_tracking import isolated_analysis_box
from ..camera.frame_selection import candidate_frame
from ..camera.live import locate_products
from ..domain import Category
from .bore import bore_interior
from .patchcore import (
    CAMERA_LIGHTING_PROFILE, CAMERA_NUT_BANK_ADDITION, CAMERA_NUT_PROFILE,
    COLOR_PROFILE, SEED, FeatureExtractor, PatchCore, PatchCoreBank, save_artifact, select_coreset,
)


def reference_frame(path):
    metadata = json.loads((path / "capture.json").read_text())
    if metadata["category"] != Category.METAL_NUT.value or metadata["product_id"] != path.name:
        raise ValueError(f"Expected a Metal Nut capture: {path.name}")
    with Image.open(path / "frame.png") as frame:
        image = frame.convert("RGB")
    x, y, radius = metadata["circle"]
    regions = locate_products(image, Category.METAL_NUT)
    region = min(regions, key=lambda item: hypot(x - item.circle[0], y - item.circle[1]), default=None)
    if region is None or hypot(x - region.circle[0], y - region.circle[1]) > radius / 2:
        raise ValueError(f"Could not locate the recorded nut: {path.name}")
    box = isolated_analysis_box(image, Category.METAL_NUT, region, (item for item in regions if item is not region))
    if box is None:
        raise ValueError(f"Nut does not have a separate complete crop: {path.name}")
    candidate = candidate_frame(image, region, box, 0, 0, 0, category=Category.METAL_NUT, glare_aware=True)
    if candidate.issue or bore_interior(candidate.crop, candidate.mask).getbbox() is None:
        raise ValueError(f"Capture needs a usable crop with a visible through-hole: {path.name}")
    return candidate


def train(base_path, capture_dir, product_ids, validation_ids, output):
    if output.exists():
        raise ValueError(f"Model already exists: {output}")
    ids = tuple(sorted(UUID(value).hex for value in product_ids))
    validation = tuple(sorted(UUID(value).hex for value in validation_ids))
    if len(set(ids)) != len(ids) or len(ids) < 3:
        raise ValueError("Select at least three distinct, sharp, normal Metal Nut captures.")
    if len(set(validation)) != len(validation) or len(validation) < 3 or set(ids) & set(validation):
        raise ValueError("Select at least three distinct normal validation captures outside the training set.")
    references = [reference_frame(capture_dir / product_id) for product_id in ids]
    calibration = [reference_frame(capture_dir / product_id) for product_id in validation]
    with np.load(base_path, allow_pickle=False) as base:
        metadata = json.loads(base["metadata"].item())
        if (metadata["color_profile"] != COLOR_PROFILE
                or not metadata["identifier"].startswith(f"{CAMERA_LIGHTING_PROFILE}-")):
            raise ValueError("Camera reference training needs the combined color and lighting profile.")
        arrays = {key: base[key] for key in base.files if key != "metadata"}

    extractor = FeatureExtractor(arrays["backbone_weights"].tobytes(), COLOR_PROFILE)
    model = PatchCore(extractor, {}, {}, metadata)
    vectors = []
    digest = hashlib.sha256()
    angles = (0, -20, 20, -45, 45, -75, 75)
    brightness_factors = (1, .76)
    digest.update(repr((angles, brightness_factors, metadata["identifier"])).encode())
    for candidate in references:
        crop, mask = candidate.crop, candidate.mask
        digest.update(crop.tobytes())
        digest.update(mask.tobytes())
        background = crop.getpixel((0, 0))
        rotations = [crop.rotate(angle, Image.Resampling.BICUBIC, fillcolor=background) for angle in angles]
        masks = [mask.rotate(angle, Image.Resampling.NEAREST) for angle in angles]
        for brightness in brightness_factors:
            images = [ImageEnhance.Brightness(image).enhance(brightness) for image in rotations]
            for image, rotated_mask, patches in zip(images, masks, extractor.patches(images)):
                bore = bore_interior(image, rotated_mask)
                included = model._foreground_patches(rotated_mask, isqrt(len(patches)), bore=bore)
                vectors.append(patches[included])

    vectors = select_coreset(np.concatenate(vectors), CAMERA_NUT_BANK_ADDITION, SEED)
    key = "metal_nut_vectors"
    arrays[key] = np.concatenate((arrays[key], vectors))
    model.banks[Category.METAL_NUT] = PatchCoreBank(arrays[key])
    scores = [float(model.score_foreground(Category.METAL_NUT, frame.crop, frame.mask)) for frame in calibration]
    # The median limits the influence of individual high scores in a small camera sample.
    tau = median(scores)
    # Keep the prior REVIEW margin because the local validation sample is small.
    settings = metadata["categories"]["metal_nut"]
    settings.update(tau=str(tau), bank_patches=len(arrays[key]))
    digest.update(repr((validation, tau, settings["delta"])).encode())
    metadata["camera_nut_reference"] = {
        "base_identifier": metadata["identifier"], "training_capture_count": len(ids),
        "capture_digest": digest.hexdigest(), "rotation_degrees": angles, "brightness_factors": brightness_factors,
        "validation_capture_count": len(validation),
        "threshold_source": "median of separate normal camera captures",
        "review_margin_source": "combined color and lighting profile",
    }
    metadata["identifier"] = f"{CAMERA_NUT_PROFILE}-{digest.hexdigest()[:12]}"
    save_artifact(output, arrays, metadata)
    return metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("normal_captures", type=Path, help="local JSON array of verified normal capture IDs")
    parser.add_argument("--validation-captures", type=Path, required=True,
                        help="separate local JSON array of verified normal capture IDs")
    parser.add_argument("--captures", type=Path, default=Path("results/captures"))
    parser.add_argument("--base", type=Path, default=Path("models/patchcore_camera_lighting.npz"))
    parser.add_argument("--output", type=Path, default=Path("models/patchcore_camera_nut_reference.npz"))
    args = parser.parse_args(argv)
    try:
        ids = [json.loads(path.read_text()) for path in (args.normal_captures, args.validation_captures)]
        if not all(isinstance(items, list) and all(isinstance(value, str) for value in items) for items in ids):
            raise ValueError("Expected JSON arrays of normal capture IDs.")
        metadata = train(args.base, args.captures, *ids, args.output)
    except (KeyError, OSError, ValueError, TypeError) as error:
        parser.error(str(error))
    print(f"Saved {metadata['identifier']} to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
