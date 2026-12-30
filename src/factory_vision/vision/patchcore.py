"""Local CPU PatchCore variant with ResNet-18 and a greedy patch coreset."""

import argparse
import hashlib
import json
import tempfile
from decimal import Decimal
from functools import partial
from pathlib import Path

import numpy as np

from ..domain import Category
from .camera_scene import LIGHTING_CONDITIONS, lighting_variant, scene_variant
from .hazelnut_palette import CAMERA_CAPTURES, CAMERA_RGB, PALETTE_RGB, PALETTE_VERSION, REFERENCE_RGB, recolor_shell
from .metal_nut_palette import (
    CAMERA_PALETTES, DEVELOPMENT_CAPTURES, PALETTE_VERSION as METAL_PALETTE_VERSION,
    REFERENCE_RGB as METAL_REFERENCE_RGB, recolor_metal,
)
from .train import normal_split, read_training_image, validation_threshold
from .patchcore_model import (
    VERSION, WEIGHTS_SHA256, PATCH_DIM, BANK_SIZE, COLOR_BANK_SIZE, COLOR_PROFILE,
    HAZELNUT_CAMERA_PROFILE, HAZELNUT_PALETTE_PROFILE, HAZELNUT_PALETTE_BANK_SIZE, CAMERA_SCENE_PROFILE,
    METAL_NUT_PALETTE_PROFILE, CAMERA_LIGHTING_PROFILE, CAMERA_NUT_PROFILE, CAMERA_BOTTLE_PROFILE,
    SCENE_BANK_ADDITION, METAL_NUT_PALETTE_BANK_ADDITION, LIGHTING_BANK_ADDITION,
    CAMERA_NUT_BANK_ADDITION, BOTTLE_PALETTE_BANK_ADDITION, BOTTLE_PALETTES,
    COLOR_PROFILES, SEED, FeatureExtractor, PatchCore, PatchCoreBank,
)


def camera_color_variants(image, color_profile):
    variants = [image]
    for contrast, lift, gains in COLOR_PROFILES[color_profile][1]:
        table = [max(0, min(255, round((pixel * contrast + lift) * gain)))
                 for gain in gains for pixel in range(256)]
        variants.append(image.point(table))
    return variants


def hazelnut_camera_variants(image):
    """Synthesize the measured camera cast from reference images without changing geometry."""
    variants = camera_color_variants(image, COLOR_PROFILE)
    powers = np.log(np.array(CAMERA_RGB) / 255) / np.log(np.array(REFERENCE_RGB) / 255)
    for strength in (.5, 1):
        table = [round(255 * (pixel / 255) ** (power ** strength))
                 for power in powers for pixel in range(256)]
        variants.append(image.point(table))
    return variants


def bottle_palette_variants(image):
    """Change the color of darker tones without moving edges or blurring detail."""
    highlight = 220
    return [image, *(
        image.point([round(highlight * (pixel / highlight) ** power) if pixel < highlight else pixel
                     for power in powers for pixel in range(256)])
        for powers in BOTTLE_PALETTES.values()
    )]


def select_coreset(patches, size, seed):
    """Greedy k-center selection in a seeded projection, keeping original embeddings."""
    if len(patches) <= size:
        return patches
    generator = np.random.default_rng(seed)
    projection = generator.standard_normal((patches.shape[1], 32), dtype=np.float32)
    projected = patches @ projection / np.float32(np.sqrt(32))
    norms = np.einsum("ij,ij->i", projected, projected)
    nearest = np.full(len(patches), np.inf, dtype=np.float32)
    chosen = np.empty(size, dtype=np.intp)
    pick = generator.integers(len(patches))
    for index in range(size):
        chosen[index] = pick
        distances = norms + norms[pick] - 2 * np.einsum("ij,j->i", projected, projected[pick])
        np.minimum(nearest, distances, out=nearest)
        nearest[pick] = -np.inf
        pick = nearest.argmax()
    return patches[chosen]


def fit_category(root, records, category, extractor, bank_size, augment, variant_count, patch_stride, *,
                 reference_vectors=None):
    training, validation = normal_split(records, category)

    def embeddings(rows):
        batch_size = max(1, 8 // variant_count)
        for start in range(0, len(rows), batch_size):
            images = [read_training_image(root, row) for row in rows[start:start + batch_size]]
            images = [variant for image in images for variant in augment(image)]
            patches = extractor.patches(images)
            yield patches.reshape(len(images) // variant_count, variant_count, -1, PATCH_DIM)

    patches = np.concatenate([batch[:, :, ::patch_stride].reshape(-1, PATCH_DIM) for batch in embeddings(training)])
    vectors = select_coreset(patches, bank_size, SEED)
    del patches
    if reference_vectors is not None:
        vectors = np.concatenate((reference_vectors, vectors))
    bank = PatchCoreBank(vectors)
    scores = [max(bank.score(variant) for variant in image)
              for batch in embeddings(validation) for image in batch]
    tau, delta = validation_threshold(scores)
    print(f"{category.value}: {len(bank.vectors)} coreset patches, {len(validation)} validation images", flush=True)
    return bank.vectors, {
        "train_count": len(training), "validation_count": len(validation),
        "bank_patches": len(bank.vectors), "tau": str(tau), "delta": str(delta),
    }


def save_artifact(output, arrays, metadata):
    if output.exists():
        raise ValueError(f"Model already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / "patchcore.npz"
        np.savez_compressed(staged, metadata=json.dumps(metadata, sort_keys=True), **arrays)
        staged.rename(output)
    return metadata


def train(root, manifest_path, weights_path, output, *, color_robust=False):
    if output.exists():
        raise ValueError(f"Model already exists: {output}")
    raw_manifest = manifest_path.read_bytes()
    records = json.loads(raw_manifest)["records"]
    weights = weights_path.read_bytes()
    color_profile = COLOR_PROFILE if color_robust else None
    bank_size = COLOR_BANK_SIZE if color_robust else BANK_SIZE
    saturation, variants = COLOR_PROFILES[COLOR_PROFILE] if color_robust else (None, ())
    extractor = FeatureExtractor(weights, color_profile)
    root = root.resolve()
    digest = hashlib.sha256(raw_manifest).hexdigest()
    metadata = {
        "version": VERSION, "identifier": f"{color_profile or VERSION}-{digest[:12]}",
        "manifest_sha256": digest, "weights_sha256": WEIGHTS_SHA256,
        "backbone": "ResNet-18 ImageNet-1K V1", "layers": ["layer2", "layer3"],
        "local_pool_size": 3, "max_bank_patches": bank_size, "projection_dim": 32,
        "pytorch_version": extractor.torch.__version__, "seed": SEED, "categories": {},
    }
    if color_robust:
        metadata.update(color_profile=color_profile, saturation=saturation,
                        color_variants=variants, calibration="percentiles of per-image worst normal variant")
    arrays = {"backbone_weights": np.frombuffer(weights, dtype=np.uint8)}

    def augment(image):
        return camera_color_variants(image, color_profile) if color_profile else [image]

    for category in Category:
        arrays[f"{category.value}_vectors"], metadata["categories"][category.value] = fit_category(
            root, records, category, extractor, bank_size, augment, len(variants) + 1, 3 if color_robust else 1
        )
    return save_artifact(output, arrays, metadata)


def _camera_base(manifest_path, base_path, output, profiles, error):
    """Validate the training split and parent profile before extending its banks."""
    if output.exists():
        raise ValueError(f"Model already exists: {output}")
    raw_manifest = manifest_path.read_bytes()
    digest = hashlib.sha256(raw_manifest).hexdigest()
    with np.load(base_path, allow_pickle=False) as base:
        metadata = json.loads(base["metadata"].item())
        prefixes = tuple(f"{profile}-" for profile in profiles)
        if (metadata["manifest_sha256"] != digest or metadata.get("color_profile") != COLOR_PROFILE
                or not metadata["identifier"].startswith(prefixes)):
            raise ValueError(error)
        arrays = {key: base[key] for key in base.files if key != "metadata"}
    extractor = FeatureExtractor(arrays["backbone_weights"].tobytes(), COLOR_PROFILE)
    return json.loads(raw_manifest)["records"], digest, metadata, arrays, extractor


def train_hazelnut_camera(root, manifest_path, base_path, output, *, palette=False):
    base_profile = HAZELNUT_CAMERA_PROFILE if palette else COLOR_PROFILE
    records, digest, metadata, arrays, extractor = _camera_base(
        manifest_path, base_path, output, (base_profile,),
        f"Hazelnut camera calibration needs the {base_profile} model from the same manifest.",
    )
    category = Category.HAZELNUT

    def palette_variants(image):
        return [image, recolor_shell(image), recolor_shell(image, strength=.72)]

    reference = arrays["hazelnut_vectors"] if palette else None
    bank_size = HAZELNUT_PALETTE_BANK_SIZE - len(reference) if palette else COLOR_BANK_SIZE
    augment = palette_variants if palette else hazelnut_camera_variants
    variants = 3 if palette else len(COLOR_PROFILES[COLOR_PROFILE][1]) + 3
    arrays["hazelnut_vectors"], metadata["categories"][category.value] = fit_category(
        root.resolve(), records, category, extractor,
        bank_size, augment, variants, 3, reference_vectors=reference,
    )
    metadata["hazelnut_camera_calibration"] = {
        "base_identifier": metadata["identifier"],
        "reference_shell_rgb": REFERENCE_RGB,
        "camera_shell_rgb": CAMERA_RGB,
        "reference_partition": "validation",
        "camera_capture_prefixes": CAMERA_CAPTURES,
    }
    if palette:
        metadata["hazelnut_camera_calibration"].update(palette_version=PALETTE_VERSION, palette_rgb=PALETTE_RGB)
    model_profile = HAZELNUT_PALETTE_PROFILE if palette else HAZELNUT_CAMERA_PROFILE
    metadata["identifier"] = f"{model_profile}-{digest[:12]}"
    return save_artifact(output, arrays, metadata)


def train_camera_scene(root, manifest_path, base_path, output):
    records, digest, metadata, arrays, extractor = _camera_base(
        manifest_path, base_path, output, (HAZELNUT_PALETTE_PROFILE,),
        "Camera scene calibration needs the Hazelnut palette model from the same manifest.",
    )
    root = root.resolve()
    for category in Category:
        def augment(image):
            reference = recolor_shell(image) if category == Category.HAZELNUT else image
            return [image, scene_variant(reference, "warm"), scene_variant(reference, "cool")]

        key = f"{category.value}_vectors"
        arrays[key], metadata["categories"][category.value] = fit_category(
            root, records, category, extractor, SCENE_BANK_ADDITION, augment, 3, 3,
            reference_vectors=arrays[key],
        )
    metadata["camera_scene_calibration"] = {
        "base_identifier": metadata["identifier"],
        "training_conditions": ["original", "warm background and soft shadow", "cool background and soft shadow"],
        "validation": "category-specific percentiles of per-image worst normal variant",
    }
    metadata["identifier"] = f"{CAMERA_SCENE_PROFILE}-{digest[:12]}"
    return save_artifact(output, arrays, metadata)


def train_metal_nut_palette(root, manifest_path, base_path, output):
    records, digest, metadata, arrays, extractor = _camera_base(
        manifest_path, base_path, output, (CAMERA_SCENE_PROFILE,),
        "The Metal Nut palette needs the camera scene model from the same manifest.",
    )

    def augment(image):
        return [image, *(recolor_metal(image, palette) for palette in CAMERA_PALETTES)]

    key = "metal_nut_vectors"
    arrays[key], metadata["categories"][Category.METAL_NUT.value] = fit_category(
        root.resolve(), records, Category.METAL_NUT, extractor,
        METAL_NUT_PALETTE_BANK_ADDITION, augment, 1 + len(CAMERA_PALETTES), 3,
        reference_vectors=arrays[key],
    )
    metadata["metal_nut_palette_calibration"] = {
        "palette_version": METAL_PALETTE_VERSION,
        "base_identifier": metadata["identifier"],
        "reference_rgb": METAL_REFERENCE_RGB,
        "reference_partition": "validation",
        "camera_palettes": CAMERA_PALETTES,
        "development_captures": DEVELOPMENT_CAPTURES,
        "validation": "percentiles of per-image worst normal variant",
    }
    metadata["identifier"] = f"{METAL_NUT_PALETTE_PROFILE}-{digest[:12]}-{METAL_PALETTE_VERSION}"
    return save_artifact(output, arrays, metadata)


def _bounded_settings(metadata, category, settings):
    """Keep the existing validation-calibrated PASS boundary as an upper limit."""
    def boundary(values):
        return Decimal(values["tau"]) - Decimal(values["delta"])

    previous = metadata["categories"][category.value]
    if boundary(settings) > boundary(previous):
        settings.update(tau=previous["tau"], delta=previous["delta"])
    metadata["categories"][category.value] = settings


def train_camera_lighting(root, manifest_path, base_path, output):
    records, digest, metadata, arrays, extractor = _camera_base(
        manifest_path, base_path, output, (METAL_NUT_PALETTE_PROFILE,),
        "Camera lighting calibration needs the Metal Nut palette model from the same manifest.",
    )
    for category in Category:
        def augment(image):
            return [image, *(lighting_variant(image, *parameters, angle=angle)
                             for angle, parameters in zip((.45, -.75, 2.10), LIGHTING_CONDITIONS.values()))]

        key = f"{category.value}_vectors"
        arrays[key], settings = fit_category(
            root.resolve(), records, category, extractor, LIGHTING_BANK_ADDITION,
            augment, 1 + len(LIGHTING_CONDITIONS), 4, reference_vectors=arrays[key],
        )
        _bounded_settings(metadata, category, settings)
    metadata["camera_lighting_calibration"] = {
        "base_identifier": metadata["identifier"],
        "training_conditions": LIGHTING_CONDITIONS,
        "validation": "per-category worst normal variant, bounded by the prior PASS boundary",
    }
    metadata["identifier"] = f"{CAMERA_LIGHTING_PROFILE}-{digest[:12]}"
    return save_artifact(output, arrays, metadata)


def train_bottle_palette(root, manifest_path, base_path, output):
    records, digest, metadata, arrays, extractor = _camera_base(
        manifest_path, base_path, output, (CAMERA_NUT_PROFILE, CAMERA_LIGHTING_PROFILE),
        "The Bottle palette needs a combined lighting or local Nut model from the same manifest.",
    )
    identifier = metadata["identifier"]
    arrays["bottle_vectors"], settings = fit_category(
        root.resolve(), records, Category.BOTTLE, extractor,
        BOTTLE_PALETTE_BANK_ADDITION, bottle_palette_variants, 1 + len(BOTTLE_PALETTES), 4,
        reference_vectors=arrays["bottle_vectors"],
    )
    _bounded_settings(metadata, Category.BOTTLE, settings)
    metadata["bottle_palette"] = {
        "base_identifier": identifier,
        "synthetic_gamma_curves": BOTTLE_PALETTES,
        "validation": "per-image worst normal variant, bounded by the prior PASS boundary",
    }
    profile_digest = hashlib.sha256(f"{identifier}:{digest}:{BOTTLE_PALETTES}".encode()).hexdigest()
    metadata["identifier"] = f"{CAMERA_BOTTLE_PROFILE}-{profile_digest[:12]}"
    return save_artifact(output, arrays, metadata)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--weights", type=Path, default=Path("models/resnet18-f37072fd.pth"))
    parser.add_argument("--output", type=Path)
    profile = parser.add_mutually_exclusive_group()
    profile.add_argument("--color-robust", action="store_true", help="fit the color-tolerant camera profile")
    profile.add_argument("--hazelnut-camera-from", type=Path, help="fit the Hazelnut camera cast on an existing V2 model")
    profile.add_argument("--hazelnut-palette-from", type=Path, help="extend a Hazelnut camera model with recolored shell images")
    profile.add_argument("--camera-scene-from", type=Path, help="add background and shadow variants to the Hazelnut palette model")
    profile.add_argument("--metal-nut-palette-from", type=Path, help="add measured Metal Nut colors to a camera scene model")
    profile.add_argument("--camera-lighting-from", type=Path, help="extend a Metal Nut palette model with lighting variants")
    profile.add_argument("--bottle-palette-from", type=Path, help="extend a combined camera model with synthetic glass tones")
    args = parser.parse_args(argv)
    try:
        extensions = (
            (args.hazelnut_camera_from, "hazelnut", train_hazelnut_camera),
            (args.hazelnut_palette_from, "hazelnut_palette", partial(train_hazelnut_camera, palette=True)),
            (args.camera_scene_from, "scene", train_camera_scene),
            (args.metal_nut_palette_from, "metal_nut_palette", train_metal_nut_palette),
            (args.camera_lighting_from, "lighting", train_camera_lighting),
            (args.bottle_palette_from, "bottle_palette", train_bottle_palette),
        )
        for base, name, extend in extensions:
            if base is not None:
                output = args.output or Path(f"models/patchcore_camera_{name}.npz")
                extend(args.dataset, args.manifest, base, output)
                break
        else:
            output = args.output or Path("models/patchcore_camera_color_v2.npz" if args.color_robust else "models/patchcore.npz")
            train(args.dataset, args.manifest, args.weights, output, color_robust=args.color_robust)
    except ModuleNotFoundError as error:
        parser.error(f"{error}. Install the patchcore extra.")
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(f"Saved PatchCore model: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
