"""Local CPU PatchCore variant with ResNet-18 and a greedy patch coreset."""

import argparse
import hashlib
import json
import tempfile
from decimal import Decimal
from io import BytesIO
from math import isqrt
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from ..domain import Category, CategoryThreshold
from .camera_scene import scene_variant
from .hazelnut_palette import CAMERA_CAPTURES, CAMERA_RGB, PALETTE_RGB, PALETTE_VERSION, REFERENCE_RGB, recolor_shell
from .train import normal_rows, read_training_image, validation_threshold


VERSION = "patchcore-resnet18-v1"
WEIGHTS_SHA256 = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
PATCH_DIM = 384
BANK_SIZE = 1024
COLOR_BANK_SIZE = 1536
COLOR_PROFILE = "camera-color-v2"
HAZELNUT_CAMERA_PROFILE = "camera-hazelnut-v1"
HAZELNUT_PALETTE_PROFILE = "camera-hazelnut-palette-v1"
HAZELNUT_PALETTE_BANK_SIZE = 4096
CAMERA_SCENE_PROFILE = "camera-scene-v1"
SCENE_BANK_ADDITION = 1536
# (Contrast, black-level lift, RGB channel gains). These variants preserve shape and texture.
COLOR_VARIANTS = (
    (1.18, 26, (1.06, 1.0, .94)),
    (.83, -5, (.95, 1.0, 1.06)),
)
COLOR_PROFILES = {
    "camera-color-v1": (.55, COLOR_VARIANTS),
    COLOR_PROFILE: (.22, COLOR_VARIANTS + (
        (1.08, 12, (1.30, 1.06, .68)),
        (.92, 10, (.73, 1.05, 1.28)),
    )),
}
SEED = 42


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


class FeatureExtractor:
    def __init__(self, weights, color_profile=None):
        import torch
        from torchvision.models import ResNet18_Weights, resnet18

        if hashlib.sha256(weights).hexdigest() != WEIGHTS_SHA256:
            raise ValueError("Unexpected SHA-256 for the ResNet-18 ImageNet weights.")
        # Small CPU batches avoid oversubscribing the laptop's cores.
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        self.torch = torch
        self.preprocess = ResNet18_Weights.IMAGENET1K_V1.transforms()
        self.saturation = COLOR_PROFILES[color_profile][0] if color_profile else None
        self.backbone = resnet18(weights=None)
        self.backbone.load_state_dict(torch.load(BytesIO(weights), map_location="cpu", weights_only=True))
        self.backbone.eval()

    def patches(self, images):
        torch = self.torch
        nn = torch.nn.functional
        model = self.backbone
        with torch.inference_mode():
            if self.saturation is not None:
                images = [ImageEnhance.Color(image).enhance(self.saturation) for image in images]
            batch = torch.stack([self.preprocess(image) for image in images])
            stage1 = model.layer1(model.maxpool(model.relu(model.bn1(model.conv1(batch)))))
            stage2 = model.layer2(stage1)
            stage3 = model.layer3(stage2)
            fine = nn.avg_pool2d(stage2, 3, stride=1, padding=1)
            coarse = nn.avg_pool2d(stage3, 3, stride=1, padding=1)
            aligned = nn.interpolate(coarse, size=fine.shape[-2:], mode="bilinear", align_corners=False)
            return torch.cat((fine, aligned), dim=1).permute(0, 2, 3, 1).reshape(len(images), -1, PATCH_DIM).numpy()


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


class PatchCoreBank:
    def __init__(self, vectors):
        self.vectors = vectors
        self.norms = np.einsum("ij,ij->i", vectors, vectors)

    def nearest_squared(self, patches):
        norms = np.einsum("ij,ij->i", patches, patches)
        squared = norms[:, None] + self.norms[None, :] - 2 * (patches @ self.vectors.T)
        return squared.min(axis=1)

    def score(self, patches, included=None):
        nearest = self.nearest_squared(patches)
        if included is not None:
            nearest = nearest[included]
        return float(np.sqrt(max(0, nearest.max())))


class PatchCore:
    def __init__(self, extractor, banks, thresholds, metadata):
        self.extractor = extractor
        self.banks = banks
        self.thresholds = thresholds
        self.identifier = metadata["identifier"]
        self.manifest_sha256 = metadata["manifest_sha256"]

    def score(self, category, image):
        patches = self.extractor.patches([image])[0]
        return Decimal(str(self.banks[category].score(patches)))

    def score_foreground(self, category, image, mask):
        patches, included = self._masked_patches(category, image, mask)
        return Decimal(str(self.banks[category].score(patches, included)))

    def _masked_patches(self, category, image, mask):
        shell_only = category == Category.HAZELNUT
        if shell_only:
            # Keep shell pixels intact and suppress high-frequency texture outside the silhouette.
            background = image.filter(ImageFilter.GaussianBlur(min(image.size) / 57))
            image = Image.composite(image, background, mask)
        patches = self.extractor.patches([image])[0]
        return patches, self._foreground_patches(mask, isqrt(len(patches)), shell_only=shell_only)

    def _foreground_patches(self, mask, side, *, shell_only=False):
        from torchvision.transforms import InterpolationMode
        from torchvision.transforms.functional import center_crop, resize

        preprocess = self.extractor.preprocess
        aligned = resize(mask, preprocess.resize_size, InterpolationMode.NEAREST)
        aligned = center_crop(aligned, preprocess.crop_size)
        coverage = np.asarray(aligned.resize((side, side), Image.Resampling.BOX)).reshape(-1)
        if shell_only:
            center_inside = np.asarray(aligned.resize((side, side), Image.Resampling.NEAREST)).reshape(-1) > 0
            included = center_inside & (coverage >= 230)
        else:
            included = coverage > 0
        if not included.any():
            raise ValueError("Product mask is empty after alignment.")
        return included

    def score_with_regions(self, category, image, mask=None):
        """Return the usual score and distinct high-scoring patch centers in image coordinates."""
        if mask is None:
            patches, included = self.extractor.patches([image])[0], None
        else:
            patches, included = self._masked_patches(category, image, mask)
        side = isqrt(len(patches))
        nearest = self.banks[category].nearest_squared(patches)
        if included is not None:
            nearest[~included] = -np.inf
        score = float(np.sqrt(max(0, nearest.max())))
        if score == 0:
            return Decimal(str(score)), []

        # Undo torchvision's short-side resize and center crop.
        preprocess = self.extractor.preprocess
        short_side = preprocess.resize_size[0]
        crop_size = preprocess.crop_size[0]
        resized_w, resized_h = (int(short_side * size / min(image.size)) for size in image.size)
        left = round((resized_w - crop_size) / 2)
        top = round((resized_h - crop_size) / 2)
        regions = []
        grid = nearest.reshape(side, side)
        minimum = (score * .90) ** 2
        for _ in range(4):
            row, col = divmod(int(grid.argmax()), side)
            if regions and grid[row, col] < minimum:
                break
            x = (left + (col + .5) * crop_size / side) * image.width / resized_w
            y = (top + (row + .5) * crop_size / side) * image.height / resized_h
            regions.append([x, y])
            # Neighboring patches often describe the same physical spot.
            grid[max(0, row - 2):row + 3, max(0, col - 2):col + 3] = -np.inf
        return Decimal(str(score)), regions

    @classmethod
    def load(cls, artifact, metadata):
        color_profile = metadata.get("color_profile")
        if color_profile is not None and color_profile not in COLOR_PROFILES:
            raise ValueError(f"Unknown PatchCore color profile: {color_profile}")
        bank_size = COLOR_BANK_SIZE if color_profile else BANK_SIZE
        scene_profile = metadata["identifier"].startswith(f"{CAMERA_SCENE_PROFILE}-")
        banks, thresholds = {}, {}
        for category in Category:
            vectors = artifact[f"{category.value}_vectors"]
            palette_bank = category == Category.HAZELNUT and (
                scene_profile or metadata["identifier"].startswith(f"{HAZELNUT_PALETTE_PROFILE}-")
            )
            limit = HAZELNUT_PALETTE_BANK_SIZE if palette_bank else bank_size
            if scene_profile:
                limit += SCENE_BANK_ADDITION
            if (vectors.ndim != 2 or vectors.shape[1] != PATCH_DIM or not 0 < len(vectors) <= limit
                    or vectors.dtype != np.float32 or not np.isfinite(vectors).all()):
                raise ValueError(f"Invalid PatchCore bank for {category.value}.")
            settings = metadata["categories"][category.value]
            banks[category] = PatchCoreBank(vectors)
            thresholds[category] = CategoryThreshold(Decimal(settings["tau"]), Decimal(settings["delta"]))
        return cls(FeatureExtractor(artifact["backbone_weights"].tobytes(), color_profile), banks, thresholds, metadata)


def fit_category(root, records, category, extractor, bank_size, augment, variant_count, patch_stride, *,
                 reference_vectors=None):
    training = normal_rows(records, category, "train")
    validation = normal_rows(records, category, "validation")
    if {row["rgb_sha256"] for row in training} & {row["rgb_sha256"] for row in validation}:
        raise ValueError(f"Training and validation overlap for {category.value}.")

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
    save_artifact(output, arrays, metadata)
    return metadata


def train_hazelnut_camera(root, manifest_path, base_path, output, *, palette=False):
    if output.exists():
        raise ValueError(f"Model already exists: {output}")
    raw_manifest = manifest_path.read_bytes()
    digest = hashlib.sha256(raw_manifest).hexdigest()
    base_profile = HAZELNUT_CAMERA_PROFILE if palette else COLOR_PROFILE
    with np.load(base_path, allow_pickle=False) as base:
        metadata = json.loads(base["metadata"].item())
        if (metadata["manifest_sha256"] != digest or metadata.get("color_profile") != COLOR_PROFILE
                or not metadata["identifier"].startswith(f"{base_profile}-")):
            raise ValueError(f"Hazelnut camera calibration needs the {base_profile} model from the same manifest.")
        arrays = {key: base[key] for key in base.files if key != "metadata"}
    extractor = FeatureExtractor(arrays["backbone_weights"].tobytes(), COLOR_PROFILE)
    category = Category.HAZELNUT

    def palette_variants(image):
        return [image, recolor_shell(image), recolor_shell(image, strength=.72)]

    reference = arrays["hazelnut_vectors"] if palette else None
    bank_size = HAZELNUT_PALETTE_BANK_SIZE - len(reference) if palette else COLOR_BANK_SIZE
    augment = palette_variants if palette else hazelnut_camera_variants
    variants = 3 if palette else len(COLOR_PROFILES[COLOR_PROFILE][1]) + 3
    arrays["hazelnut_vectors"], metadata["categories"][category.value] = fit_category(
        root.resolve(), json.loads(raw_manifest)["records"], category, extractor,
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
    save_artifact(output, arrays, metadata)
    return metadata


def train_camera_scene(root, manifest_path, base_path, output):
    if output.exists():
        raise ValueError(f"Model already exists: {output}")
    raw_manifest = manifest_path.read_bytes()
    digest = hashlib.sha256(raw_manifest).hexdigest()
    with np.load(base_path, allow_pickle=False) as base:
        metadata = json.loads(base["metadata"].item())
        if (metadata["manifest_sha256"] != digest or metadata.get("color_profile") != COLOR_PROFILE
                or not metadata["identifier"].startswith(f"{HAZELNUT_PALETTE_PROFILE}-")):
            raise ValueError("Camera scene calibration needs the Hazelnut palette model from the same manifest.")
        arrays = {key: base[key] for key in base.files if key != "metadata"}
    extractor = FeatureExtractor(arrays["backbone_weights"].tobytes(), COLOR_PROFILE)
    records = json.loads(raw_manifest)["records"]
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
    save_artifact(output, arrays, metadata)
    return metadata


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
    args = parser.parse_args(argv)
    try:
        if args.camera_scene_from:
            output = args.output or Path("models/patchcore_camera_scene.npz")
            train_camera_scene(args.dataset, args.manifest, args.camera_scene_from, output)
        elif args.hazelnut_palette_from:
            output = args.output or Path("models/patchcore_camera_hazelnut_palette.npz")
            train_hazelnut_camera(args.dataset, args.manifest, args.hazelnut_palette_from, output, palette=True)
        elif args.hazelnut_camera_from:
            output = args.output or Path("models/patchcore_camera_hazelnut.npz")
            train_hazelnut_camera(args.dataset, args.manifest, args.hazelnut_camera_from, output)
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
