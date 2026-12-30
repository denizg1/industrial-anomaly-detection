"""CPU ResNet-18 features, PatchCore memory banks and inference."""

import hashlib
from decimal import Decimal
from io import BytesIO
from math import isqrt

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from ..domain import Category, CategoryThreshold
from .bore import bore_interior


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
METAL_NUT_PALETTE_PROFILE = "camera-metal-nut-palette-v1"
CAMERA_LIGHTING_PROFILE = "camera-lighting-v1"
CAMERA_NUT_PROFILE = "camera-nut-reference-v1"
CAMERA_BOTTLE_PROFILE = "camera-bottle-palette-v1"
SCENE_BANK_ADDITION = 1536
METAL_NUT_PALETTE_BANK_ADDITION = 1024
LIGHTING_BANK_ADDITION = 768
CAMERA_NUT_BANK_ADDITION = 2048
BOTTLE_PALETTE_BANK_ADDITION = 768
# Synthetic gamma curves for the darker tones of the glass and its interior.
BOTTLE_PALETTES = {
    "green": (.89, .68, .84),
    "amber": (.66, .80, 1.10),
    "clear": (.62, .62, .62),
}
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


class PatchCoreBank:
    def __init__(self, vectors):
        self.vectors = vectors
        self.norms = np.einsum("ij,ij->i", vectors, vectors)

    def nearest_squared(self, patches):
        norms = np.einsum("ij,ij->i", patches, patches)
        # Keep one matrix for the dot products. Add norms in bounded blocks
        # without changing the order of floating-point operations.
        squared = patches @ self.vectors.T
        squared *= 2
        for start in range(0, len(patches), 64):
            block = squared[start:start + 64]
            sums = norms[start:start + 64, None] + self.norms
            np.subtract(sums, block, out=block)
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
        bore = bore_interior(image, mask) if category == Category.METAL_NUT else None
        patches = self.extractor.patches([image])[0]
        return patches, self._foreground_patches(mask, isqrt(len(patches)), shell_only=shell_only, bore=bore)

    def _foreground_patches(self, mask, side, *, shell_only=False, bore=None):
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
        if bore is not None:
            xs, ys = self._patch_center_axes(mask.size, side)
            centers = np.ix_(ys.astype(np.intp), xs.astype(np.intp))
            included &= np.asarray(bore)[centers].reshape(-1) == 0
        if not included.any():
            raise ValueError("Product mask is empty after alignment.")
        return included

    def _patch_center_axes(self, image_size, side):
        # Undo torchvision's short-side resize and center crop.
        preprocess = self.extractor.preprocess
        short_side = preprocess.resize_size[0]
        crop_size = preprocess.crop_size[0]
        locations = (np.arange(side) + .5) * (crop_size / side)
        axes = []
        for original in image_size:
            resized = int(short_side * original / min(image_size))
            offset = round((resized - crop_size) / 2)
            axes.append((locations + offset) * original / resized)
        return axes

    def score_with_regions(self, category, image, mask=None, *, with_median=False):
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
        # Fusion needs the typical distance before peak suppression modifies the grid.
        extra = ()
        if with_median:
            valid = nearest[np.isfinite(nearest)]
            extra = (float(np.sqrt(max(0, np.median(valid)))) if len(valid) else 0.,)
        if score == 0:
            return (Decimal(str(score)), [], *extra)

        xs, ys = self._patch_center_axes(image.size, side)
        regions = []
        grid = nearest.reshape(side, side)
        minimum = (score * .90) ** 2
        for _ in range(4):
            row, col = divmod(int(grid.argmax()), side)
            if regions and grid[row, col] < minimum:
                break
            regions.append([float(xs[col]), float(ys[row])])
            # Neighboring patches often describe the same physical spot.
            grid[max(0, row - 2):row + 3, max(0, col - 2):col + 3] = -np.inf
        return (Decimal(str(score)), regions, *extra)

    @classmethod
    def load(cls, artifact, metadata):
        color_profile = metadata.get("color_profile")
        if color_profile is not None and color_profile not in COLOR_PROFILES:
            raise ValueError(f"Unknown PatchCore color profile: {color_profile}")
        bank_size = COLOR_BANK_SIZE if color_profile else BANK_SIZE
        identifier = metadata["identifier"]
        bottle_palette = identifier.startswith(f"{CAMERA_BOTTLE_PROFILE}-")
        source_profile = metadata["bottle_palette"]["base_identifier"] if bottle_palette else identifier
        camera_nut = source_profile.startswith(f"{CAMERA_NUT_PROFILE}-")
        lighting = camera_nut or source_profile.startswith(f"{CAMERA_LIGHTING_PROFILE}-")
        metal_palette = lighting or metadata["identifier"].startswith(f"{METAL_NUT_PALETTE_PROFILE}-")
        scene_profile = metal_palette or metadata["identifier"].startswith(f"{CAMERA_SCENE_PROFILE}-")
        banks, thresholds = {}, {}
        for category in Category:
            vectors = artifact[f"{category.value}_vectors"]
            palette_bank = category == Category.HAZELNUT and (
                scene_profile or metadata["identifier"].startswith(f"{HAZELNUT_PALETTE_PROFILE}-")
            )
            limit = HAZELNUT_PALETTE_BANK_SIZE if palette_bank else bank_size
            if scene_profile:
                limit += SCENE_BANK_ADDITION
            if metal_palette and category == Category.METAL_NUT:
                limit += METAL_NUT_PALETTE_BANK_ADDITION
            if lighting:
                limit += LIGHTING_BANK_ADDITION
            if camera_nut and category == Category.METAL_NUT:
                limit += CAMERA_NUT_BANK_ADDITION
            if bottle_palette and category == Category.BOTTLE:
                limit += BOTTLE_PALETTE_BANK_ADDITION
            if (vectors.ndim != 2 or vectors.shape[1] != PATCH_DIM or not 0 < len(vectors) <= limit
                    or vectors.dtype != np.float32 or not np.isfinite(vectors).all()):
                raise ValueError(f"Invalid PatchCore bank for {category.value}.")
            settings = metadata["categories"][category.value]
            banks[category] = PatchCoreBank(vectors)
            thresholds[category] = CategoryThreshold(Decimal(settings["tau"]), Decimal(settings["delta"]))
        return cls(FeatureExtractor(artifact["backbone_weights"].tobytes(), color_profile), banks, thresholds, metadata)
