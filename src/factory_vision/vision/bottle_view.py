"""Align top-down bottle views to the rim and score the visible glass and interior."""

import argparse
import hashlib
import json
from decimal import Decimal
from math import isqrt
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from ..domain import Category, UnscorableImage
from .camera_scene import border_background
from .patchcore import (
    CAMERA_BOTTLE_PROFILE, PATCH_DIM, SEED, PatchCore, PatchCoreBank, bottle_palette_variants, save_artifact, select_coreset,
)
from .train import normal_rows, read_training_image, validation_threshold


VERSION = "camera-bottle-rim-v6"
SPECULAR_VERSION = "camera-bottle-rim-v5"
REFLECTION_VERSION = "camera-bottle-rim-v4"
BACKGROUND_VERSION = "camera-bottle-rim-v3"
PREVIOUS_VERSION = "camera-bottle-rim-v2"
SIZE = 224
RIM_RADIUS = 86
BANK_SIZE = 2048
REFLECTION_BANK_ADDITION = 1024
SPECULAR_BANK_ADDITION = 768
INNER_RIM_BANK_ADDITION = 640


def align_bottle(image, *, both_polarities=True):
    """Fit a circle from coherent outward edges, then translate and scale uniformly."""
    width, height = image.size
    scale = min(width, height) / 128
    sample = image.convert("L").resize((round(width / scale), round(height / scale)), Image.Resampling.BILINEAR)
    gray = np.asarray(sample, dtype=np.float32)
    height_sample, width_sample = gray.shape
    offsets = np.arange(-16, 17, 4)
    cx, cy = np.meshgrid(width_sample / 2 + offsets, height_sample / 2 + offsets)
    theta = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    radii = np.arange(25, 64)
    xs, ys = np.cos(theta), np.sin(theta)

    def sample_ring(radius):
        x = np.rint(cx[..., None, None] + radius[:, None] * xs).astype(int)
        y = np.rint(cy[..., None, None] + radius[:, None] * ys).astype(int)
        valid = (x >= 0) & (y >= 0) & (x < width_sample) & (y < height_sample)
        return np.where(valid, gray[y.clip(0, height_sample - 1), x.clip(0, width_sample - 1)], np.nan)

    # A local chip or fracture can weaken a subset of rays without setting the fitted radius.
    contrast = sample_ring(radii + 2) - sample_ring(radii - 2)
    # Dark glass on light material and specular glass on dark material can have opposite edge polarities.
    signed = np.stack((contrast, -contrast)) if both_polarities else contrast[None]
    support = (signed >= 7).mean(axis=-1)
    strength = np.clip(np.nan_to_num(signed), 0, 48).mean(axis=-1)
    score = np.where((support >= .66) & np.isfinite(signed).all(axis=-1), strength, -1)
    score = np.maximum(score[0], .82 * score[1]) if both_polarities else score[0]
    row, column, index = np.unravel_index(score.argmax(), score.shape)
    if score[row, column, index] < 9:
        raise UnscorableImage("bottle_rim_not_visible")
    x, y, radius = cx[row, column] * scale, cy[row, column] * scale, radii[index] * scale
    if radius < 24:
        raise UnscorableImage("bottle_rim_not_visible")

    step = radius / RIM_RADIUS
    left, top = x - SIZE / 2 * step, y - SIZE / 2 * step
    aligned = image.transform((SIZE, SIZE), Image.Transform.AFFINE, (step, 0, left, 0, step, top),
                              Image.Resampling.BICUBIC, fillcolor=image.getpixel((0, 0)))
    return aligned, (left, top, step)


def bottle_mask():
    mask = Image.new("L", (SIZE, SIZE))
    margin = SIZE // 2 - (RIM_RADIUS + 8)
    ImageDraw.Draw(mask).ellipse((margin, margin, SIZE - 1 - margin, SIZE - 1 - margin), fill=255)
    return mask


def relative_radius():
    axis = (np.arange(SIZE) - (SIZE - 1) / 2) / RIM_RADIUS
    return np.hypot(axis[:, None], axis)


def prepare_bottle_view(aligned):
    """Suppress the distant background without flattening or filling any rim or interior pixels."""
    alpha = np.clip((relative_radius() - 1.10) / .15, 0, 1)[..., None]
    pixels = np.asarray(aligned, dtype=np.float32)
    return Image.fromarray(np.rint(pixels + alpha * (218 - pixels)).astype(np.uint8))


def reference_views(aligned):
    """Include transparent-glass illumination while keeping each source pixel in place."""
    variants = bottle_palette_variants(aligned)
    radius = relative_radius()
    interior = np.clip((.82 - radius) / .25, 0, 1)[..., None]
    exterior = np.clip((radius - .91) / .17, 0, 1)[..., None]
    for source, lift, shade in ((variants[1], .39, .35), (variants[3], .27, .24)):
        pixels = np.asarray(source, dtype=np.float32) / 255
        exposed = (pixels + interior * lift * (1 - pixels)) * (1 - shade * exterior)
        # Approximate a soft acquisition without removing the sharp training references.
        variant = Image.fromarray(np.rint(exposed * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.3))
        variants.append(variant)
    exterior_mask = (border_background(aligned) * (radius > .85))[..., None]
    pixels = np.asarray(aligned, dtype=np.float32)
    for tone in ((41, 48, 59), (118, 83, 55), (66, 93, 74)):
        replaced = pixels + exterior_mask * (np.asarray(tone) - pixels)
        variants.append(Image.fromarray(np.rint(replaced).astype(np.uint8)))
    return [prepare_bottle_view(variant) for variant in variants]


def rim_lighting_variant(aligned, width_change, angle, reflection):
    """Simulate a smooth change of rim thickness and a broad highlight on a normal reference."""
    y, x = np.ogrid[:SIZE, :SIZE]
    center = (SIZE - 1) / 2
    radius = relative_radius()
    # Fix the outer rim and change the spacing of its interior rings coherently at every angle.
    shift = width_change * np.maximum(1 - np.abs(radius - .78) / .22, 0)
    scale = 1 + shift / np.maximum(radius, .01)
    source_x = np.clip(center + (x - center) * scale, 0, SIZE - 1)
    source_y = np.clip(center + (y - center) * scale, 0, SIZE - 1)
    left = source_x.astype(int)
    top = source_y.astype(int)
    right = np.minimum(left + 1, SIZE - 1)
    bottom = np.minimum(top + 1, SIZE - 1)
    dx, dy = (source_x - left)[..., None], (source_y - top)[..., None]
    pixels = np.asarray(aligned, dtype=np.float32)
    upper = pixels[top, left] * (1 - dx) + pixels[top, right] * dx
    lower = pixels[bottom, left] * (1 - dx) + pixels[bottom, right] * dx
    remapped = upper * (1 - dy) + lower * dy
    projection = ((x - center) * np.cos(angle) + (y - center) * np.sin(angle)) / RIM_RADIUS
    arc = np.maximum(projection / np.maximum(radius, .01), 0) ** 2
    band = np.exp(-.5 * ((radius - .82) / .13) ** 2)
    highlight = (reflection * arc * band)[..., None]
    return Image.fromarray(np.rint(remapped + (255 - remapped) * highlight).astype(np.uint8))


def reflection_references(aligned, reference, index):
    # Vary orientation deterministically so the bank sees glare from different camera/light positions.
    angle = index * 2.399963
    _, green, _, clear = bottle_palette_variants(aligned)
    _, _, _, _, green_transmitted, clear_transmitted, *_ = reference
    return [prepare_bottle_view(rim_lighting_variant(source, width, direction, reflection))
            for source, width, direction, reflection in (
                (aligned, -.12, angle, .42), (green, .12, angle + 2.1, .48),
                (clear, -.08, angle + 4.2, .52), (aligned, .08, angle + 3.1, 0),
                (green_transmitted, -.16, angle + .9, .45), (clear_transmitted, .16, angle + 3.8, .50),
            )]


def specular_arc(aligned, radius, angle, strength, width=1.7):
    """Add a smooth, tangential glass glint with no radial or broken segments."""
    y, x = np.ogrid[:SIZE, :SIZE]
    center = (SIZE - 1) / 2
    distance = relative_radius()
    direction = np.arctan2(y - center, x - center) - angle
    angular_offset = np.arctan2(np.sin(direction), np.cos(direction))
    taper = np.clip((.86 - np.abs(angular_offset)) / .31, 0, 1)
    radial_band = np.exp(-.5 * (((distance - radius) * RIM_RADIUS) / width) ** 2)
    alpha = (taper * radial_band * strength)[..., None]
    pixels = np.asarray(aligned, dtype=np.float32)
    return Image.fromarray(np.rint(pixels + (255 - pixels) * alpha).astype(np.uint8))


def specular_references(reflected, index):
    angle = index * 2.399963
    return [specular_arc(source, radius, direction, strength)
            for source, radius, direction, strength in (
                (reflected[1], .69, angle, .60), (reflected[2], .79, angle + 2.2, .66),
                (reflected[4], .64, angle + 3.6, .56), (reflected[5], .90, angle + .9, .58),
            )]


def rim_patch_radius(patch_center_axes, side):
    x, y = patch_center_axes((SIZE, SIZE), side)
    center = SIZE / 2
    return np.hypot(x[None, :] - center, y[:, None] - center).ravel() / RIM_RADIUS


def inner_rim(radius):
    return (radius >= .54) & (radius <= .74)


class RimPatchBank(PatchCoreBank):
    def __init__(self, vectors, patch_center_axes, *, inner_vectors=None):
        super().__init__(vectors[:BANK_SIZE])
        self.rim_references = PatchCoreBank(vectors[BANK_SIZE:])
        self.inner_references = PatchCoreBank(inner_vectors) if inner_vectors is not None else None
        self.patch_center_axes = patch_center_axes

    def nearest_squared(self, patches):
        nearest = super().nearest_squared(patches)
        radius = rim_patch_radius(self.patch_center_axes, isqrt(len(patches)))
        rim = radius >= .62
        # Interior patches retain their previous comparison so rim reflections cannot excuse interior defects.
        nearest[rim] = np.minimum(nearest[rim], self.rim_references.nearest_squared(patches[rim]))
        if self.inner_references is not None:
            inner = inner_rim(radius)
            nearest[inner] = np.minimum(nearest[inner], self.inner_references.nearest_squared(patches[inner]))
        return nearest


class AlignedBottleModel:
    """Use a calibrated normalized Bottle bank while forwarding other categories to the camera model."""

    def __init__(self, base, vectors, tau, delta, identifier, *, version, inner_vectors=None):
        from ..domain import CategoryThreshold

        self.base = base
        self.thresholds = {**base.thresholds, Category.BOTTLE: CategoryThreshold(tau, delta)}
        self.identifier = identifier
        self.mask = bottle_mask()
        self.aligned_bottle = True
        self.background_tolerant = version != PREVIOUS_VERSION
        self.view = PatchCore(base.extractor, {}, self.thresholds,
                              {"identifier": identifier, "manifest_sha256": base.manifest_sha256})
        self.view.banks[Category.BOTTLE] = (RimPatchBank(vectors, self.view._patch_center_axes, inner_vectors=inner_vectors)
                                           if version in (VERSION, SPECULAR_VERSION, REFLECTION_VERSION)
                                           else PatchCoreBank(vectors))

    def score_with_regions(self, category, image, mask=None):
        if category != Category.BOTTLE:
            return self.base.score_with_regions(category, image, mask)
        aligned, (left, top, step) = align_bottle(image, both_polarities=self.background_tolerant)
        if self.background_tolerant:
            aligned = prepare_bottle_view(aligned)
        score, points = self.view.score_with_regions(category, aligned, self.mask)
        return score, [[left + x * step, top + y * step] for x, y in points]

    def score(self, category, image):
        return self.score_with_regions(category, image)[0]

    def score_foreground(self, category, image, mask):
        return self.score_with_regions(category, image, mask)[0]


def load_bottle_view(base, path):
    with np.load(path, allow_pickle=False) as artifact:
        settings = json.loads(artifact["metadata"].item())
        version = settings["version"]
        if version not in (VERSION, SPECULAR_VERSION, REFLECTION_VERSION, BACKGROUND_VERSION, PREVIOUS_VERSION) or settings["base_identifier"] != base.identifier:
            raise ValueError("The aligned Bottle profile requires its matching camera palette model.")
        vectors = artifact["bottle_vectors"]
        addition = {REFLECTION_VERSION: REFLECTION_BANK_ADDITION,
                    SPECULAR_VERSION: REFLECTION_BANK_ADDITION + SPECULAR_BANK_ADDITION,
                    VERSION: REFLECTION_BANK_ADDITION + SPECULAR_BANK_ADDITION}.get(version, 0)
        minimum, limit = (BANK_SIZE + 1, BANK_SIZE + addition) if addition else (1, BANK_SIZE)
        if (vectors.ndim != 2 or vectors.shape[1] != PATCH_DIM or not minimum <= len(vectors) <= limit
                or vectors.dtype != np.float32 or not np.isfinite(vectors).all()):
            raise ValueError("Invalid aligned Bottle patch bank.")
        inner_vectors = artifact["inner_rim_vectors"] if version == VERSION else None
        if inner_vectors is not None and (
            inner_vectors.ndim != 2 or inner_vectors.shape[1] != PATCH_DIM
            or not 0 < len(inner_vectors) <= INNER_RIM_BANK_ADDITION
            or inner_vectors.dtype != np.float32 or not np.isfinite(inner_vectors).all()
        ):
            raise ValueError("Invalid inner rim patch bank.")
    return AlignedBottleModel(base, vectors, Decimal(settings["tau"]), Decimal(settings["delta"]),
                              settings["identifier"], version=version, inner_vectors=inner_vectors)


def train(root, manifest, base, output):
    raw = manifest.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if base.manifest_sha256 != digest or not base.identifier.startswith(f"{CAMERA_BOTTLE_PROFILE}-"):
        raise ValueError("Training requires the combined camera Bottle palette and its original manifest.")
    records = json.loads(raw)["records"]
    training = normal_rows(records, Category.BOTTLE, "train")
    validation = normal_rows(records, Category.BOTTLE, "validation")
    if {r["rgb_sha256"] for r in training} & {r["rgb_sha256"] for r in validation}:
        raise ValueError("Bottle training and validation overlap.")
    root = root.resolve()
    mask = bottle_mask()

    def embeddings(rows, *, augment):
        for index, row in enumerate(rows):
            image = read_training_image(root, row)
            aligned, _ = align_bottle(image)
            reference = reference_views(aligned)
            reflected = reflection_references(aligned, reference, index) if augment else []
            views = reference + reflected
            if augment:
                views += specular_references(reflected, index)
            patches = np.concatenate([base.extractor.patches(views[i:i + 4]) for i in range(0, len(views), 4)])
            side = isqrt(patches.shape[1])
            included = base._foreground_patches(mask, side)
            split = len(reference) + len(reflected)
            inner = inner_rim(rim_patch_radius(base._patch_center_axes, side)) & included
            yield (patches[:len(reference), included], patches[len(reference):split, included],
                   patches[split:, included], patches[len(reference):, inner])

    standard, reflected, glints, inner = zip(*(tuple(views[:, ::3].reshape(-1, PATCH_DIM) for views in groups)
                                              for groups in embeddings(training, augment=True)))
    previous_vectors = select_coreset(np.concatenate(standard), BANK_SIZE, SEED)
    added_vectors = select_coreset(np.concatenate(reflected), REFLECTION_BANK_ADDITION, SEED)
    specular_vectors = select_coreset(np.concatenate(glints), SPECULAR_BANK_ADDITION, SEED)
    inner_vectors = select_coreset(np.concatenate(inner), INNER_RIM_BANK_ADDITION, SEED)
    vectors = np.concatenate((previous_vectors, added_vectors, specular_vectors))
    previous_bank = PatchCoreBank(previous_vectors)
    # Hold the decision boundaries fixed at the preceding profile's validation calibration.
    baseline_scores = [max(previous_bank.score(item) for item in standard_views)
                       for standard_views, _, _, _ in embeddings(validation, augment=False)]
    tau, delta = validation_threshold(baseline_scores)
    tag = hashlib.sha256(f"{VERSION}:{base.identifier}:{digest}".encode()).hexdigest()[:12]
    metadata = {"version": VERSION, "identifier": f"{VERSION}-{tag}", "base_identifier": base.identifier,
                "tau": str(tau), "delta": str(delta), "training_count": len(training),
                "validation_count": len(validation)}
    save_artifact(output, {"bottle_vectors": vectors, "inner_rim_vectors": inner_vectors}, metadata)
    return metadata


def main(argv=None):
    from .models import load_model

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--base", type=Path, default=Path("models/patchcore_camera_bottle_palette.npz"))
    parser.add_argument("--output", type=Path, default=Path("models/patchcore_camera_bottle_view.npz"))
    args = parser.parse_args(argv)
    try:
        metadata = train(args.dataset, args.manifest, load_model(args.base), args.output)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(f"Saved {metadata['identifier']} to {args.output}")


if __name__ == "__main__":
    main()
