"""Normal-reference scorers for two archived metal fastener views."""

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter


CAD_PROFILE = "cad_assembly"
SIDE_PROFILE = "m14_side_preview"
GRAY = np.array([0.299, 0.587, 0.114], dtype=np.float32)
SIDE_SCALES = np.array([.06, .10, .12, .16, .16, .10], dtype=np.float32)


def _align_assembly(image: Image.Image) -> tuple[np.ndarray, float]:
    size = 256
    resized = image.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
    gray = np.asarray(resized, dtype=np.float32) @ GRAY / 255
    border = np.concatenate((gray[:12].ravel(), gray[-12:].ravel(), gray[:, :12].ravel(), gray[:, -12:].ravel()))
    background = float(np.median(border))
    threshold = min(background - .10, (background + float(np.quantile(gray, .05))) / 2)
    y, x = np.nonzero(gray < threshold)
    if not .015 * size**2 < len(x) < .48 * size**2:
        raise ValueError("Expected a dark screw assembly on a light background.")
    coordinates = np.column_stack((x, y))
    center = coordinates.mean(axis=0)
    _, axes = np.linalg.eigh(np.cov(coordinates, rowvar=False))
    axis = axes[:, -1]
    perpendicular = np.array([-axis[1], axis[0]])
    u = (coordinates - center) @ axis
    v = (coordinates - center) @ perpendicular
    low, high = np.quantile(u, [.004, .996])
    span = high - low
    width = float(np.quantile(v, .98) - np.quantile(v, .02))
    if span < 60 or span < 1.7 * width:
        raise ValueError("Could not locate an elongated screw assembly.")

    # The wider end contains the nut. Orient it to the left.
    left = v[u < low + .28 * span]
    right = v[u > high - .28 * span]
    if np.ptp(np.quantile(left, [.05, .95])) < np.ptp(np.quantile(right, [.05, .95])):
        axis = -axis
        perpendicular = -perpendicular
        low, high = -high, -low
    step = span / 172
    origin = center + (low - 10 * step) * axis - 36 * step * perpendicular
    matrix = (
        axis[0] * step, perpendicular[0] * step, origin[0],
        axis[1] * step, perpendicular[1] * step, origin[1],
    )
    fill = int(background * 255)
    aligned = resized.transform(
        (192, 72), Image.Transform.AFFINE, matrix, Image.Resampling.BILINEAR,
        fillcolor=(fill, fill, fill),
    )
    return np.asarray(aligned, dtype=np.float32) / 255, background


def _smooth(gray: np.ndarray, radius: float) -> np.ndarray:
    raster = Image.fromarray(np.rint(gray * 255).astype(np.uint8))
    return np.asarray(raster.filter(ImageFilter.GaussianBlur(radius)), dtype=np.float32) / 255


def _upper_mean(values: np.ndarray, count: int) -> float:
    count = min(count, values.size)
    if not count:
        raise ValueError("Could not identify a visible part surface.")
    return float(np.partition(values, values.size - count)[-count:].mean())


def cad_features(image: Image.Image) -> np.ndarray:
    rgb, background = _align_assembly(image)
    gray = rgb @ GRAY
    # Retain bright marks surrounded by the dark interior, while dropping edge reflections.
    dark = (gray < background - .06).astype(np.float32)
    interior = _smooth(dark, 2.5) > .90
    red_excess = np.maximum(rgb[..., 0] - np.maximum(rgb[..., 1], rgb[..., 2]), 0)
    spot = np.maximum(gray - _smooth(gray, 2.5), 0)
    return np.array([
        _upper_mean(red_excess[interior], 22),
        _upper_mean(spot[:, :58][interior[:, :58]], 9),
        _upper_mean(spot[:, 58:][interior[:, 58:]], 14),
    ], dtype=np.float32)


def side_features(image: Image.Image) -> np.ndarray:
    width, height = image.size
    face = image.convert("RGB").crop((round(width * .16), round(height * .14),
                                      round(width * .84), round(height * .74)))
    gray = np.asarray(face.resize((128, 96), Image.Resampling.LANCZOS), dtype=np.float32) @ GRAY / 255
    intensity_span = max(float(np.quantile(gray, .90) - np.quantile(gray, .10)), .14)
    residual = np.abs(gray - _smooth(gray, 2.5)) / intensity_span
    cropped = residual[6:-6, 6:-6]
    horizontal = np.abs(np.diff(gray[6:-6, 6:-6], axis=1)) / intensity_span
    vertical = np.abs(np.diff(gray[6:-6, 6:-6], axis=0)) / intensity_span
    return np.array([
        np.quantile(cropped, .80), np.quantile(cropped, .96),
        np.quantile(horizontal, .95), np.quantile(vertical, .95),
        _upper_mean(horizontal.mean(axis=0), 3),
        _upper_mean(vertical.mean(axis=1), 3),
    ], dtype=np.float32)


@dataclass(frozen=True)
class FastenerArchiveBank:
    profile: str
    center: np.ndarray
    scale: np.ndarray
    references: np.ndarray

    def score(self, image: Image.Image) -> float:
        if self.profile == CAD_PROFILE:
            return float(np.max(np.maximum((cad_features(image) - self.center) / self.scale, 0)))
        standardized = (side_features(image) - self.center) / self.scale
        return float(np.linalg.norm(self.references - standardized, axis=1).min())

    @classmethod
    def load(cls, archive, metadata: dict) -> "FastenerArchiveBank":
        profile = metadata["profile"]
        if profile not in (CAD_PROFILE, SIDE_PROFILE):
            raise ValueError("Unknown fastener archive profile.")
        center = archive["archive_center"]
        scale = archive["archive_scale"]
        references = archive["archive_references"]
        features = 3 if profile == CAD_PROFILE else len(SIDE_SCALES)
        if (
            center.shape != (features,) or scale.shape != (features,) or references.ndim != 2
            or references.shape[1] != features or not len(references) or np.any(scale <= 0)
            or not all(np.isfinite(array).all() for array in (center, scale, references))
        ):
            raise ValueError("Invalid fastener archive bank.")
        return cls(profile, center, scale, references)
