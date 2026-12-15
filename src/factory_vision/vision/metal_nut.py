"""Rotation-tolerant radial and local texture features for metal nuts."""

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from PIL import Image

from .bore import bore_interior


SIZE = 256
BANDS = 6
RADIAL = 48
ANGLE = 128
SECTORS = 16
TEXTURE_FEATURES = 9
PROFILE_FEATURES = BANDS * 4 + 8
RADII = np.linspace(0.28, 1.05, RADIAL, dtype=np.float32)[:, None]
ANGLES = np.arange(ANGLE, dtype=np.float32) * (2 * np.pi / ANGLE)


def locate(image: Image.Image) -> tuple[np.ndarray, float, float, float]:
    """Estimate a centered part and its scale from the bright silhouette."""
    raster = np.asarray(image.convert("RGB").resize((SIZE, SIZE), Image.Resampling.LANCZOS), dtype=np.float32) / 255
    intensity = raster @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    border = np.concatenate((intensity[:8].ravel(), intensity[-8:].ravel(),
                             intensity[:, :8].ravel(), intensity[:, -8:].ravel()))
    threshold = float(np.median(border)) + 0.075
    ys, xs = np.nonzero(intensity > threshold)
    if 0.08 * SIZE**2 < len(xs) < 0.75 * SIZE**2:
        x0, x1 = np.quantile(xs, [0.005, 0.995])
        y0, y1 = np.quantile(ys, [0.005, 0.995])
        x, y = (x0 + x1) / 2, (y0 + y1) / 2
        radius = float(np.quantile(np.hypot(xs - x, ys - y), 0.995))
        return raster, float(x), float(y), max(1.0, radius)
    return raster, (SIZE - 1) / 2, (SIZE - 1) / 2, SIZE * 0.45


def features(image: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    raster, cx, cy, radius = locate(image)
    x = np.clip(cx + radius * RADII * np.cos(ANGLES), 0, SIZE - 1.001)
    y = np.clip(cy + radius * RADII * np.sin(ANGLES), 0, SIZE - 1.001)
    x0, y0 = x.astype(np.intp), y.astype(np.intp)
    dx, dy = (x - x0)[..., None], (y - y0)[..., None]
    ring = (
        (1 - dy) * ((1 - dx) * raster[y0, x0] + dx * raster[y0, x0 + 1])
        + dy * ((1 - dx) * raster[y0 + 1, x0] + dx * raster[y0 + 1, x0 + 1])
    ).astype(np.float32)

    gray = ring @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    red_green = ring[..., 0] - ring[..., 1]
    blue_green = ring[..., 2] - ring[..., 1]
    angular_gradient = np.abs(gray - np.roll(gray, 1, axis=1))
    radial_gradient = np.abs(np.diff(gray, axis=0, prepend=gray[[0]]))
    texture = angular_gradient + radial_gradient
    foreground = gray > (np.median(raster[0]) + 0.075)

    def cells(channel):
        return channel.reshape(BANDS, RADIAL // BANDS, SECTORS, ANGLE // SECTORS).transpose(0, 2, 1, 3)

    gray_cell = cells(gray)
    edge_cell = cells(texture)
    local = np.stack((
        gray_cell.mean((2, 3)), gray_cell.std((2, 3)),
        cells(red_green).mean((2, 3)), cells(blue_green).mean((2, 3)),
        cells(angular_gradient).mean((2, 3)), cells(radial_gradient).mean((2, 3)),
        edge_cell.max((2, 3)), gray_cell.min((2, 3)), cells(foreground).mean((2, 3)),
    ), axis=-1).astype(np.float32)

    outer = np.where(foreground, RADII, 0).max(axis=0)
    harmonic = np.abs(np.fft.rfft(outer - outer.mean()))[1:9] / ANGLE
    profile = np.concatenate((
        np.median(local[..., 0], axis=1),
        np.median(local[..., 4] + local[..., 5], axis=1),
        np.mean(local[..., 8], axis=1),
        local[..., 8].std(axis=1),
        harmonic,
    )).astype(np.float32)
    return profile, local


def _nearest(patches: np.ndarray, bank: np.ndarray) -> np.ndarray:
    distance_squared = (
        np.einsum("ij,ij->i", patches, patches)[:, None]
        + np.einsum("ij,ij->i", bank, bank)[None, :]
        - 2 * (patches @ bank.T)
    )
    return np.sqrt(np.maximum(distance_squared.min(axis=1), 0))


@dataclass(frozen=True)
class MetalNutBank:
    profile_center: np.ndarray
    profile_scale: np.ndarray
    profile_bank: np.ndarray
    texture_center: np.ndarray
    texture_scale: np.ndarray
    texture_bank: np.ndarray
    profile_unit: float = 1
    texture_unit: float = 1
    variant: str = "hybrid"

    def components(self, image: Image.Image) -> tuple[float, float]:
        profile, local = features(image)
        standardized = (profile - self.profile_center) / self.profile_scale
        profile_score = float(_nearest(standardized[None, :], self.profile_bank)[0])
        patches = (local - self.texture_center[:, None]) / self.texture_scale[:, None]
        distances = np.concatenate([_nearest(patches[i], self.texture_bank[i]) for i in range(BANDS)])
        return profile_score, float(np.quantile(distances, 0.95))

    def score(self, image: Image.Image) -> float:
        return self.combine(*self.components(image))

    def combine(self, profile: float, texture: float) -> float:
        if self.variant == "profile":
            return profile / self.profile_unit
        if self.variant == "texture":
            return texture / self.texture_unit
        if self.variant == "shape_texture":
            return (profile / self.profile_unit + texture / self.texture_unit) / 2
        return max(profile / self.profile_unit, texture / self.texture_unit)

    def arrays(self) -> dict:
        return {
            name: getattr(self, name) for name in (
                "profile_center", "profile_scale", "profile_bank",
                "texture_center", "texture_scale", "texture_bank",
            )
        }

    @classmethod
    def load(cls, artifact, metadata) -> "MetalNutBank":
        dimensions = {
            "profile_center": (PROFILE_FEATURES,), "profile_scale": (PROFILE_FEATURES,),
            "profile_bank": (None, PROFILE_FEATURES),
            "texture_center": (BANDS, TEXTURE_FEATURES), "texture_scale": (BANDS, TEXTURE_FEATURES),
            "texture_bank": (BANDS, None, TEXTURE_FEATURES),
        }
        arrays = {name: artifact[f"metal_v2_{name}"] for name in dimensions}
        for name, expected in dimensions.items():
            array = arrays[name]
            if (
                array.ndim != len(expected)
                or any(size == 0 or (target is not None and size != target)
                       for size, target in zip(array.shape, expected))
                or not np.isfinite(array).all()
                or (name.endswith("_scale") and np.any(array <= 0))
            ):
                raise ValueError(f"Invalid Metal Nut feature array: {name}")
        variant = metadata["variant"]
        units = metadata["profile_unit"], metadata["texture_unit"]
        if variant not in ("profile", "texture", "hybrid", "shape_texture") or not all(
            np.isfinite(unit) and unit > 0 for unit in units
        ):
            raise ValueError("Invalid Metal Nut calibration.")
        return cls(**arrays, profile_unit=units[0], texture_unit=units[1], variant=variant)


def fit(training: Iterable[Image.Image], seed: int) -> MetalNutBank:
    profiles, textures = zip(*(features(image) for image in training))
    profiles = np.stack(profiles)
    textures = np.stack(textures).transpose(1, 0, 2, 3).reshape(BANDS, -1, TEXTURE_FEATURES)
    profile_center = profiles.mean(axis=0)
    profile_scale = np.maximum(profiles.std(axis=0), 0.015)
    texture_center = textures.mean(axis=1)
    texture_scale = np.maximum(textures.std(axis=1), 0.015)
    reference = np.random.default_rng(seed).choice(textures.shape[1], min(768, textures.shape[1]), replace=False)
    return MetalNutBank(
        profile_center, profile_scale, (profiles - profile_center) / profile_scale,
        texture_center, texture_scale,
        (textures[:, reference] - texture_center[:, None]) / texture_scale[:, None],
    )
