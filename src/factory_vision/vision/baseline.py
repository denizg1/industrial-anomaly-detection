"""A compact RGB patch nearest-neighbor baseline."""

import json
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import BinaryIO, Union

import numpy as np
from PIL import Image

from ..domain import Category, CategoryThreshold
from .archive_models import FastenerArchiveBank
from .metal_nut import MetalNutBank


VERSION = "rgb-patch-knn-v1"
GRID = 8
PATCH = 16
FEATURE_COUNT = 12


def descriptors(image: Image.Image) -> np.ndarray:
    size = GRID * PATCH
    pixels = np.asarray(
        image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR),
        dtype=np.float32,
    ) / 255
    patches = pixels.reshape(GRID, PATCH, GRID, PATCH, 3).transpose(0, 2, 1, 3, 4)
    features = np.concatenate(
        (
            patches.mean(axis=(2, 3)),
            patches.std(axis=(2, 3)),
            np.abs(np.diff(patches, axis=2)).mean(axis=(2, 3)),
            np.abs(np.diff(patches, axis=3)).mean(axis=(2, 3)),
        ),
        axis=2,
    )
    return features.reshape(GRID * GRID, FEATURE_COUNT)


@dataclass(frozen=True)
class PatchBank:
    center: np.ndarray
    scale: np.ndarray
    vectors: np.ndarray

    def score(self, image: Image.Image) -> float:
        patches = (descriptors(image) - self.center) / self.scale
        distances_squared = (
            np.einsum("ij,ij->i", patches, patches)[:, None]
            + np.einsum("ij,ij->i", self.vectors, self.vectors)[None, :]
            - 2 * (patches @ self.vectors.T)
        )
        return float(np.sqrt(np.maximum(distances_squared.min(axis=1).max(), 0)))


@dataclass(frozen=True)
class Baseline:
    identifier: str
    manifest_sha256: str
    banks: dict[Category, Union[PatchBank, MetalNutBank, FastenerArchiveBank]]
    thresholds: dict[Category, CategoryThreshold]

    @classmethod
    def load(cls, source: Union[Path, BinaryIO]) -> "Baseline":
        with np.load(source, allow_pickle=False) as artifact:
            metadata = json.loads(artifact["metadata"].item())
            if metadata["version"] != VERSION:
                raise ValueError(f"Unsupported image model version {metadata['version']}")
            banks = {}
            thresholds = {}
            for category in Category:
                prefix = category.value
                center = artifact[f"{prefix}_center"]
                scale = artifact[f"{prefix}_scale"]
                vectors = artifact[f"{prefix}_vectors"]
                if (
                    center.shape != (FEATURE_COUNT,) or scale.shape != (FEATURE_COUNT,)
                    or vectors.ndim != 2 or vectors.shape[1] != FEATURE_COUNT
                    or not len(vectors) or np.any(scale <= 0)
                    or not all(np.isfinite(array).all() for array in (center, scale, vectors))
                ):
                    raise ValueError(f"Invalid patch bank for {prefix}")
                calibration = metadata["categories"][prefix]
                banks[category] = PatchBank(center, scale, vectors)
                thresholds[category] = CategoryThreshold(
                    Decimal(str(calibration["tau"])), Decimal(str(calibration["delta"]))
                )
            if "metal_nut_upgrade" in metadata:
                banks[Category.METAL_NUT] = MetalNutBank.load(artifact, metadata["metal_nut_upgrade"])
            if "fastener_archive" in metadata:
                banks[Category.METAL_NUT] = FastenerArchiveBank.load(artifact, metadata["fastener_archive"])
        return cls(metadata["identifier"], metadata["manifest_sha256"], banks, thresholds)

    def score(self, category: Category, image: Image.Image) -> Decimal:
        return Decimal(str(self.banks[category].score(image)))
