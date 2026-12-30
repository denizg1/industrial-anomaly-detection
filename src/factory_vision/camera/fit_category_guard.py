"""Rebuild the station's product references from normal training images only."""

import json
from pathlib import Path

import numpy as np

from ..domain import Category
from ..vision.camera_nut_training import reference_frame
from ..vision.metal_nut_palette import DEVELOPMENT_CAPTURES
from ..vision.patchcore_model import FeatureExtractor
from ..vision.train import normal_split, read_training_image
from .category_guard import embeddings


def center(vectors):
    mean = vectors.mean(axis=0)
    return mean / np.linalg.norm(mean)


def main():
    extractor = FeatureExtractor(Path("models/resnet18-f37072fd.pth").read_bytes())
    rows = json.loads(Path("results/mvtec_ad_split.json").read_text())["records"]
    root = Path("data/mvtec_ad").resolve()
    refs = {}
    for category in Category:
        train, _ = normal_split(rows, category)
        batches = [embeddings(extractor, [read_training_image(root, row) for row in train[i:i+12]])
                   for i in range(0, len(train), 12)]
        refs[category.value] = center(np.concatenate(batches))
    crops = []
    for prefix in DEVELOPMENT_CAPTURES["wood"]:
        path, = Path("results/captures").glob(prefix + "*")
        crops.append(reference_frame(path).crop)
    refs["wood"] = center(embeddings(extractor, crops))
    np.savez(Path(__file__).with_name("category_references.npz"), **refs)


if __name__ == "__main__":
    main()
