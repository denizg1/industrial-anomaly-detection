"""Verify an isolated camera product before computing any anomaly score."""

from functools import lru_cache
from importlib.resources import files
from io import BytesIO

import numpy as np
from PIL import Image

from ..domain import Category, UnscorableImage


CATEGORIES = tuple(Category)
MIN_SIMILARITY = .52
MIN_MARGIN = .025
WOOD_MATCH = .78


def embeddings(extractor, images):
    """Use the existing frozen ResNet without the anomaly profile's color correction."""
    from torchvision.transforms.functional import normalize, to_tensor

    torch = extractor.torch
    model = extractor.backbone
    prep = extractor.preprocess
    with torch.inference_mode():
        batch = torch.stack([
            to_tensor(image.convert("RGB").resize((128, 128), Image.Resampling.BILINEAR))
            for image in images
        ])
        batch = normalize(batch, prep.mean, prep.std)
        x = model.maxpool(model.relu(model.bn1(model.conv1(batch))))
        x = model.layer4(model.layer3(model.layer2(model.layer1(x))))
        return torch.nn.functional.normalize(model.avgpool(x).flatten(1)).numpy()


@lru_cache(maxsize=1)
def references():
    data = files(__package__).joinpath("category_references.npz").read_bytes()
    with np.load(BytesIO(data), allow_pickle=False) as bank:
        return np.stack([bank[c.value] for c in CATEGORIES]), bank["wood"]


def verify_category(extractor, category, image):
    query = embeddings(extractor, [image])[0]
    centers, wood = references()
    similarity = centers @ query
    # A separate reference covers metal on wood, which resembles glass in the archive.
    local = float(wood @ query)
    metal = CATEGORIES.index(Category.METAL_NUT)
    if local >= WOOD_MATCH:
        similarity[metal] = max(local, similarity[metal])
    order = similarity.argsort()
    best, second = order[-1], order[-2]
    if (not np.isfinite(similarity).all() or similarity[best] < MIN_SIMILARITY
            or similarity[best] - similarity[second] < MIN_MARGIN):
        raise UnscorableImage("category_uncertain")
    if CATEGORIES[best] != category:
        raise UnscorableImage("category_mismatch")
