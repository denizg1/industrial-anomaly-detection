"""Load local anomaly model artifacts used by the station and experiment."""

import json

import numpy as np


def load_model(source):
    from .baseline import Baseline
    from .patchcore_model import VERSION, PatchCore

    with np.load(source, allow_pickle=False) as artifact:
        metadata = json.loads(artifact["metadata"].item())
        if metadata["version"] == VERSION:
            return PatchCore.load(artifact, metadata)
    if hasattr(source, "seek"):
        source.seek(0)
    return Baseline.load(source)


class RegionScorer:
    """Expose the same score for inspection, foreground and localization calls."""

    def score(self, category, image):
        return self.score_with_regions(category, image)[0]

    def score_foreground(self, category, image, mask):
        return self.score_with_regions(category, image, mask)[0]
