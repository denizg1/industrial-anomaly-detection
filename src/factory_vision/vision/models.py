"""Load local anomaly model artifacts used by the station and experiment."""

import json

import numpy as np


def load_model(source):
    from .baseline import Baseline
    from .patchcore import VERSION, PatchCore

    with np.load(source, allow_pickle=False) as artifact:
        metadata = json.loads(artifact["metadata"].item())
        if metadata["version"] == VERSION:
            return PatchCore.load(artifact, metadata)
    if hasattr(source, "seek"):
        source.seek(0)
    return Baseline.load(source)
