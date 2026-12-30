"""Export only inference data for a station release. Never copy capture metadata."""
import argparse
import json
from pathlib import Path

import numpy as np


def export(source, destination):
    with np.load(source, allow_pickle=False) as data:
        original = json.loads(data["metadata"].item())
        metadata = {key: original[key] for key in (
            "identifier", "manifest_sha256", "version", "weights_sha256", "color_profile"
        ) if key in original}
        if "bottle_palette" in original:
            metadata["bottle_palette"] = {"base_identifier": original["bottle_palette"]["base_identifier"]}
        metadata["categories"] = {}
        arrays = {}
        for category in ("metal_nut", "hazelnut", "bottle"):
            metadata["categories"][category] = {
                k: original["categories"][category][k] for k in ("tau", "delta")
            }
            key = category + "_vectors"
            vectors = data[key]
            if vectors.dtype != np.float32 or vectors.ndim != 2 or vectors.shape[1] != 384:
                raise ValueError(key)
            arrays[key] = vectors
        with destination.open("xb") as output:
            np.savez_compressed(output, metadata=json.dumps(metadata, sort_keys=True), **arrays)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name in ("patchcore", "patchcore_camera_bottle_palette"):
        export(Path("models", name + ".npz"), args.output / (name + ".banks.npz"))
