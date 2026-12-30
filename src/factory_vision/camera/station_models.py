"""Load the published station profiles only when no local model is configured."""
import hashlib
import json
import sys
from http.client import HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from urllib.parse import urlsplit

RELEASE = "station-models-v1"
BASE = f"https://github.com/denizg1/industrial-anomaly-detection/releases/download/{RELEASE}/"
CAMERA = "patchcore_camera_bottle_palette.banks.npz"
ORIGINAL = "patchcore.banks.npz"
BACKBONE = "resnet18-f37072fd.pth"


def _verified_file(path, url, size, digest, offline):
    if path.is_file() and path.stat().st_size == size:
        if hashlib.sha256(path.read_bytes()).hexdigest() == digest:
            return path
    if offline:
        raise OSError(f"Missing or invalid cached model file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {path.name} from {urlsplit(url).hostname} ...", file=sys.stderr, flush=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        temp = Path(folder) / path.name
        checksum = hashlib.sha256()
        with urlopen(url, timeout=60) as response, temp.open("wb") as out:
            if urlsplit(response.geturl()).scheme != "https":
                raise OSError("Insecure model redirect")
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                if out.tell() + len(chunk) > size:
                    raise OSError(f"Oversized download: {path.name}")
                checksum.update(chunk)
                out.write(chunk)
        if temp.stat().st_size != size or checksum.hexdigest() != digest:
            raise OSError(f"Model verification failed: {path.name}")
        temp.replace(path)
        return path


def released_models(model_dir, offline=False):
    from importlib.util import find_spec
    if any(find_spec(name) is None for name in ("numpy", "torch", "torchvision")):
        print("Station profiles require pip install -e '.[patchcore]'.", file=sys.stderr)
        return None, None
    import numpy as np
    from ..vision.patchcore_model import WEIGHTS_SHA256, PatchCore

    cache = model_dir / RELEASE
    try:
        banks = [
            _verified_file(cache / CAMERA, BASE + CAMERA, 22084477,
                           "ff42fa903726f5a701ed8ac4d858fe1262793aa89cbe52d3ec07bc616e242b95", offline),
            _verified_file(cache / ORIGINAL, BASE + ORIGINAL, 3935919,
                           "75afa64bc57ad2f10fa43aaeb0b0ed27a357147025952d6f035406442b2edfbb", offline),
        ]
        weights = _verified_file(cache / BACKBONE, "https://download.pytorch.org/models/" + BACKBONE,
                                 46830571, WEIGHTS_SHA256, offline)
    except (OSError, HTTPException) as error:
        print(f"Station models unavailable: {error}. Restart to retry. Dashboard remains available.",
              file=sys.stderr)
        return None, None

    backbone = np.frombuffer(weights.read_bytes(), dtype=np.uint8)

    def load(path):
        with np.load(path, allow_pickle=False) as bank:
            arrays = {key: bank[key] for key in bank.files if key.endswith("_vectors")}
            arrays["backbone_weights"] = backbone
            return PatchCore.load(arrays, json.loads(bank["metadata"].item()))

    return tuple(load(path) for path in banks)
