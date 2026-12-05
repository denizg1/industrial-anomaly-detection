import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

try:
    import numpy as np
    from PIL import Image
except ModuleNotFoundError:
    Image = None


@unittest.skipIf(Image is None, "install the analysis extra to test live threshold settings")
class ThresholdSettingsTests(unittest.TestCase):
    @contextmanager
    def station(self, root, identifier):
        from factory_vision.domain import Category
        from factory_vision.vision.baseline import FEATURE_COUNT, VERSION

        artifact = root / f"{identifier}.npz"
        arrays = {}
        categories = {}
        for category in Category:
            arrays[f"{category.value}_center"] = np.zeros(FEATURE_COUNT, dtype=np.float32)
            arrays[f"{category.value}_scale"] = np.ones(FEATURE_COUNT, dtype=np.float32)
            arrays[f"{category.value}_vectors"] = np.zeros((1, FEATURE_COUNT), dtype=np.float32)
            categories[category.value] = {"tau": 2, "delta": 0.01}
        np.savez(artifact, **arrays, metadata=json.dumps({
            "version": VERSION, "identifier": identifier,
            "manifest_sha256": "fixture", "categories": categories,
        }))
        src = Path(__file__).resolve().parents[1] / "src"
        with subprocess.Popen(
            [sys.executable, "-m", "factory_vision.camera.server", "--port", "0",
             "--output", str(root / "frames"), "--model", str(artifact), "--distance-m", "20"],
            env={**os.environ, "PYTHONPATH": str(src)}, stdout=subprocess.PIPE, text=True,
        ) as process:
            try:
                yield process.stdout.readline().strip().removeprefix("Capture station: ")
            finally:
                process.terminate()

    def request(self, origin, path, *, body=None, media_type="application/json"):
        headers = {"Origin": origin, "Content-Type": media_type}
        data = json.dumps(body).encode() if isinstance(body, dict) else body
        with urlopen(Request(origin + path, data=data, headers=headers), timeout=5) as reply:
            return json.load(reply)

    def test_operator_threshold_changes_routing_persist_and_are_model_specific(self):
        picture = BytesIO()
        Image.new("RGB", (24, 12), "blue").save(picture, "JPEG")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.station(root, "model-a") as origin:
                before = self.request(origin, "/api/thresholds")
                self.assertFalse(before["categories"]["bottle"]["custom"])
                edit = {"model_id": "model-a", "category": "bottle", "tau": "0,10", "delta": "0,02"}
                edit_result = self.request(origin, "/api/thresholds", body=edit)["categories"]
                self.assertEqual(edit_result["bottle"]["review_max"], "0.12")
                self.assertFalse(edit_result["metal_nut"]["custom"])
                with self.assertRaises(HTTPError) as rejected:
                    self.request(origin, "/api/thresholds", body={**edit, "delta": "-0.1"})
                self.assertEqual(rejected.exception.code, 400)
            with self.station(root, "model-b") as origin:
                other = self.request(origin, "/api/thresholds")["categories"]["bottle"]
                self.assertFalse(other["custom"])
                with self.assertRaises(HTTPError) as stale:
                    self.request(origin, "/api/thresholds", body=edit)
                self.assertEqual(stale.exception.code, 409)
            with self.station(root, "model-a") as origin:
                self.assertTrue(self.request(origin, "/api/thresholds")["categories"]["bottle"]["custom"])
                self.request(origin, "/api/capture/file?category=bottle", body=picture.getvalue(), media_type="image/jpeg")
                reset = self.request(origin, "/api/thresholds", body={
                    "model_id": "model-a", "category": "bottle", "reset": True,
                })
                self.assertFalse(reset["categories"]["bottle"]["custom"])
                self.request(origin, "/api/capture/file?category=bottle", body=picture.getvalue(), media_type="image/jpeg")
                newest, previous = self.request(origin, "/api/results")["records"]
                self.assertEqual((previous["tau"], previous["delta"], previous["decision"]), (0.10, 0.02, "REJECT"))
                self.assertEqual(previous["baseline_decision"], "REJECT")
                self.assertEqual((newest["tau"], newest["decision"], newest["baseline_decision"]), (2, "PASS", "PASS"))
