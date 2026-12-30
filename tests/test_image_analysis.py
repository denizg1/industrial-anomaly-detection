import hashlib
import json
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from time import perf_counter_ns

from factory_vision.domain import Category, CategoryThreshold, TimingParameters
from factory_vision.inspection import inspect
from factory_vision.results import InspectionLog
from factory_vision.vision.train import train

try:
    import numpy
    from PIL import Image
except ModuleNotFoundError:
    Image = None


@unittest.skipIf(Image is None, "install the analysis extra to test image scoring")
class ImageAnalysisTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_retired_fastener_model_cannot_fall_back_to_rgb_scoring(self):
        from factory_vision.vision.baseline import Baseline, VERSION

        path = self.root / "legacy.npz"
        metadata = {"version": VERSION, "fastener_archive": {"profile": "retired"}}
        numpy.savez(path, metadata=json.dumps(metadata))
        with self.assertRaisesRegex(ValueError, "Unsupported legacy fastener model"):
            Baseline.load(path)

    def test_model_fits_and_calibrates_without_opening_final_test_images(self):
        from factory_vision.vision.baseline import Baseline

        rows = []
        for shade, category in enumerate(Category, 1):
            for partition, index in (("train", 0), ("train", 1), ("validation", 2)):
                relative = f"{category.value}/train/good/{index}.png"
                path = self.root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (32, 32), (shade * 42 + index, 55, 62)).save(path)
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                rows.append({
                    "category": category.value, "partition": partition,
                    "image_path": relative, "original_split": "train",
                    "ground_truth": "normal", "sha256": digest, "rgb_sha256": digest,
                })
            rows.append({"category": category.value, "partition": "final_test", "image_path": "missing.png"})
        manifest = self.root / "manifest.json"
        manifest.write_text(json.dumps({"records": rows}), encoding="utf-8")
        output = self.root / "baseline.npz"
        metadata = train(self.root, manifest, output)
        model = Baseline.load(output)
        self.assertEqual(model.identifier, metadata["identifier"])
        for shade, category in enumerate(Category, 1):
            normal = Image.new("RGB", (32, 32), (shade * 42, 55, 62))
            anomaly = Image.new("RGB", (32, 32), (245, 230, 230))
            threshold = model.thresholds[category].tau
            self.assertLess(model.score(category, normal), threshold)
            self.assertGreater(model.score(category, anomaly), threshold)

    def test_inference_failure_is_logged_as_review(self):
        class FailingModel:
            identifier = "test"
            thresholds = {Category.BOTTLE: CategoryThreshold(Decimal("1"), Decimal("0.1"))}

            def score(self, category, image):
                raise RuntimeError("camera model failure")

        conveyor = TimingParameters(*(Decimal(value) for value in ("1", "0.25", "0", "0.03", "0.01")))
        row = inspect(
            "product", Category.BOTTLE, "android", Image.new("RGB", (3, 3)),
            perf_counter_ns(), 1.0, conveyor, FailingModel(),
        )
        path = self.root / "inspections.sqlite3"
        InspectionLog(path).add(row)
        report = InspectionLog(path).recent()
        self.assertEqual(report["counts"], {"PASS": 0, "REJECT": 0, "REVIEW": 1})
        record = report["records"][0]
        self.assertEqual(record["error"], "inference_failure")
        self.assertEqual(record["error_detail"], "camera model failure")
        self.assertIsNone(record["score"])
