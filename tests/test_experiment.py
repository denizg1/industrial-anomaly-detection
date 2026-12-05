import hashlib
import json
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

from factory_vision.camera.experiments import ExperimentInputs
from factory_vision.domain import Category, CategoryThreshold, TimingParameters
from factory_vision.experiment import _observe, export, run


class SharedExperimentTests(unittest.TestCase):
    def test_replay_pairs_capacity_scenarios_without_loading_images_or_weights(self):
        records = [
            {"product_id": f"P{index}", "category": category.value, "image_path": f"{category.value}/test/good/{index}.png",
             "partition": "final_test", "original_split": "test", "ground_truth": "normal"}
            for index, category in enumerate(Category)
        ]
        config = {
            "seed": 42, "warmup_per_category": 0, "review_capacity_ratios": [0.05, 0.10, 0.20],
            "scenarios": [{"name": "paired", "speed_m_s": 1, "distance_m": 0.3, "injection_interval_s": 0.1,
                           "actuator_s": 0.03, "safety_s": 0.01, "processing_times_s": [0.05, 0.08, 0.10]}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"records": records}))
            settings = root / "config.json"
            settings.write_text(json.dumps(config))
            scores = {
                "schema_version": 1, "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
                "model_id": "test-bank", "model_sha256": "test-digest", "host": {}, "warmup_per_category": {},
                "thresholds": {category.value: {"tau": "0.60", "delta": "0.05"} for category in Category},
                "observations": {
                    row["product_id"]: {
                        **{key: row[key] for key in ("product_id", "category", "image_path")},
                        "score": "0.56", "error": None, "inference_ms": 2.0, "decision_ms": 4.0, "read_ms": 1.0,
                    }
                    for row in records
                },
            }
            snapshot = root / "scores.json"
            snapshot.write_text(json.dumps(scores))
            with patch("factory_vision.experiment._observe", side_effect=AssertionError("Unexpected inference")):
                report = run(root / "missing-data", manifest, root / "missing-model", settings, snapshot)
                repeated = run(root / "missing-data", manifest, root / "missing-model", settings, snapshot)
            self.assertEqual(report, repeated)
            self.assertEqual(len(report["scenarios"]), 3)
            traces = [
                [(row["product_id"], row["score"], row["decision_s"]) for row in result["products"]]
                for result in report["scenarios"].values()
            ]
            self.assertEqual(traces, [traces[0]] * 3)
            self.assertTrue(all(len(result["routing"]) == 4 for result in report["scenarios"].values()))
            inputs = ExperimentInputs(manifest, settings, snapshot)
            self.assertEqual(len(inputs.catalog()["mvtec"]), 3)
            with patch("factory_vision.experiment._observe", side_effect=AssertionError("Unexpected inference")):
                single = inputs.compare("mvtec", "paired")
            self.assertEqual((single["source"], single["scenario"]), ("mvtec", "paired"))
            self.assertEqual(single["products"], report["scenarios"]["paired"]["products"])
            self.assertEqual(single["metadata"]["model_id"], "test-bank")
            exported = root / "report"
            export(report, exported)
            self.assertEqual(json.loads((exported / "scores.json").read_text()), scores)
            manifest.write_text(manifest.read_text() + "\n")
            with self.assertRaisesRegex(ValueError, "do not match"):
                run(root, manifest, root, settings, snapshot)

    def test_image_score_is_computed_once_for_the_four_latency_measurements(self):
        try:
            from PIL import Image
        except ModuleNotFoundError:
            self.skipTest("Pillow is required for local image scoring")
        from unittest.mock import Mock

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            image = root / "part.png"
            Image.new("RGB", (16, 16), "white").save(image)
            item = {"product_id": "P1", "category": "bottle", "image_path": "part.png",
                    "ground_truth": "anomalous", "sha256": hashlib.sha256(image.read_bytes()).hexdigest()}
            model = Mock()
            model.thresholds = {Category.BOTTLE: CategoryThreshold(Decimal("2"), Decimal("0.1"))}
            model.score.return_value = Decimal("2.05")
            timing = TimingParameters(Decimal(1), Decimal("0.3"), Decimal(0), Decimal("0.03"), Decimal("0.01"))
            observed = _observe(root, item, model, timing)
            model.score.assert_called_once()
            self.assertEqual(observed.score, Decimal("2.05"))
            self.assertEqual(set(observed.decision_by_policy_ms), {"M1", "M2", "M3", "M4"})
            self.assertTrue(all(value >= observed.inference_ms for value in observed.decision_by_policy_ms.values()))
