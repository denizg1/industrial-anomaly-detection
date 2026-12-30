import json
import unittest
from decimal import Decimal
from importlib.resources import files
from types import SimpleNamespace

from factory_vision.camera.profile_thresholds import bind_profiles, station_profiles
from factory_vision.domain import Category, CategoryThreshold


class CameraCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(files("factory_vision.camera").joinpath("camera_thresholds.json").read_text())
        self.models = {
            key: SimpleNamespace(identifier=key, manifest_sha256=self.data["manifest_sha256"], thresholds={})
            for key in self.data["models"]
        }

    def test_help_exits_before_loading_models(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from unittest.mock import patch
        try:
            from factory_vision.camera import calibrate_profiles
        except ModuleNotFoundError as error:
            if error.name not in ("numpy", "PIL"):
                raise
            self.skipTest("Image analysis extras required")

        with patch.object(calibrate_profiles, "load_model") as load_model, redirect_stdout(StringIO()):
            with self.assertRaises(SystemExit) as result:
                calibrate_profiles.main(["--help"])
            self.assertEqual(result.exception.code, 0)
            load_model.assert_not_called()

    def test_station_profiles_have_isolated_filter_settings(self):
        try:
            import factory_vision.vision.fusion
        except ModuleNotFoundError as exc:
            if exc.name not in ("PIL", "numpy"):
                raise
            self.skipTest("Image analysis extras required")
        hybrid = next(v for k, v in self.models.items() if k.startswith("hybrid-"))
        hybrid.hybrid = hybrid.aligned_bottle = True
        hybrid.base = next(v for k, v in self.models.items() if k.startswith("camera-"))
        original = next(v for k, v in self.models.items() if k.startswith("patchcore-"))
        profiles = station_profiles(hybrid, original)
        self.assertEqual(len({m.identifier for pair in profiles.values() for m in pair}), 8)
        for i, fusion in enumerate(profiles["fusion"]):
            self.assertIs(fusion.camera, profiles["configured_unaligned"][i])
            self.assertIs(fusion.fracture, profiles["configured"][i])
            self.assertIsNot(fusion.thresholds, fusion.fracture.thresholds)
            self.assertNotEqual(fusion.thresholds, fusion.fracture.thresholds)
            self.assertTrue(fusion.identifier.startswith("fv-fusion-v2-"))
            self.assertEqual(set(fusion.thresholds), set(Category))
        for raw, filtered in profiles.values():
            self.assertIsNot(raw.thresholds, filtered.thresholds)
            for category in Category:
                for profile in (raw, filtered):
                    t = profile.thresholds[category]
                    self.assertGreater(t.tau, t.delta)
                    self.assertGreater(t.delta, 0)
        for category in Category:
            raw, filtered = profiles["configured"]
            self.assertNotEqual(raw.thresholds[category].tau, filtered.thresholds[category].tau)
        self.assertFalse(hybrid.thresholds)

    def test_reject_mismatched_manifest_and_preserve_unrelated_models(self):
        model = next(iter(self.models.values()))
        model.manifest_sha256 = "other"
        with self.assertRaises(ValueError):
            bind_profiles(model, self.data)
        model.identifier = "unrelated"
        self.assertEqual(bind_profiles(model, self.data), (model, model))

    def test_hybrid_calibration_does_not_count_unscored_frames_as_zeros(self):
        try:
            from factory_vision.camera.calibrate_profiles import fit_profiles
        except ModuleNotFoundError:
            self.skipTest("Image analysis extras required")
        model = SimpleNamespace(identifier="test", thresholds={
            Category.BOTTLE: CategoryThreshold(Decimal(".95"), Decimal(".15"))
        })
        rows = [[.6, .7]] * 21 + [[None, .8]]
        data = {"manifest_sha256": "test", "scores": {"test": {"bottle": rows}}}
        scene = {"manifest_sha256": "test", "scores": {}}
        result = fit_profiles(data, scene, model)["models"]["test"]
        self.assertEqual(result["raw"]["bottle"]["scored"], 21)
        self.assertEqual(result["filtered"]["bottle"]["scored"], 22)
        self.assertNotEqual(result["raw"]["bottle"]["tau"], result["filtered"]["bottle"]["tau"])
        rows.extend([[None, None]] * 20)
        with self.assertRaises(ValueError):
            fit_profiles(data, scene, model)
