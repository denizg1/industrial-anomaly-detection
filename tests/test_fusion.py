import unittest
from decimal import Decimal as D
from types import SimpleNamespace
from unittest.mock import Mock, patch

from factory_vision.domain import Category, CategoryThreshold, UnscorableImage

try:
    from PIL import Image, ImageDraw
    from factory_vision.vision.fusion import FusionModel
except ModuleNotFoundError as exc:
    if exc.name not in ("PIL", "numpy"):
        raise
    FusionModel = None


@unittest.skipIf(FusionModel is None, "Image analysis extras required")
class FusionTests(unittest.TestCase):
    def setUp(self):
        self.c = Category.HAZELNUT
        self.image = Image.new("RGB", (224, 224), (170, 120, 90))
        self.h = SimpleNamespace(base=object(), identifier="hybrid", category_guard=Mock(),
                                 thresholds={self.c: CategoryThreshold(D(1), D(".2"))},
                                 score_with_regions=Mock(return_value=(D(".2"), [])))
        self.cam = SimpleNamespace(identifier="camera",
                                   thresholds={self.c: CategoryThreshold(D(2), D(".1"))},
                                   score_with_regions=Mock(return_value=(D("2.3"), [[112, 112]], 1.0)))
        with patch("factory_vision.camera.fusion_calibration.settings_for",
                   return_value=("fusion-test", dict(self.h.thresholds),
                                 {self.c.value: dict(background="1.2", gain="1", cap=".6",
                                                     tau="1", delta=".2", fixed_tau="1", fixed_delta=".2",
                                                     surface={"dev": {"review": .24, "reject": .32}})})):
            self.model = FusionModel(self.h, self.cam)

    def test_camera_has_weight_without_spot_and_bonus_is_bounded(self):
        initial = self.model.score(self.c, self.image)
        self.cam.score_with_regions.return_value = D("1.6"), [[112, 112]], 1.0
        self.assertLess(self.model.score(self.c, self.image), initial)
        self.cam.score_with_regions.return_value = D("2.3"), [[112, 112]], 1.0
        ImageDraw.Draw(self.image).ellipse((106, 106, 118, 118), fill=(65, 30, 10))
        score, points = self.model.score_with_regions(self.c, self.image)
        self.assertGreater(score, initial)
        # The direct bonus is capped independently of adaptive reweighting.
        from factory_vision.vision.fusion import combine
        def fixed_weight(contrast):
            parts = ("both", D(".2"), [], D("2.3"), [], contrast, [])
            return combine(parts, self.h.thresholds[self.c], self.cam.thresholds[self.c], D(".5"))[0]
        self.assertEqual(fixed_weight(255), fixed_weight(0) + D(".10"))
        self.assertGreater(score, D("1.2"))
        self.assertTrue(points)
        self.cam.score_with_regions.return_value = D("2.3"), [[40, 40]], 1.0
        # The surface scan must also see damage away from the camera peak.
        self.assertEqual(self.model.score(self.c, self.image), score)

    def test_reject_protection_and_guard(self):
        self.assertIs(self.model.category_guard, self.h.category_guard)
        self.assertIsNot(self.model.thresholds, self.h.thresholds)
        self.h.score_with_regions.return_value = (D("1.4"), [[1, 2]])
        score, points = self.model.score_with_regions(self.c, self.image)
        self.assertGreater(score, D("2.1"))
        self.assertEqual(points, [[1, 2]])
        self.cam.score_with_regions.assert_not_called()

    def test_only_geometric_ambiguities_allow_fallback(self):
        for issue in ("category_mismatch", "category_uncertain", "surface_not_visible",
                      "bottle_rim_obscured", "frame_not_isolated", "frame_quality_insufficient",
                      "metal_bore_not_visible"):
            self.h.score_with_regions.side_effect = UnscorableImage(issue)
            with self.assertRaises(UnscorableImage):
                self.model.score(self.c, self.image)
        self.h.score_with_regions.side_effect = UnscorableImage("ambiguous_shell_opening")
        with self.assertRaises(UnscorableImage):
            self.model.score(self.c, self.image)
        self.cam.score_with_regions.assert_not_called()
        ImageDraw.Draw(self.image).rectangle((70, 70, 150, 150), fill="black")
        self.assertEqual(self.model.score_with_regions(self.c, self.image)[1], [[112, 112]])
        self.cam.score_with_regions.assert_called_once()

    def test_weighting_is_bounded_and_category_specific(self):
        from factory_vision.vision.fusion import WEIGHTS, combine
        def score(c):
            return combine(("both", D(".1"), [], D("100000"), [[1, 2]], 0, []),
                           self.h.thresholds[self.c], self.cam.thresholds[self.c], WEIGHTS[c])[0]
        self.assertLess(score(Category.BOTTLE), score(Category.HAZELNUT))
        self.assertLess(score(Category.HAZELNUT), score(Category.METAL_NUT))
        self.assertLess(score(Category.METAL_NUT), 2)

    def test_broad_shift_is_discounted_but_peak_survives(self):
        def score(peak, median):
            self.cam.score_with_regions.return_value = D(peak), [[112, 112]], median
            return self.model.score(self.c, self.image)
        self.assertLess(score("2.3", 1.8), score("2.3", 1.2))
        self.assertEqual(score("2.3", 1.8), score("2.3", 2.1))
        self.assertGreater(score("3.2", 1.8), score("2.3", 1.8))

    def test_shell_scan_rejects_border_and_finds_off_peak_pit(self):
        from factory_vision.vision.fusion_surface import surface
        image = Image.new("RGB", (448, 448), (15, 15, 15))
        draw = ImageDraw.Draw(image)
        draw.ellipse((30, 30, 418, 418), fill=(175, 105, 50))
        before, _ = surface(self.c, image, None)
        draw.ellipse((128, 225, 153, 250), fill=(20, 10, 5))
        after, points = surface(self.c, image, None)
        self.assertLess(before, .1)
        self.assertGreater(after, .4)
        self.assertAlmostEqual(points[0][0], 140, delta=14)
        self.assertAlmostEqual(points[0][1], 237, delta=14)

    def test_collar_is_rotation_invariant_and_responds_to_lost_ridge(self):
        from factory_vision.vision.fusion_surface import surface, surface_evidence
        c = Category.METAL_NUT
        im = Image.new("RGB", (224, 224), (120, 120, 120))
        draw = ImageDraw.Draw(im)
        draw.ellipse((86, 86, 138, 138), fill="black")
        flat, _ = surface(c, im, None)
        draw.ellipse((72, 72, 152, 152), outline="white", width=6)
        ridge, points = surface(c, im, None)
        rotated, _ = surface(c, im.transpose(Image.Transpose.ROTATE_90), None)
        self.assertEqual(len(points), 4)
        import json
        from importlib.resources import files
        data = json.loads(files("factory_vision.camera").joinpath("fusion_thresholds.json").read_text())
        bands = {"dev": dict(pair["guarded"]["metal_nut"]["surface"]["dev"], center=ridge)
                 for key, pair in data["pairs"].items() if "-raw-" in key}
        self.assertLess(surface_evidence(c, rotated, bands), 0)
        self.assertGreater(surface_evidence(c, flat, bands), 1)
        self.assertIsNone(surface_evidence(c, None, bands))

    def test_fixed_metal_reject_is_never_silently_passed(self):
        from factory_vision.vision.fusion import guarded_score
        c = Category.METAL_NUT
        profile = dict(self.model.profiles[self.c.value], fixed_tau=".6", fixed_delta=".05",
                       surface={"dev": dict(review=.2, reject=.3, center=[1.]*27),
                                "normal": dict(review=.2, reject=.3, center=[0.]*27)})
        parts = ("both", D(".2"), [], D("2.3"), [[5, 6]], 0, [], 1.8)
        with patch("factory_vision.vision.fusion_surface.surface", return_value=([1.]*27, [])):
            score, _ = guarded_score(c, parts, self.h.thresholds[self.c],
                                     self.cam.thresholds[self.c], profile, self.image, None)
        self.assertGreaterEqual(score, D(".8"))

    def test_shell_hole_is_local_masked_and_pass_only(self):
        from factory_vision.vision.shell_hole import shell_hole
        image = self.image.copy()
        ImageDraw.Draw(image).ellipse((94, 94, 106, 106), fill=(8, 8, 8))
        self.assertEqual(shell_hole(image), [100, 100])
        mask = Image.new("L", image.size, 255)
        ImageDraw.Draw(mask).rectangle((0, 0, 108, 224), fill=0)
        self.assertIsNone(shell_hole(image, mask))
        with patch("factory_vision.vision.fusion.guarded_score") as base:
            base.return_value = D(".6"), []
            score, points = self.model.score_with_regions(self.c, image)
            self.assertGreater(score, D("1.2"))
            self.assertEqual(points, [[100, 100]])
            self.assertEqual(self.model.score_foreground(self.c, image, mask), D(".6"))
            for score in (D(".8"), D("1.1"), D("1.5")):
                base.return_value = score, [[10, 12]]
                self.assertEqual(self.model.score_with_regions(self.c, image), base.return_value)

    def test_shell_views_are_track_local_and_category_checked(self):
        image = self.image.copy()
        ImageDraw.Draw(image).ellipse((105, 105, 119, 119), fill=(8, 8, 8))
        log = {}
        scoped = self.model.for_shell([(8, image, None)], None, log)
        with patch("factory_vision.vision.fusion.guarded_score", return_value=(D(".6"), [])):
            score, points = scoped.score_with_regions(self.c, self.image)
            self.assertGreater(score, D("1.2"))
            self.assertEqual(points, [])
            self.assertEqual(log, {"frame": 8, "center": [112, 112]})
            self.assertEqual(self.model.score(self.c, self.image), D(".6"))
            self.h.category_guard.side_effect = UnscorableImage("category_mismatch")
            self.assertEqual(scoped.score(self.c, self.image), D(".6"))
            override = CategoryThreshold(D(".65"), D(".1"))
            self.assertEqual(self.model.for_shell([], override).score(self.c, image), D(".6"))

    def test_replay_uses_extra_opening_only_for_selected_stage(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from factory_vision.camera.captures import save_capture
        from factory_vision.camera.belt_replay import compare_evidence
        from factory_vision.camera.frame_selection import Candidate

        mask = Image.new("L", self.image.size, 255)
        other = self.image.copy()
        ImageDraw.Draw(other).ellipse((105, 105, 119, 119), fill=(8, 8, 8))
        first = Candidate(self.image, mask, 1, 0, 0, 1.)
        extra = Candidate(other, mask, 2, 1000, 0, .9)
        evidence = dict(model_id=self.model.identifier, tau=1, delta=.2, shell_frames=[2],
                        first=dict(offset_ms=0), selection_ms=1, inference_ms=10,
                        timing=dict(conveyor_speed_m_s="1", distance_to_rejector_m="1",
                                    processing_time_s="0", actuator_time_s=".03", safety_margin_s=".01"))
        with TemporaryDirectory() as tmp, patch("factory_vision.vision.fusion.guarded_score",
                                                return_value=(D(".6"), [])):
            record = save_capture(Path(tmp), self.image, self.c, "video", "nut",
                                  analysis_box=(0, 0, 224, 224), evidence=(evidence, first, first, extra))
            rows = compare_evidence(Path(tmp)/"nut", record, evidence, self.model)
            self.assertEqual([r["decision"] for r in rows], ["PASS", "PASS", "REJECT", "REJECT"])
