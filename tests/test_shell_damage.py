import unittest
from decimal import Decimal
from unittest.mock import patch
from factory_vision.domain import CategoryThreshold, UnscorableImage

try:
    import numpy as np
    from PIL import Image, ImageDraw
    from factory_vision.camera.shell_damage import local_damage, strengthen
    from factory_vision.camera.shell_camera import NUT, ShellCamera
except ModuleNotFoundError as exc:
    if exc.name not in ("numpy", "PIL"):
        raise
    np = None


@unittest.skipIf(np is None, "Analysis dependencies required")
class DamageTests(unittest.TestCase):
    def setUp(self):
        self.band = CategoryThreshold(Decimal("2.1"), Decimal("0.1"))
        self.shell = Image.new("RGB", (224, 224), "sienna")
        self.hole = self.shell.copy()
        ImageDraw.Draw(self.hole).ellipse((105, 105, 119, 119), fill="black")

    def test_hole_respects_mask_and_existing_reject(self):
        self.assertEqual(local_damage(self.hole)[0], "hole")
        self.assertLess(local_damage(self.hole, Image.new("L", self.hole.size))[1], .4)
        score, points = strengthen(self.hole, None, self.band, Decimal(1), [])
        self.assertGreater(score, Decimal("2.2"))
        self.assertAlmostEqual(points[0][0], 112, delta=2)
        self.assertEqual(strengthen(self.hole, None, self.band, Decimal(3), []), (Decimal(3), []))

    def test_crack_and_soft_shadow(self):
        crack = self.shell.copy()
        ImageDraw.Draw(crack).line((70, 110, 154, 110), fill="black", width=4)
        self.assertGreaterEqual(local_damage(crack)[1], .48)
        shadow = self.shell.copy()
        ImageDraw.Draw(shadow).rectangle((0, 0, 110, 223), fill=(65, 30, 10))
        self.assertLess(local_damage(shadow)[1], .4)

    def test_other_view_never_marks_primary_image_or_mutates_scorer(self):
        from types import SimpleNamespace
        prior = SimpleNamespace(thresholds={}, identifier="test", manifest_sha256="test",
            extractor=SimpleNamespace(patches=lambda _: np.ones((1,16,1))),
            _patch_center_axes=lambda size,n: (np.arange(n),np.arange(n)))
        model = ShellCamera(prior, SimpleNamespace(nearest_squared=lambda p: np.ones(len(p))), self.band, "test")
        with patch("factory_vision.camera.shell_camera.shell_mask", return_value=None):
            log = {}
            scoped = model.for_shell([(5,self.hole,None)], None, log)
            score, points = scoped.score_with_regions(NUT, self.shell)
            self.assertGreater(score, Decimal("2.2"))
            self.assertEqual(points, [])
            self.assertEqual(log["frame"], 5)
            self.assertEqual(model.score(NUT, self.shell), Decimal(1))
            def mismatch(*args):
                raise UnscorableImage("category_mismatch")
            scoped.category_guard = mismatch
            self.assertEqual(scoped.score(NUT, self.shell), Decimal(1))
