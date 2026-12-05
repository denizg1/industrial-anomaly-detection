import unittest

try:
    import numpy as np
    from PIL import Image, ImageDraw
except ModuleNotFoundError:
    Image = None


@unittest.skipIf(Image is None, "install the analysis extra to test the fastener archive profiles")
class FastenerArchiveModelTests(unittest.TestCase):
    def test_assembly_profile_tracks_red_mark_after_rotation(self):
        from factory_vision.vision.archive_models import CAD_PROFILE, FastenerArchiveBank, cad_features

        normal = Image.new("RGB", (256, 256), (185, 185, 185))
        marks = ImageDraw.Draw(normal)
        marks.rectangle((28, 108, 85, 146), fill=(47, 47, 47))
        marks.rectangle((82, 117, 220, 137), fill=(65, 65, 65))
        painted = normal.copy()
        ImageDraw.Draw(painted).rectangle((100, 122, 125, 132), fill=(145, 37, 37))
        bank = FastenerArchiveBank(CAD_PROFILE, cad_features(normal), np.full(3, .03), np.zeros((1, 3)))
        rotated = painted.transpose(Image.Transpose.ROTATE_90)
        self.assertGreater(bank.score(painted), bank.score(normal) + 1)
        self.assertAlmostEqual(bank.score(rotated), bank.score(painted), delta=.15)
        with self.assertRaises(ValueError):
            bank.score(Image.new("RGB", (256, 256), "white"))

    def test_side_profile_scores_against_its_own_references(self):
        from factory_vision.vision.archive_models import SIDE_PROFILE, SIDE_SCALES, FastenerArchiveBank, side_features

        normal = Image.new("RGB", (128, 96), (63, 68, 78))
        marked = normal.copy()
        ImageDraw.Draw(marked).line((35, 18, 55, 60), fill=(230, 230, 230), width=3)
        reference = side_features(normal)[None, :] / SIDE_SCALES
        bank = FastenerArchiveBank(SIDE_PROFILE, np.zeros(len(SIDE_SCALES)), SIDE_SCALES, reference)
        self.assertAlmostEqual(bank.score(normal), 0)
        self.assertGreater(bank.score(marked), 0)
