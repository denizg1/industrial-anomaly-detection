import unittest

try:
    import numpy as np
    from PIL import Image, ImageDraw
except ModuleNotFoundError:
    np = None


def fracture_score(image):
    from factory_vision.vision.bottle_view import align_bottle
    from factory_vision.vision.bottle_fracture import aligned_fracture_score

    aligned, (left, top, step) = align_bottle(image)
    score, points = aligned_fracture_score(aligned)
    return score, [(left + step*x, top + step*y) for x, y in points]


@unittest.skipUnless(np is not None, "Bottle scoring requires NumPy and Pillow")
class BottleFractureTests(unittest.TestCase):
    @staticmethod
    def mouth(radius, center=185):
        image = Image.new("RGB", (240, 240), "white")
        draw = ImageDraw.Draw(image)
        for fraction, gray in [(1, 45), (.87, 100), (.8, 55), (.69, center)]:
            r = round(fraction * radius)
            draw.ellipse((120-r, 120-r, 120+r, 120+r), fill=(gray,) * 3)
        return image

    def test_diameter_and_center_do_not_trigger_rejection(self):
        from factory_vision.vision.bottle_fracture import THRESHOLD

        for radius in (70, 95):
            for center in (20, 185):
                image = self.mouth(radius, center)
                ImageDraw.Draw(image).rectangle((110, 105, 130, 135), fill="white")
                self.assertLess(fracture_score(image)[0], THRESHOLD.tau - THRESHOLD.delta)

    def test_thin_crack_at_angular_seam_is_localized_after_scaling(self):
        from factory_vision.vision.bottle_fracture import THRESHOLD

        for r in (70, 95):
            image = self.mouth(r)
            ImageDraw.Draw(image).line((120 + r*.60, 120, 120 + r*.81, 116, 120 + r*.95, 120),
                                       fill="black", width=1)
            score, [(x, y)] = fracture_score(image)
            self.assertGreater(score, THRESHOLD.tau + THRESHOLD.delta)
            self.assertAlmostEqual(x, 120 + r*.75, delta=6)
            self.assertAlmostEqual(y, 120, delta=6)

    def test_short_break_requires_two_flanks_and_uninterrupted_depth(self):
        import numpy as np
        from factory_vision.vision.bottle_fracture import _short_break

        rim = np.full((41, 480), 175.)
        rim[4:10, 0] = 60
        self.assertGreater(_short_break(rim)[0], 1)
        rim[6, 0] = 175
        self.assertEqual(_short_break(rim)[0], 0)
        rim[4:10, :10] = 60
        self.assertEqual(_short_break(rim)[0], 0)

    def test_obstruction_and_missing_detail_are_unscorable(self):
        from factory_vision.domain import UnscorableImage

        image = self.mouth(95)
        ImageDraw.Draw(image).line((145, 120, 239, 120), fill="black", width=9)
        with self.assertRaisesRegex(UnscorableImage, "obscured"):
            fracture_score(image)
        flat = Image.new("RGB", (240, 240), "white")
        ImageDraw.Draw(flat).ellipse((25, 25, 215, 215), fill="gray")
        with self.assertRaisesRegex(UnscorableImage, "low_contrast"):
            fracture_score(flat)
