import unittest
from decimal import Decimal
from unittest.mock import Mock

try:
    import numpy as np
    from PIL import Image, ImageDraw
except ModuleNotFoundError:
    np = None

from factory_vision.domain import Category, UnscorableImage


@unittest.skipUnless(np is not None, "Hybrid inspection requires NumPy and Pillow")
class HybridTests(unittest.TestCase):
    def setUp(self):
        from factory_vision.vision.hybrid import HybridModel

        base = Mock(identifier="camera-test")
        axis = np.arange(4, 224, 8)
        base._patch_center_axes.return_value = axis, axis
        # Encode coordinates so a local anomaly can be moved without changing the image.
        base.extractor.patches.return_value = [np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)]
        base.banks = {category: Mock() for category in Category}
        for bank in base.banks.values():
            bank.nearest_squared.side_effect = lambda patches: np.full(len(patches), 10000.)
        self.model = HybridModel(base)

    @staticmethod
    def part(category):
        image = Image.new("RGB", (224, 224), (24, 24, 24))
        draw = ImageDraw.Draw(image)
        if category == Category.HAZELNUT:
            draw.ellipse((30, 30, 194, 194), fill=(180, 110, 50))
        elif category == Category.METAL_NUT:
            draw.regular_polygon((112, 112, 99), 6, fill="silver")
            draw.ellipse((85, 85, 139, 139), fill="black")
        else:
            draw.rectangle((0, 0, 223, 223), fill="white")
            draw.ellipse((26, 26, 198, 198), fill="gray")
            draw.ellipse((45, 45, 179, 179), fill="white")
        return image

    def test_uniformly_high_patchcore_distances_do_not_reject_intact_parts(self):
        for category in Category:
            with self.subTest(category=category):
                score = self.model.score(category, self.part(category))
                self.model.base.banks[category].nearest_squared.assert_called_once()
                threshold = self.model.thresholds[category]
                self.assertLess(score, threshold.tau - threshold.delta)
        self.assertEqual(self.model.base.extractor.patches.call_count, 3)

    def test_patchcore_support_must_coincide_with_the_gap(self):
        for category in Category:
            with self.subTest(category=category):
                image = self.part(category)
                ImageDraw.Draw(image).line((160, 112, 188, 112), fill="black", width=3)
                bank = self.model.base.banks[category]
                bank.nearest_squared.side_effect = lambda p: np.where(p[:, 0] < 90, 100., 1.)
                far = self.model.score(category, image)
                bank.nearest_squared.side_effect = lambda p: np.where(p[:, 0] > 140, 100., 1.)
                near, [(x, y)] = self.model.score_with_regions(category, image)
                self.assertGreater(near, far)
                self.assertGreater(x, 140)
                self.assertAlmostEqual(y, 112, delta=7)
                self.assertGreater(near, Decimal("1.2"))

    def test_short_dark_line_is_distinct_from_a_compact_shell_opening(self):
        from factory_vision.vision.hybrid import _thin_fissure

        inside = np.ones((224, 224), dtype=bool)
        for shape in ("line", "pit", "dots"):
            image = self.part(Category.HAZELNUT)
            draw = ImageDraw.Draw(image)
            if shape == "line":
                draw.line((107, 109, 117, 115), fill="black", width=2)
            elif shape == "pit":
                draw.ellipse((109, 109, 115, 115), fill="black")
            else:
                for x in (105, 111, 117):
                    draw.rectangle((x, 111, x+1, 112), fill="black")
            self.assertEqual(_thin_fissure(image, inside, 112, 112) > 0, shape == "line")

    def test_missing_surface_cannot_pass(self):
        for category in Category:
            with self.assertRaises(UnscorableImage):
                self.model.score(category, Image.new("RGB", (224, 224), "white"))

    def test_patchcore_failure_does_not_silently_fall_back(self):
        self.model.base.extractor.patches.side_effect = RuntimeError("extractor unavailable")
        with self.assertRaisesRegex(RuntimeError, "extractor unavailable"):
            self.model.score(Category.HAZELNUT, self.part(Category.HAZELNUT))

    def test_metal_gap_connected_to_background_is_ambiguous(self):
        from factory_vision.vision.hybrid import _open_to_background

        image = self.part(Category.METAL_NUT)
        draw = ImageDraw.Draw(image)
        draw.line((155, 112, 180, 112), fill=(24, 24, 24), width=5)
        self.assertFalse(_open_to_background(image, 165, 112))
        draw.line((180, 112, 223, 112), fill=(24, 24, 24), width=5)
        self.assertTrue(_open_to_background(image, 165, 112))

    def test_dark_pit_is_not_directly_rejected_as_a_crack(self):
        from factory_vision.vision.hybrid import _isolated_pit

        image = self.part(Category.HAZELNUT)
        draw = ImageDraw.Draw(image)
        draw.ellipse((106, 106, 118, 118), fill="black")
        self.assertTrue(_isolated_pit(image, 112, 112))
        draw.line((90, 112, 134, 112), fill="black", width=4)
        self.assertFalse(_isolated_pit(image, 112, 112))

    def test_optional_filter_changes_patchcore_background_but_keeps_product_detail(self):
        for category in Category:
            with self.subTest(category=category):
                image = self.part(category)
                ImageDraw.Draw(image).rectangle((0, 0, 4, 4), fill="red")
                mask = Image.new("L", image.size)
                ImageDraw.Draw(mask).ellipse((18, 18, 206, 206), fill=255)
                extractor = self.model.base.extractor.patches
                self.model.score(category, image)
                raw = np.asarray(extractor.call_args.args[0][0])
                self.model.score_foreground(category, image, mask)
                filtered = np.asarray(extractor.call_args.args[0][0])
                self.assertFalse(np.array_equal(raw[:12, :12], filtered[:12, :12]))
                np.testing.assert_array_equal(raw[104:120, 155:170], filtered[104:120, 155:170])

    def test_bottle_crack_keeps_geometry_with_uniform_patch_support_in_both_modes(self):
        image = self.part(Category.BOTTLE)
        ImageDraw.Draw(image).line((160, 112, 188, 112), fill="black", width=3)
        mask = Image.new("L", image.size, 255)
        raw = self.model.score_with_regions(Category.BOTTLE, image)
        filtered = self.model.score_with_regions(Category.BOTTLE, image, mask)
        self.assertEqual(raw, filtered)
        score, [(x, y)] = raw
        self.assertGreater(score, self.model.thresholds[Category.BOTTLE].tau)
        self.assertGreater(x, 140)
        self.assertAlmostEqual(y, 112, delta=7)
        self.assertEqual(self.model.base.banks[Category.BOTTLE].nearest_squared.call_count, 2)
