import unittest

try:
    import numpy as np
except ModuleNotFoundError:
    np = None


@unittest.skipUnless(np is not None, "NumPy is required for PatchCore")
class PatchCoreBankTests(unittest.TestCase):
    def test_seeded_greedy_coreset_keeps_distinct_original_points(self):
        from factory_vision.vision.patchcore import select_coreset

        vectors = np.arange(30, dtype=np.float32).reshape(10, 3)
        selected = select_coreset(vectors, 4, 42)
        np.testing.assert_array_equal(selected, select_coreset(vectors, 4, 42))
        self.assertEqual(len(np.unique(selected, axis=0)), 4)
        self.assertTrue(set(map(tuple, selected)).issubset(set(map(tuple, vectors))))

    def test_image_score_is_maximum_nearest_neighbor_distance(self):
        from factory_vision.vision.patchcore import PatchCoreBank

        vectors = np.array([[0, 0], [10, 0]], dtype=np.float32)
        bank = PatchCoreBank(vectors)
        self.assertEqual(bank.score(np.array([[0, 1], [10, 4]], dtype=np.float32)), 4)

    def test_foreground_score_skips_background_but_retains_edge_anomalies(self):
        from factory_vision.vision.patchcore import PatchCoreBank

        bank = PatchCoreBank(np.array([[0, 0]], dtype=np.float32))
        patches = np.array([[9, 0], [2, 0], [6, 0]], dtype=np.float32)
        self.assertEqual(bank.score(patches), 9)
        self.assertEqual(bank.score(patches, np.array([False, True, True])), 6)

    def test_anomaly_centers_follow_the_same_score_and_undo_center_crop(self):
        from types import SimpleNamespace
        from unittest.mock import Mock

        from PIL import Image
        from factory_vision.vision.patchcore import PatchCore, PatchCoreBank

        patches = np.zeros((64, 1), dtype=np.float32)
        patches[[0, 18, 19, 54], 0] = [12, 10, 9.9, 9.5]
        extractor = SimpleNamespace(
            patches=Mock(return_value=[patches]),
            preprocess=SimpleNamespace(resize_size=[256], crop_size=[224]),
        )
        model = PatchCore(extractor, {"hazelnut": PatchCoreBank(np.zeros((1, 1), dtype=np.float32))},
                          {}, {"identifier": "test", "manifest_sha256": ""})
        allowed = np.ones(64, dtype=bool)
        allowed[0] = False
        model._foreground_patches = Mock(return_value=allowed)
        image = Image.new("RGB", (512, 256))
        score, regions = model.score_with_regions("hazelnut", image, Image.new("L", image.size))

        self.assertEqual(score, 10)
        self.assertEqual(regions, [[214, 86], [326, 198]])
        extractor.patches.assert_called_once()

    def test_hazelnut_foreground_preserves_dark_shell_and_excludes_mostly_background_cells(self):
        from types import SimpleNamespace
        from unittest.mock import Mock

        from PIL import Image, ImageDraw
        from factory_vision.domain import Category
        from factory_vision.vision.patchcore import PatchCore, PatchCoreBank

        try:
            import torchvision
        except ImportError:
            self.skipTest("torchvision is required for mask alignment")

        image = Image.new("RGB", (64, 64), "white")
        draw = ImageDraw.Draw(image)
        draw.line((0, 2, 63, 2), fill="black")
        draw.rectangle((15, 16, 47, 47), fill="#975322")
        draw.rectangle((26, 26, 32, 32), fill="#341d10")
        mask = Image.new("L", image.size)
        ImageDraw.Draw(mask).rectangle((15, 16, 47, 47), fill=255)

        patches = np.zeros((16, 1), dtype=np.float32)
        patches[[4, 5, 10], 0] = [15, 7, 6]
        extractor = SimpleNamespace(patches=Mock(return_value=[patches]),
                                    preprocess=SimpleNamespace(resize_size=[64], crop_size=[64]))
        model = PatchCore(extractor, {Category.HAZELNUT: PatchCoreBank(np.zeros((1, 1), dtype=np.float32))},
                          {}, {"identifier": "test", "manifest_sha256": ""})
        score, regions = model.score_with_regions(Category.HAZELNUT, image, mask)
        prepared = extractor.patches.call_args.args[0][0]
        self.assertEqual((score, regions), (7, [[24, 24]]))
        self.assertEqual(prepared.getpixel((28, 28)), image.getpixel((28, 28)))
        self.assertNotEqual(prepared.getpixel((10, 2)), image.getpixel((10, 2)))
        self.assertEqual(model.score_foreground(Category.HAZELNUT, image, mask), score)

    def test_camera_color_variants_preserve_shape_and_the_original(self):
        from PIL import Image
        from factory_vision.vision.patchcore import COLOR_PROFILE, camera_color_variants

        original = Image.new("RGB", (3, 2), (78, 57, 45))
        original.putpixel((1, 0), (137, 95, 68))
        reference, *variants = camera_color_variants(original, COLOR_PROFILE)
        self.assertIs(reference, original)
        self.assertEqual(original.getpixel((1, 0)), (137, 95, 68))
        self.assertEqual(len(variants), 4)
        legacy = camera_color_variants(original, "camera-color-v1")
        self.assertEqual([image.tobytes() for image in variants[:2]], [image.tobytes() for image in legacy[1:]])
        for variant in variants:
            self.assertEqual(variant.size, original.size)
            self.assertNotEqual(variant.getpixel((0, 0)), original.getpixel((0, 0)))
            self.assertTrue(all(high > low for low, high in zip(variant.getpixel((0, 0)), variant.getpixel((1, 0)))))

    def test_hazelnut_calibration_reproduces_camera_shell_color(self):
        from PIL import Image
        from factory_vision.vision.hazelnut_palette import CAMERA_RGB, REFERENCE_RGB
        from factory_vision.vision.patchcore import hazelnut_camera_variants

        original = Image.new("RGB", (2, 1), REFERENCE_RGB)
        original.putpixel((0, 0), (0, 0, 0))
        *_, midpoint, simulated = hazelnut_camera_variants(original)
        self.assertEqual(simulated.getpixel((0, 0)), (0, 0, 0))
        for actual, target in zip(simulated.getpixel((1, 0)), CAMERA_RGB):
            self.assertAlmostEqual(actual, target, delta=.5)
        self.assertNotEqual(midpoint.getpixel((1, 0)), simulated.getpixel((1, 0)))
        self.assertEqual(original.getpixel((1, 0)), REFERENCE_RGB)

    def test_shell_palette_preserves_position_and_neutral_pixels(self):
        from PIL import Image
        from factory_vision.vision.hazelnut_palette import PALETTE_RGB, REFERENCE_RGB, recolor_shell

        pixels = [(24, 24, 24), REFERENCE_RGB, (36, 23, 20), (210, 210, 210)]
        original = Image.new("RGB", (2, 2))
        original.putdata(pixels)
        transformed = recolor_shell(original)
        self.assertEqual(transformed.size, original.size)
        self.assertEqual(list(original.getdata()), pixels)
        self.assertEqual(list(transformed.getdata()), [pixels[0], PALETTE_RGB, pixels[2], pixels[3]])

    def test_camera_scene_changes_background_without_replacing_enclosed_detail(self):
        from PIL import Image, ImageDraw
        from factory_vision.vision.camera_scene import border_background, scene_variant

        image = Image.new("RGB", (96, 96), (22, 22, 22))
        draw = ImageDraw.Draw(image)
        draw.rectangle((20, 20, 75, 75), fill=(160, 90, 50))
        draw.rectangle((44, 44, 52, 52), fill=(22, 22, 22))
        background = border_background(image)
        self.assertEqual(background[5, 5], 1)
        self.assertEqual(background[48, 48], 0)
        shaded = scene_variant(image, "cool")
        self.assertNotEqual(shaded.getpixel((5, 5)), image.getpixel((5, 5)))
        self.assertLessEqual(max(shaded.getpixel((48, 48))), 22)
        self.assertGreater(shaded.getpixel((35, 48))[0], 100)
        self.assertEqual(shaded.tobytes(), scene_variant(image, "cool").tobytes())
