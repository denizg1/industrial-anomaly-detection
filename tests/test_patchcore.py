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

    def test_metal_nut_masks_the_bore_but_keeps_the_inner_rim(self):
        from types import SimpleNamespace

        from PIL import Image, ImageDraw
        from factory_vision.domain import Category
        from factory_vision.vision.metal_nut import bore_interior
        from factory_vision.vision.patchcore import PatchCore, PatchCoreBank

        try:
            import torchvision
        except ImportError:
            self.skipTest("torchvision is required for mask alignment")

        image = Image.new("RGB", (128, 128), "#292929")
        draw = ImageDraw.Draw(image)
        draw.ellipse((20, 20, 108, 108), fill="#a4b1b6")
        draw.ellipse((42, 42, 86, 86), fill="#eeeae0")
        draw.ellipse((47, 47, 81, 81), fill="#1b1b1b")
        mask = Image.new("L", image.size)
        ImageDraw.Draw(mask).ellipse((13, 13, 115, 115), fill=255)
        bore = bore_interior(image, mask)
        self.assertEqual(bore.getpixel((64, 64)), 255)
        self.assertEqual(bore.getpixel((64, 43)), 0)
        self.assertEqual(bore.getpixel((98, 64)), 0)
        self.assertIsNone(bore_interior(Image.new("RGB", image.size, "#4b4b4b"), mask).getbbox())

        patches = np.zeros((16 * 16, 1), dtype=np.float32)
        patches[8 * 16 + 8, 0] = 15  # Inside the bore.
        patches[5 * 16 + 8, 0] = 7  # Metal rim.
        extractor = SimpleNamespace(patches=lambda images: [patches],
                                    preprocess=SimpleNamespace(resize_size=[128], crop_size=[128]))
        model = PatchCore(extractor, {Category.METAL_NUT: PatchCoreBank(np.zeros((1, 1), dtype=np.float32))},
                          {}, {"identifier": "test", "manifest_sha256": ""})
        self.assertEqual(model.score(Category.METAL_NUT, image), 15)
        self.assertEqual(model.score_foreground(Category.METAL_NUT, image, mask), 7)
        self.assertEqual(model.score_with_regions(Category.METAL_NUT, image, mask), (7, [[68, 44]]))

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

    def test_bottle_palette_keeps_highlights_and_contrast_in_the_glass(self):
        from PIL import Image
        from factory_vision.vision.patchcore import bottle_palette_variants

        image = Image.new("RGB", (3, 1))
        pixels = [(245, 245, 245), (70, 65, 60), (30, 25, 20)]
        image.putdata(pixels)
        original, green, amber, clear = bottle_palette_variants(image)
        self.assertIs(original, image)
        self.assertEqual(list(original.getdata()), pixels)
        self.assertGreater(green.getpixel((1, 0))[1], green.getpixel((1, 0))[0])
        self.assertGreater(amber.getpixel((1, 0))[0], amber.getpixel((1, 0))[1])
        self.assertGreater(clear.getpixel((1, 0))[0], pixels[1][0])
        for variant in (green, amber, clear):
            self.assertEqual(variant.size, image.size)
            self.assertEqual(variant.getpixel((0, 0)), pixels[0])
            for rim, dark_mark in zip(variant.getpixel((1, 0)), variant.getpixel((2, 0))):
                self.assertGreater(rim - dark_mark, 25)

    def test_bottle_alignment_normalizes_diameter_and_keeps_interior_and_rim_detail(self):
        from PIL import Image, ImageDraw
        from factory_vision.domain import UnscorableImage
        from factory_vision.vision.bottle_view import RIM_RADIUS, SIZE, align_bottle, bottle_mask

        for radius in (58, 91):
            image = Image.new("RGB", (240, 240), "white")
            draw = ImageDraw.Draw(image)
            draw.ellipse((120 - radius, 120 - radius, 120 + radius, 120 + radius), fill=(55, 55, 55))
            draw.rectangle((117, round(120 - .90 * radius), 123, round(120 - .65 * radius)), fill="white")
            draw.ellipse((112, 112, 128, 128), fill=(115, 70, 46))
            aligned, (_, _, step) = align_bottle(image)
            self.assertAlmostEqual(step * RIM_RADIUS, radius, delta=5)
            center = SIZE // 2
            self.assertGreater(aligned.getpixel((center, round(center - .77 * RIM_RADIUS)))[0], 160)
            self.assertEqual(aligned.getpixel((center, center)), (115, 70, 46))
            self.assertEqual(bottle_mask().getpixel((center, center)), 255)
        with self.assertRaises(UnscorableImage):
            align_bottle(Image.new("RGB", (240, 240), "white"))

    def test_dark_bottle_background_is_attenuated_outside_the_inspection_area(self):
        from PIL import Image, ImageDraw
        from factory_vision.vision.bottle_view import RIM_RADIUS, SIZE, align_bottle, prepare_bottle_view

        image = Image.new("RGB", (240, 240), (16, 20, 34))
        draw = ImageDraw.Draw(image)
        draw.ellipse((46, 46, 194, 194), fill=(120, 110, 102))
        draw.line((120, 54, 120, 77), fill=(29, 36, 51), width=4)
        draw.ellipse((116, 116, 124, 124), fill=(200, 68, 28))
        aligned, (_, _, step) = align_bottle(image)
        prepared = prepare_bottle_view(aligned)
        self.assertAlmostEqual(step * RIM_RADIUS, 74, delta=5)
        self.assertEqual(prepared.getpixel((SIZE // 2, SIZE // 2)), (200, 68, 28))
        self.assertEqual(prepared.getpixel((SIZE // 2, 45)), aligned.getpixel((SIZE // 2, 45)))
        self.assertNotEqual(prepared.getpixel((0, 0)), aligned.getpixel((0, 0)))

    def test_bottle_reference_augmentation_keeps_outer_diameter_and_center(self):
        from PIL import Image, ImageDraw
        from factory_vision.vision.bottle_view import SIZE, rim_lighting_variant

        sample = Image.new("RGB", (SIZE, SIZE), "white")
        draw = ImageDraw.Draw(sample)
        draw.ellipse((26, 26, 197, 197), fill=(45, 45, 45))
        draw.ellipse((43, 43, 180, 180), fill=(110, 110, 110))
        warped = rim_lighting_variant(sample, .12, 0, 0)
        glare = rim_lighting_variant(sample, .12, 0, .48)
        self.assertEqual(warped.getpixel((199, 112)), (255, 255, 255))
        self.assertEqual(warped.getpixel((112, 112)), sample.getpixel((112, 112)))
        self.assertNotEqual(warped.getpixel((179, 112)), sample.getpixel((179, 112)))
        self.assertGreater(glare.getpixel((180, 112))[0], warped.getpixel((180, 112))[0])
        self.assertEqual(glare.getpixel((44, 112)), warped.getpixel((44, 112)))

    def test_bottle_reflection_references_do_not_lower_interior_patch_scores(self):
        from factory_vision.vision.bottle_view import BANK_SIZE, RimPatchBank

        vectors = np.zeros((BANK_SIZE + 1, 1), dtype=np.float32)
        vectors[-1, 0] = 10
        axis = np.array([40, 112, 184])
        bank = RimPatchBank(vectors, lambda image_size, side: (axis, axis))
        distances = bank.nearest_squared(np.full((9, 1), 10, dtype=np.float32))
        expected = np.zeros(9)
        expected[4] = 100
        np.testing.assert_array_equal(distances, expected)

    def test_bottle_inner_rim_bank_matches_beneath_outer_rim_without_changing_center_scores(self):
        from factory_vision.vision.bottle_view import BANK_SIZE, RimPatchBank

        vectors = np.zeros((BANK_SIZE + 1, 1), dtype=np.float32)
        axis = np.array([61, 112, 163])
        inner = np.array([[10]], dtype=np.float32)
        bank = RimPatchBank(vectors, lambda image_size, side: (axis, axis), inner_vectors=inner)
        distances = bank.nearest_squared(np.full((9, 1), 10, dtype=np.float32))
        np.testing.assert_array_equal(distances, [100, 0, 100, 0, 100, 0, 100, 0, 100])

    def test_bottle_specular_reference_is_a_narrow_arc_along_the_rim(self):
        from math import cos, sin
        from PIL import Image
        from factory_vision.vision.bottle_view import RIM_RADIUS, SIZE, specular_arc

        sample = Image.new("RGB", (SIZE, SIZE), (55, 55, 55))
        aligned = specular_arc(sample, .69, 0, .65)
        center = (SIZE - 1) / 2
        def pixel(radius, angle):
            return aligned.getpixel((round(center + radius * RIM_RADIUS * cos(angle)),
                                     round(center + radius * RIM_RADIUS * sin(angle))))[0]
        self.assertGreater(pixel(.69, 0), 155)
        self.assertGreater(pixel(.69, .38), 155)
        self.assertEqual(pixel(.58, 0), 55)
        self.assertEqual(pixel(.8, 0), 55)
        self.assertEqual(pixel(.69, 1.4), 55)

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

    def test_metal_palette_changes_surface_and_keeps_the_background_and_bore(self):
        from PIL import Image, ImageDraw
        from factory_vision.vision.metal_nut_palette import recolor_metal

        image = Image.new("RGB", (128, 128), (6, 6, 6))
        draw = ImageDraw.Draw(image)
        draw.ellipse((11, 11, 117, 117), fill=(64, 72, 70))
        draw.ellipse((40, 40, 88, 88), outline=(110, 122, 126), width=5)
        draw.ellipse((45, 45, 83, 83), fill=(24, 24, 24))
        warm = recolor_metal(image, "mousepad")
        cool = recolor_metal(image, "wood")
        self.assertEqual(warm.size, image.size)
        self.assertEqual(warm.getpixel((10, 10)), image.getpixel((10, 10)))
        self.assertEqual(warm.getpixel((64, 64)), image.getpixel((64, 64)))
        self.assertEqual(cool.getpixel((64, 64)), image.getpixel((64, 64)))
        self.assertGreater(warm.getpixel((64, 25))[0], cool.getpixel((64, 25))[0])
        self.assertGreater(cool.getpixel((64, 25))[2], cool.getpixel((64, 25))[0])

    def test_metal_palette_retains_contrast_of_a_thin_scratch(self):
        from PIL import Image, ImageDraw
        from factory_vision.vision.metal_nut_palette import recolor_metal

        image = Image.new("RGB", (240, 240), (12, 12, 12))
        draw = ImageDraw.Draw(image)
        draw.ellipse((14, 14, 226, 226), fill=(106, 112, 111))
        draw.ellipse((96, 96, 144, 144), fill=(15, 15, 15))
        draw.line((75, 56, 165, 56), fill=(83, 89, 88), width=1)
        warm = recolor_metal(image, "mousepad")
        contrast = warm.getpixel((120, 53))[0] - warm.getpixel((120, 56))[0]
        self.assertGreaterEqual(contrast, 19)
        self.assertGreater(warm.getpixel((120, 53))[0], image.getpixel((120, 53))[0])
