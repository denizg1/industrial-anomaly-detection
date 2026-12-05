import unittest
from dataclasses import replace

try:
    import numpy as np
    from PIL import Image, ImageDraw
except ModuleNotFoundError:
    Image = None


@unittest.skipIf(Image is None, "install the analysis extra to test Metal Nut scoring")
class MetalNutUpgradeTests(unittest.TestCase):
    def test_development_split_keeps_rgb_duplicate_groups_together(self):
        from factory_vision.vision.upgrade_metal_nut import _manifest_split

        def normal(index, partition, digest):
            return {
                "category": "metal_nut", "partition": partition, "original_split": "train",
                "ground_truth": "normal", "image_path": f"metal_nut/train/good/{index}.png",
                "rgb_sha256": digest,
            }

        records = [normal(0, "train", "train")]
        records += [normal(index, "validation", f"digest-{index}") for index in range(1, 13)]
        records += [
            normal(13, "validation", "digest-1"),
            {"category": "metal_nut", "partition": "final_test", "image_path": "never-opened.png"},
        ]
        partitions = _manifest_split({"records": records})
        self.assertEqual(partitions, _manifest_split({"records": list(reversed(records))}))
        memberships = {
            name: {row["rgb_sha256"] for row in rows} for name, rows in partitions.items()
        }
        self.assertEqual(sum(map(len, memberships.values())), len(set.union(*memberships.values())))
        self.assertEqual(len(partitions["train"]), 1)
        self.assertEqual(sum(len(rows) for rows in partitions.values()), len(records) - 1)

    def test_radial_bank_round_trips_and_scores_a_changed_part(self):
        from factory_vision.vision.metal_nut import MetalNutBank, fit

        def ring(shade):
            image = Image.new("RGB", (256, 256), (25, 25, 25))
            draw = ImageDraw.Draw(image)
            draw.ellipse((20, 20, 236, 236), fill=(shade, shade, shade))
            draw.ellipse((95, 95, 161, 161), fill=(25, 25, 25))
            return image

        training = [ring(shade) for shade in (100, 108, 115)]
        original = replace(fit(training, 42), variant="profile")
        serialized = {f"metal_v2_{name}": value for name, value in original.arrays().items()}
        loaded = MetalNutBank.load(serialized, {"variant": "profile", "profile_unit": 1, "texture_unit": 1})
        normal = ring(108)
        marked = normal.copy()
        ImageDraw.Draw(marked).rectangle((25, 65, 125, 155), fill=(25, 25, 25))
        self.assertTrue(np.isfinite(loaded.score(normal)))
        self.assertEqual(loaded.score(normal), original.score(normal))
        self.assertGreater(loaded.score(marked), loaded.score(normal))
