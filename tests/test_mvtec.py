import io
import json
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from factory_vision.data.cli import main
from factory_vision.domain import Category

try:
    from PIL import Image, PngImagePlugin
except ModuleNotFoundError:
    Image = None
else:
    from factory_vision.data.mvtec import build_manifest


@unittest.skipIf(Image is None, "install the data extra to test the MVTec importer")
class MVTecManifestTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name) / "mvtec_ad"
        for offset, category in enumerate(Category):
            for index in range(5):
                self.write_png(f"{category.value}/train/good/{index}.png", offset * 20 + index)
            self.write_png(f"{category.value}/test/good/0.png", offset * 20 + 5)
            self.write_png(f"{category.value}/test/crack/0.png", offset * 20 + 6)
            self.write_png(f"{category.value}/ground_truth/crack/0_mask.png", 255)

    def write_png(self, name, color, *, size=(4, 3), metadata=None):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("L", size, color=color).save(path, pnginfo=metadata)
        return path

    def test_manifest_preserves_test_and_reserves_only_training_normals(self):
        manifest = build_manifest(self.root)
        self.assertEqual(manifest, build_manifest(self.root))
        self.assertEqual(manifest["split"]["seed"], 42)
        self.assertEqual(len(manifest["records"]), 21)
        self.assertEqual(len({r["product_id"] for r in manifest["records"]}), 21)
        for category in Category:
            self.assertEqual(
                manifest["counts"][category.value],
                {
                    "train": {"normal": 4, "anomalous": 0},
                    "validation": {"normal": 1, "anomalous": 0},
                    "final_test": {"normal": 1, "anomalous": 1},
                },
            )
        for record in manifest["records"]:
            self.assertEqual(record["original_split"] == "test", record["partition"] == "final_test")
            self.assertFalse(Path(record["image_path"]).is_absolute())
            if record["ground_truth"] == "anomalous":
                self.assertTrue(record["mask_path"].endswith("_mask.png"))
                self.assertEqual(len(record["mask_sha256"]), 64)

    def test_identical_training_pixels_are_kept_in_one_partition(self):
        original = self.root / "metal_nut/train/good/0.png"
        shutil.copyfile(original, original.with_name("copy.png"))
        manifest = build_manifest(self.root, seed=17)
        copies = [r for r in manifest["records"] if r["image_path"] in {
            "metal_nut/train/good/0.png", "metal_nut/train/good/copy.png",
        }]
        self.assertEqual(len(copies), 2)
        self.assertEqual(copies[0]["partition"], copies[1]["partition"])

    def test_different_png_encodings_cannot_leak_identical_pixels(self):
        metadata = PngImagePlugin.PngInfo()
        metadata.add_text("example", "different encoding")
        self.write_png("metal_nut/test/good/0.png", 0, metadata=metadata)
        with self.assertRaisesRegex(ValueError, "Identical RGB images cross partitions"):
            build_manifest(self.root)

    def test_corrupt_images_abort_the_import(self):
        image = self.root / "bottle/test/good/0.png"
        image.write_bytes(b"not a PNG")
        with self.assertRaisesRegex(ValueError, "Invalid PNG bottle/test/good/0.png"):
            build_manifest(self.root)

    def test_optional_masks_and_mismatched_mask_dimensions(self):
        mask = self.root / "hazelnut/ground_truth/crack/0_mask.png"
        mask.unlink()
        manifest = build_manifest(self.root)
        record = next(r for r in manifest["records"] if r["image_path"] == "hazelnut/test/crack/0.png")
        self.assertIsNone(record["mask_path"])
        self.write_png("hazelnut/ground_truth/crack/0_mask.png", 255, size=(2, 2))
        with self.assertRaisesRegex(ValueError, "Mask dimensions differ from image"):
            build_manifest(self.root)

    def test_cli_verifies_existing_manifest_and_preserves_it_if_inputs_change(self):
        output = self.root.parent / "results" / "manifest.json"
        args = [str(self.root), "--output", str(output)]
        with redirect_stdout(io.StringIO()):
            self.assertEqual(main(args), 0)
            self.assertEqual(main(args), 0)
        original = output.read_bytes()
        self.assertEqual(json.loads(original)["split"]["seed"], 42)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
            main(args + ["--seed", "43"])
        self.assertEqual(raised.exception.code, 2)
        self.assertEqual(output.read_bytes(), original)
