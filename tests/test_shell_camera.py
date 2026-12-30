import unittest

try:
    import numpy as np
    from PIL import Image, ImageDraw
    from factory_vision.camera.photo import Photo
    from factory_vision.camera.shell_camera import isolated_shell, regional, shell_mask
except ModuleNotFoundError as e:
    if e.name not in ("PIL", "numpy"):
        raise
    np = None


@unittest.skipIf(np is None, "Requires analysis extras")
class ShellCameraTests(unittest.TestCase):
    def test_mask_preserves_internal_dark_damage(self):
        image = Image.new("RGB", (128,128), "gray")
        draw = ImageDraw.Draw(image)
        draw.ellipse((16,16,112,112), fill="sienna")
        draw.ellipse((52,52,76,76), fill="black")
        mask = shell_mask(image)
        self.assertEqual(mask.getpixel((64,64)), 255)
        self.assertEqual(mask.getpixel((6,6)), 0)
        photo = Photo(2, issue="frame_not_isolated")
        self.assertIsNotNone(isolated_shell(image,photo).frame)
        draw.ellipse((1,1,25,25), fill="sienna")
        self.assertIs(isolated_shell(image,photo),photo)

    def test_peak_requires_local_support_and_ignores_background(self):
        d = np.ones(25)
        d[0] = 10
        d[12] = 3
        mask = np.arange(25) > 0
        a, _ = regional(d,mask)
        self.assertEqual(a.argmax(),12)
        d[13] = 3
        b, _ = regional(d,mask)
        self.assertGreater(b.max(),a.max())
