import unittest
from types import SimpleNamespace

try:
    import numpy as np
    from factory_vision.camera.multiscale import Memory, MODES, combine, extractor_for, maps
    from factory_vision.camera.fit_multiscale import calibrate
except ModuleNotFoundError as exc:
    if exc.name not in ('numpy', 'PIL'):
        raise
    np = None


@unittest.skipIf(np is None, "Analysis extras required")
class MultiScaleTests(unittest.TestCase):
    def test_same_capacity_camera_swap_and_independent_layers(self):
        vectors = np.zeros((1, 448), dtype=np.float32)
        features = tuple(np.split(vectors, [64, 192], axis=1))
        control = vectors.copy()
        control[0, 64] = 1
        banks = dict(common=Memory(vectors+2), control=Memory(control), camera=Memory(vectors))
        out = dict(maps(banks, features, MODES))
        np.testing.assert_array_equal(out['multi'][:, 0], [0., 1., 0.])
        self.assertEqual(out['joint'].item(), 1.)
        self.assertEqual(out['joint_camera'].item(), 0.)
        self.assertEqual(combine(out['multi_camera'], [1, 1, 1]).item(), 0.)
        np.testing.assert_array_equal(dict(maps(banks, features, ['multi_camera']))['multi_camera'],
                                      out['multi_camera'])

    def test_independent_resolution(self):
        prior = SimpleNamespace(extractor=SimpleNamespace(
            preprocess=SimpleNamespace(crop_size=[224], resize_size=[256])))
        v2 = extractor_for(prior, 384)
        self.assertEqual(v2.preprocess.crop_size, [384])
        self.assertEqual(prior.extractor.preprocess.crop_size, [224])
        self.assertEqual(prior.extractor.preprocess.resize_size, [256])
        with self.assertRaises(ValueError):
            extractor_for(prior, 257)

    def test_scales_derived_from_validation_only(self):
        observations = [{name: np.array([[k, 0], [k*3, 0], [k*5, 0]], float)
                         for name in MODES} for k in range(1, 41)]
        calibration = calibrate(observations)['multi']
        self.assertEqual(calibration['scale'], [39., 117., 195.])
        self.assertAlmostEqual(float(calibration['tau']), 1)
        self.assertGreater(float(calibration['delta']), 0)
