"""Category validation is a camera-only check before anomaly inference."""

import unittest
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import Mock, patch

try:
    import numpy as np
    from factory_vision.camera.category_guard import CATEGORIES, references, verify_category
except ModuleNotFoundError:
    np = None

from factory_vision.camera.profile_thresholds import station_profiles
from factory_vision.domain import Category, InputError, UnscorableImage
from factory_vision.inspection import score_image


@unittest.skipUnless(np is not None, "Requires NumPy and Pillow")
class CategoryGuardTests(unittest.TestCase):
    def test_packaged_centers_match_only_their_own_category(self):
        centers, wood = references()
        self.assertEqual(centers.shape, (3, 512))
        for query, actual in list(zip(centers, CATEGORIES)) + [(wood, Category.METAL_NUT)]:
            with patch("factory_vision.camera.category_guard.embeddings", return_value=[query]):
                for selected in Category:
                    with self.subTest(selected=selected, actual=actual):
                        if selected == actual:
                            verify_category(None, selected, None)
                        else:
                            with self.assertRaisesRegex(UnscorableImage, "category_mismatch"):
                                verify_category(None, selected, None)

    def test_unknown_or_tied_features_are_not_scored(self):
        centers, _ = references()
        tie = centers[0] + centers[1]
        for query in [np.zeros_like(tie), tie / np.linalg.norm(tie)]:
            with patch("factory_vision.camera.category_guard.embeddings", return_value=[query]):
                with self.assertRaisesRegex(UnscorableImage, "category_uncertain"):
                    verify_category(None, Category.BOTTLE, None)

    def test_all_station_profiles_stop_before_scoring_without_modifying_offline_models(self):
        base = SimpleNamespace(identifier="test", extractor=SimpleNamespace(backbone=object()),
                               score_with_regions=Mock(return_value=(Decimal("1.4"), [[4, 2]])))
        hybrid = SimpleNamespace(identifier="test-hybrid", aligned_bottle=True, base=base,
                                 score_with_regions=base.score_with_regions)
        profiles = station_profiles(hybrid, base)
        self.assertFalse(hasattr(base, "category_guard"))
        self.assertFalse(hasattr(hybrid, "category_guard"))
        query = references()[0][CATEGORIES.index(Category.METAL_NUT)]
        with patch("factory_vision.camera.category_guard.embeddings", return_value=[query]):
            for pair in profiles.values():
                for i, model in enumerate(pair):
                    regions = []
                    result = score_image(Category.BOTTLE, object(), model, regions=regions,
                                         foreground=object() if i else None)
                    self.assertEqual(result[:3], (None, InputError.INVALID_IMAGE, "category_mismatch"))
                    self.assertEqual(regions, [])
            base.score_with_regions.assert_not_called()
            score, error, _, _ = score_image(Category.METAL_NUT, object(), model, regions=regions)
            self.assertEqual((score, error, regions), (Decimal("1.4"), None, [[4, 2]]))
