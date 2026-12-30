"""Rim selection must not depend on the eventual PASS/REJECT score."""

import unittest
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import Mock, patch

try:
    from PIL import Image
except ImportError:
    Image = None


@unittest.skipIf(Image is None, "Camera selection requires Pillow")
class RimSelectionTests(unittest.TestCase):
    def selection(self, radii):
        from factory_vision.camera.frame_selection import FrameSelection, Candidate

        s = FrameSelection()
        for i, radius in enumerate(radii):
            crop = Image.new("RGB", (40, 40))
            s.offer(Candidate(crop, None, i, i*30_000_000, 0, i+1,
                              rim_radius=radius, rim_contrast=100), crop, None, None)
        return s

    def test_radius_consensus_beats_a_sharp_inner_circle(self):
        s = self.selection([104, 106, 52])
        self.assertEqual(s.best.frame, 1)
        self.assertEqual(s.alternate[0].frame, 0)
        self.assertEqual(s.reason("fixed", 60_000_000, None, 30_000_000), "candidate_limit")

    def test_adaptive_needs_consistent_radii(self):
        stable = self.selection([104, 106])
        jump = self.selection([104, 52])
        args = (30_000_000, None, 30_000_000)
        self.assertEqual(stable.reason("adaptive", *args), "stable_rim")
        self.assertIsNone(stable.reason("fixed", *args))
        self.assertIsNone(jump.reason("adaptive", *args))
        self.assertIsNone(jump.alternate)

    def test_rim_input_error_is_not_a_usable_candidate(self):
        from factory_vision.camera.frame_selection import check_rim, Candidate
        from factory_vision.domain import UnscorableImage

        s = self.selection([104])
        with patch("factory_vision.vision.bottle_view.align_bottle", side_effect=UnscorableImage("bottle_rim_not_visible")):
            invalid = check_rim(Candidate(None, None, 1, 30_000_000, 0, 100))
        s.offer(invalid, None, None, None)
        self.assertEqual((s.count, s.best.frame), (1, 0))

    def test_retry_is_bounded_and_keeps_the_first_start_time(self):
        from factory_vision.camera.belt_routes import BeltRoutes, BeltSettings
        from factory_vision.domain import Category, TimingParameters

        for remaining, issue, attempts in [(200, "bottle_rim_obscured", 2),
                                            (100, "bottle_rim_obscured", 1),
                                            (200, "category_mismatch", 1), (200, None, 1)]:
            with self.subTest(remaining=remaining, issue=issue):
                handler = BeltRoutes()
                handler.server = SimpleNamespace(conveyor=TimingParameters(*map(Decimal, ['1','.25','0','.03','.01'])))
                model = SimpleNamespace(hybrid=True, aligned_bottle=True, thresholds={})
                settings = BeltSettings("video", Category.BOTTLE, "right", "", "fixed", False, model, False)
                session = dict(settings=settings, input_ns=30_000_000, reserve_ns=80_000_000, unreported_ids=[])
                s = self.selection([104, 106])
                s.check_ns = 3_000_000
                track = SimpleNamespace(selection=s, observed_ns=0, deadline_ns=30_000_000 + remaining*1_000_000,
                                        pending_record=None, product_id="a")
                failure = dict(remaining_ms=remaining, required_ms=60, score=None if issue else 2,
                               decision="REVIEW" if issue else "REJECT", error_detail=issue, tau=1, delta=.1,
                               inference_ms=None, model_id="test")
                success = dict(failure, score=2, error_detail=None, decision="REJECT", required_ms=90)
                handler._inspect = Mock(side_effect=[failure, success])
                handler._store_frame = Mock()
                handler._record_belt_track(session, track, "deadline")
                calls = handler._inspect.call_args_list
                self.assertEqual(len(calls), attempts)
                self.assertEqual(calls[0].args[5], calls[-1].args[5])
                self.assertEqual(session["unreported_ids"], ["a"])
                handler._store_frame.assert_called_once()
                evidence, first, selected = handler._store_frame.call_args.kwargs["evidence"]
                self.assertEqual(selected.frame, 2-attempts)
                self.assertEqual(evidence["processing_budget_used_ms"], 50 if attempts==2 else 20)
