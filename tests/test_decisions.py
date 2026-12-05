import unittest
from dataclasses import replace
from decimal import Decimal

from factory_vision.decisions import deadline_aware, decide, fixed_threshold
from factory_vision.domain import (
    Category,
    CategoryThreshold,
    Decision,
    DecisionReason,
    DecisionStrategy,
    InputError,
    Product,
    TimingParameters,
)


class DecisionPolicyTests(unittest.TestCase):
    def setUp(self):
        self.thresholds = {
            Category.METAL_NUT: CategoryThreshold(Decimal("0.60"), Decimal("0.05")),
            Category.HAZELNUT: CategoryThreshold(Decimal("0.80"), Decimal("0.02")),
        }
        self.timing = TimingParameters(
            conveyor_speed_m_s=Decimal("2"),
            distance_to_rejector_m=Decimal("0.40"),
            processing_time_s=Decimal("0.08"),
            actuator_time_s=Decimal("0.03"),
            safety_margin_s=Decimal("0.01"),
        )

    def product(self, score):
        return Product("P1", Category.METAL_NUT, Decimal("1"), score=Decimal(score))

    def test_four_strategies_share_the_same_scored_input(self):
        on_time = Decimal("0.40")
        late = Decimal("0.239")
        passed, rejected, review = Decision.PASS, Decision.REJECT, Decision.REVIEW
        cases = (
            ("0.15", on_time, (passed, passed, passed, passed)),
            ("0.85", on_time, (rejected, rejected, rejected, rejected)),
            ("0.15", late, (passed, passed, review, review)),
            ("0.85", late, (rejected, rejected, review, review)),
            ("0.55", on_time, (passed, review, passed, review)),
            ("0.60", on_time, (rejected, review, rejected, review)),
            ("0.65", on_time, (rejected, review, rejected, review)),
            ("0.549", on_time, (passed, passed, passed, passed)),
            ("0.651", on_time, (rejected, rejected, rejected, rejected)),
            ("0.65", late, (rejected, review, review, review)),
        )
        for score, distance, expected in cases:
            product = self.product(score)
            timing = replace(self.timing, distance_to_rejector_m=distance)
            for strategy, decision in zip(DecisionStrategy, expected):
                with self.subTest(score=score, distance=distance, strategy=strategy):
                    self.assertIs(decide(strategy, product, timing, self.thresholds).decision, decision)

    def test_strategies_record_only_their_applicable_review_reasons(self):
        product = self.product("0.65")
        timing = replace(self.timing, distance_to_rejector_m=Decimal("0.239"))
        reasons = (
            (DecisionReason.AT_OR_ABOVE_THRESHOLD,),
            (DecisionReason.UNCERTAIN,),
            (DecisionReason.DEADLINE_MISSED,),
            (DecisionReason.UNCERTAIN, DecisionReason.DEADLINE_MISSED),
        )
        for strategy, expected in zip(DecisionStrategy, reasons):
            with self.subTest(strategy=strategy):
                outcome = decide(strategy, product, timing, self.thresholds)
                self.assertEqual(outcome.reasons, expected)
                self.assertIsNone(outcome.error)

    def test_equal_time_budget_and_one_microsecond_over(self):
        timing = replace(self.timing, distance_to_rejector_m=Decimal("0.24"))
        late = replace(timing, processing_time_s=timing.processing_time_s + Decimal("0.000001"))
        product = self.product("2.50")
        self.assertEqual(timing.available_time_s, Decimal("0.12"))
        self.assertEqual(timing.available_time_s, timing.required_time_s)
        for strategy in DecisionStrategy:
            with self.subTest(strategy=strategy):
                self.assertIs(decide(strategy, product, timing, self.thresholds).decision, Decision.REJECT)
                outcome = decide(strategy, product, late, self.thresholds)
                expected = Decision.REVIEW if strategy in (DecisionStrategy.M3, DecisionStrategy.M4) else Decision.REJECT
                self.assertIs(outcome.decision, expected)

    def test_category_calibration_accepts_scores_above_one_and_zero_margin(self):
        thresholds = {
            Category.METAL_NUT: CategoryThreshold(Decimal("2.5"), Decimal("0")),
            Category.HAZELNUT: CategoryThreshold(Decimal("3.5"), Decimal("0.1")),
        }
        product = self.product("2.5")
        hazelnut = replace(product, category=Category.HAZELNUT)
        for strategy in DecisionStrategy:
            with self.subTest(strategy=strategy):
                outcome = decide(strategy, product, self.timing, thresholds)
                expected = Decision.REVIEW if strategy in (DecisionStrategy.M2, DecisionStrategy.M4) else Decision.REJECT
                self.assertIs(outcome.decision, expected)
                self.assertIs(decide(strategy, hazelnut, self.timing, thresholds).decision, Decision.PASS)

    def test_technical_errors_do_not_request_review_in_the_common_interface(self):
        for error in InputError:
            product = Product("P1", Category.BOTTLE, Decimal("0"), error=error)
            for strategy in DecisionStrategy:
                with self.subTest(error=error, strategy=strategy):
                    outcome = decide(strategy, product, self.timing, {})
                    self.assertIsNone(outcome.decision)
                    self.assertIs(outcome.error, error)
                    self.assertEqual(outcome.reasons, (DecisionReason.INPUT_ERROR,))

    def test_unknown_strategy_and_nonpositive_speed_are_rejected(self):
        with self.assertRaises(ValueError):
            decide("M5", self.product("0.85"), self.timing, self.thresholds)
        for speed in ("0", "-1"):
            with self.subTest(speed=speed), self.assertRaises(ValueError):
                replace(self.timing, conveyor_speed_m_s=Decimal(speed))

    def test_fixed_threshold_equality(self):
        for score, decision in (("0.599", Decision.PASS), ("0.60", Decision.REJECT)):
            with self.subTest(score=score):
                result = fixed_threshold(self.product(score), self.timing, self.thresholds)
                self.assertIs(result.decision, decision)

    def test_category_thresholds_and_uncertainty_are_distinct(self):
        metal_nut = self.product("0.78")
        hazelnut = replace(metal_nut, category=Category.HAZELNUT)
        self.assertIs(fixed_threshold(metal_nut, self.timing, self.thresholds).decision, Decision.REJECT)
        self.assertIs(fixed_threshold(hazelnut, self.timing, self.thresholds).decision, Decision.PASS)
        self.assertIs(deadline_aware(hazelnut, self.timing, self.thresholds).reason, DecisionReason.UNCERTAIN)

    def test_uncertainty_boundaries_are_inclusive(self):
        for score in ("0.55", "0.60", "0.65"):
            with self.subTest(score=score):
                result = deadline_aware(self.product(score), self.timing, self.thresholds)
                self.assertIs(result.decision, Decision.REVIEW)
                self.assertIs(result.reason, DecisionReason.UNCERTAIN)

    def test_routes_scores_just_outside_uncertainty(self):
        for score, decision in (("0.549", Decision.PASS), ("0.651", Decision.REJECT)):
            with self.subTest(score=score):
                result = deadline_aware(self.product(score), self.timing, self.thresholds)
                self.assertIs(result.decision, decision)
                self.assertEqual(result.rejected_on_time, decision is Decision.REJECT)

    def test_deadline_equality_allows_rejection(self):
        timing = replace(self.timing, distance_to_rejector_m=Decimal("0.24"))
        result = deadline_aware(self.product("0.85"), timing, self.thresholds)
        self.assertEqual(result.remaining_time_s, Decimal("0.12"))
        self.assertEqual(result.required_time_s, Decimal("0.12"))
        self.assertEqual(result.decision_deadline_s, Decimal("1.08"))
        self.assertIs(result.decision, Decision.REJECT)
        self.assertTrue(result.deadline_met)
        self.assertTrue(result.rejected_on_time)

    def test_missed_deadline_affects_both_score_directions(self):
        timing = replace(self.timing, distance_to_rejector_m=Decimal("0.239"))
        for score, baseline_decision in (("0.15", Decision.PASS), ("0.85", Decision.REJECT)):
            with self.subTest(score=score):
                product = self.product(score)
                baseline = fixed_threshold(product, timing, self.thresholds)
                proposed = deadline_aware(product, timing, self.thresholds)
                self.assertIs(baseline.decision, baseline_decision)
                self.assertIs(proposed.decision, Decision.REVIEW)
                self.assertIs(proposed.reason, DecisionReason.DEADLINE_MISSED)
                self.assertFalse(baseline.rejected_on_time)
                self.assertFalse(proposed.rejected_on_time)
                self.assertFalse(baseline.deadline_met)
                self.assertFalse(proposed.deadline_met)

    def test_uncertainty_takes_precedence_over_deadline(self):
        timing = replace(self.timing, distance_to_rejector_m=Decimal("0.10"))
        result = deadline_aware(self.product("0.55"), timing, self.thresholds)
        self.assertIs(result.reason, DecisionReason.UNCERTAIN)
        self.assertFalse(result.deadline_met)

    def test_invalid_images_and_inference_failures_preserve_error(self):
        for error in InputError:
            for policy in (fixed_threshold, deadline_aware):
                with self.subTest(error=error, policy=policy.__name__):
                    product = Product("P1", Category.BOTTLE, Decimal("0"), error=error)
                    result = policy(product, self.timing, self.thresholds)
                    self.assertIs(result.decision, Decision.REVIEW)
                    self.assertIs(result.reason, DecisionReason.INPUT_ERROR)
                    self.assertIs(result.product.error, error)
                    self.assertFalse(result.rejected_on_time)


if __name__ == "__main__":
    unittest.main()
