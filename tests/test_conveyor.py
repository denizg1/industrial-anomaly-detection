import unittest
from dataclasses import replace
from decimal import Decimal

from factory_vision.conveyor import FALLBACK, POLICIES, PRIMARY, REVIEW, Observation, Scenario, SortingPoint, simulate
from factory_vision.domain import Category, CategoryThreshold, InputError
from factory_vision.evaluation import summarize


class ConveyorExperimentTests(unittest.TestCase):
    def setUp(self):
        self.thresholds = {
            Category.BOTTLE: CategoryThreshold(Decimal("0.60"), Decimal("0.05")),
        }

    def observation(self, number, score, ground_truth="anomalous"):
        return Observation(
            f"P{number}", Category.BOTTLE, f"{number}.png", ground_truth,
            Decimal(score) if score is not None else None,
            InputError.INVALID_IMAGE if score is None else None,
            4.0 if score is not None else None, 7.0, 1.0,
        )

    def scenario(self, distance, interval, actuator, safety, processing):
        return Scenario(
            "test", Decimal(1), Decimal(distance), Decimal(interval),
            Decimal(actuator), Decimal(safety), (Decimal(processing),),
        )

    def test_single_worker_queue_and_rejector_contention(self):
        setting = self.scenario("0.2", "0.02", "0.06", "0", "0.03")
        setting = replace(setting, review_capacity_ratio=Decimal("0.50"))
        products = [self.observation(1, "0.9"), self.observation(2, "0.9"), self.observation(3, "0.6")]
        report = simulate(setting, products, self.thresholds, 42)
        self.assertEqual(report, simulate(setting, products, self.thresholds, 42))
        first, second, third = report["products"]
        self.assertEqual(first["policies"]["M4"]["actuator_start_s"], Decimal("0.14"))
        self.assertEqual(second["queue_wait_s"], Decimal("0.01"))
        self.assertEqual(second["policies"]["M1"]["outcome"], "rejector_busy")
        self.assertEqual(second["policies"]["M4"]["outcome"], "rejector_busy")
        self.assertEqual(third["policies"]["M4"]["actual_output"], "REVIEW")
        times = [event["time_s"] for event in report["events"]]
        self.assertEqual(times, sorted(times))

    def test_equal_deadline_is_on_time_and_late_commands_are_measured(self):
        setting = self.scenario("0.1", "0.02", "0.03", "0.01", "0.06")
        setting = replace(setting, review_capacity_ratio=Decimal("0.50"))
        observations = [
            self.observation(1, "0.9"),
            self.observation(2, "0.9"),
            self.observation(3, "0.1", "normal"),
            self.observation(4, None),
        ]
        report = simulate(setting, observations, self.thresholds, 42)
        products = report["products"]
        self.assertEqual(products[0]["policies"]["M1"]["actual_output"], "REJECT")
        self.assertEqual(products[0]["policies"]["M1"]["exit_point"], PRIMARY)
        self.assertEqual(products[0]["point_timing"][PRIMARY]["required_s"], Decimal("0.10"))
        late_reject = products[1]["policies"]["M1"]
        self.assertEqual((late_reject["decision"], late_reject["actual_output"]), ("REJECT", "PASS"))
        self.assertEqual(late_reject["primary_command"], "late")
        self.assertIsNone(late_reject["fallback_command"])
        self.assertEqual(products[1]["policies"]["M4"]["reason"], "deadline_missed")
        self.assertEqual(report["routing"]["M1"]["commands"][PRIMARY], {"issued": 2, "late": 1})
        self.assertEqual(report["routing"]["M4"]["commands"][PRIMARY], {"issued": 1, "late": 0})
        self.assertEqual(report["routing"]["M4"]["deadline_based_review_count"], 2)
        self.assertEqual(report["routing"]["M4"]["prevented_late_commands"], 1)
        fixed, _, _, aware = summarize(setting.name, products)
        self.assertEqual(fixed["defect_recall"], aware["defect_recall"])
        self.assertEqual(fixed["defect_recall"], 1)
        self.assertEqual(fixed["false_reject_rate"], 0)
        self.assertEqual(fixed["on_time_sorting_rate"], 1 / 3)
        self.assertEqual(aware["on_time_sorting_rate"], 1 / 3)
        self.assertEqual(fixed["unscored"], 1)
        self.assertEqual((fixed["late_commands"], aware["late_commands"]), (1, 0))
        self.assertEqual((fixed["review_count"], aware["review_count"]), (0, 2))
        for policy in POLICIES:
            self.assertEqual(products[3]["policies"][policy]["actual_output"], "ERROR")
            self.assertEqual(sum(report["routing"][policy]["outputs"].values()), len(observations))

    def test_review_budget_is_per_strategy_and_counts_only_successful_review(self):
        setting = self.scenario("0.1", "0.15", "0.03", "0.01", "0.06")
        observations = [self.observation(i, "0.60") for i in range(19)]
        report = simulate(setting, observations, self.thresholds, 42)
        self.assertEqual(report, simulate(setting, observations, self.thresholds, 42))
        for policy in ("M2", "M4"):
            totals = report["routing"][policy]
            self.assertEqual(totals["review_capacity_limit"], 1)
            self.assertEqual(totals["requested_review_count"], 19)
            self.assertEqual(totals["successful_review_count"], 1)
            self.assertEqual(totals["review_capacity_utilization"], 1)
            self.assertEqual(totals["review_overflow_count"], 18)
            self.assertEqual(totals["successful_fallback_reject_count"], 18)
            self.assertEqual(totals["commands"][REVIEW], {"issued": 1, "late": 0})
            self.assertEqual(report["products"][0]["policies"][policy]["exit_point"], REVIEW)
            self.assertEqual(report["products"][1]["policies"][policy]["fallback_reason"], "review_capacity_exceeded")
            self.assertEqual(report["products"][1]["policies"][policy]["exit_point"], FALLBACK)

    def test_zero_capacity_fallback_rejects_normal_and_defective_products(self):
        setting = self.scenario("0.1", "0.15", "0.03", "0.01", "0.06")
        observations = [self.observation(1, "0.57", "normal"), self.observation(2, "0.63")]
        setting = replace(setting, review_capacity_ratio=Decimal(0))
        report = simulate(setting, observations, self.thresholds, 42)
        outcomes = [row["policies"]["M4"] for row in report["products"]]
        for row in outcomes:
            self.assertEqual((row["decision"], row["actual_output"]), ("REVIEW", "REJECT"))
            self.assertEqual(row["fallback_command"], "on_time")
            self.assertIsNone(row["review_command"])
        totals = report["routing"]["M4"]
        self.assertEqual(totals["review_capacity_limit"], 0)
        self.assertIsNone(totals["review_capacity_utilization"])
        self.assertEqual(totals["successful_review_count"], 0)
        self.assertEqual(totals["review_overflow_count"], 2)
        metrics = {row["policy"]: row for row in summarize(setting.name, report["products"])}
        self.assertEqual(metrics["M1"]["normal_rejected_on_time"], 0)
        self.assertEqual(metrics["M4"]["normal_rejected_on_time"], 1)

    def test_review_deadline_and_fallback_use_independent_point_timing(self):
        setting = self.scenario("0.1", "0.3", "0.03", "0.01", "0.16")
        setting = replace(setting, review_capacity_ratio=Decimal("1"),
                          review_point=SortingPoint(Decimal("0.18"), Decimal("0.03"), Decimal("0.01")),
                          fallback_point=SortingPoint(Decimal("0.20"), Decimal("0.03"), Decimal("0.01")))
        observations = [self.observation(1, "0.90")]
        for actuator, output, status in (("0.03", "REJECT", "on_time"), ("0.031", "PASS", "late")):
            with self.subTest(fallback_actuator=actuator):
                scenario = replace(setting, fallback_point=replace(setting.fallback_point, actuator_s=Decimal(actuator)))
                report = simulate(scenario, observations, self.thresholds, 42)
                row = report["products"][0]["policies"]["M3"]
                totals = report["routing"]["M3"]
                self.assertEqual(row["fallback_reason"], "review_deadline_missed")
                self.assertEqual(row["fallback_command"], status)
                self.assertEqual(row["actual_output"], output)
                self.assertEqual(totals["missed_review_deadline_count"], 1)
                self.assertEqual(totals["successful_review_count"], 0)
                self.assertEqual(totals["review_capacity_utilization"], 0)
                self.assertEqual(totals["commands"][REVIEW], {"issued": 1, "late": 1})
                self.assertEqual(totals["commands"][FALLBACK], {"issued": 1, "late": int(status == "late")})
                self.assertEqual(totals["failed_fallback_reject_count"], int(status == "late"))
                self.assertEqual(totals["fallback_reject_count"], 1)
                self.assertEqual(totals["commands"][PRIMARY]["issued"], 0)

    def test_labels_do_not_change_routing(self):
        setting = self.scenario("0.1", "0.03", "0.03", "0.01", "0.075")
        observations = [self.observation(1, "0.55"), self.observation(2, "0.90", "normal")]
        relabeled = [replace(row, ground_truth="normal" if row.ground_truth == "anomalous" else "anomalous")
                     for row in observations]
        original = simulate(setting, observations, self.thresholds, 42)
        changed = simulate(setting, relabeled, self.thresholds, 42)
        self.assertEqual(original["events"], changed["events"])
        self.assertEqual(original["routing"], changed["routing"])
        self.assertEqual([row["policies"] for row in original["products"]],
                         [row["policies"] for row in changed["products"]])

    def test_duplicate_products_and_invalid_scenario_parameters_are_rejected(self):
        setting = self.scenario("0.1", "0.03", "0.03", "0.01", "0.075")
        row = self.observation(1, "0.6")
        with self.assertRaisesRegex(ValueError, "unique product ID"):
            simulate(setting, [row, row], self.thresholds, 42)
        for parameters in ({"speed_m_s": Decimal(0)}, {"review_capacity_ratio": Decimal("1.01")},
                           {"fallback_point": setting.review_point}):
            with self.subTest(parameters=parameters), self.assertRaises(ValueError):
                replace(setting, **parameters)
