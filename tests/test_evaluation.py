import unittest
from decimal import Decimal

from factory_vision.evaluation import summarize


class EvaluationTests(unittest.TestCase):
    def row(self, label, decision, output, index, **commands):
        return {
            "category": "bottle", "ground_truth": label,
            "score": None if decision is None else Decimal("0.6"),
            "tau": Decimal("0.6"), "delta": Decimal("0.05"),
            "measured_inference_ms": None if decision is None else 1.0,
            "measured_decision_ms": index * 5,
            "policies": {"M4": {
                "decision": decision, "actual_output": output, "outcome": "",
                "primary_command": None, "review_command": None, "fallback_command": None,
                "fallback_reason": None, "deadline_based_review": False, "prevented_late_commands": 0,
                **commands,
            }},
        }

    def test_metrics_use_routed_outputs_and_strategy_decisions(self):
        products = [
            self.row("normal", "REVIEW", "REJECT", 1, fallback_command="on_time",
                     fallback_reason="review_capacity_exceeded"),
            self.row("anomalous", "REJECT", "PASS", 2, primary_command="late"),
            self.row("anomalous", "REVIEW", "REVIEW", 3, review_command="on_time"),
            self.row("normal", "PASS", "PASS", 4),
            self.row("anomalous", "PASS", "PASS", 5),
            self.row("anomalous", None, "ERROR", 6),
            self.row("anomalous", "REJECT", "REJECT", 7, primary_command="on_time"),
        ]
        row = summarize("test", products)[0]
        self.assertEqual((row["missed_defects"], row["defective_products"], row["missed_defect_rate_pct"]), (2, 5, 40))
        self.assertEqual((row["false_rejects"], row["normal_products"], row["false_reject_rate_pct"]), (1, 2, 50))
        self.assertEqual((row["late_commands"], row["issued_commands"], row["late_sorting_command_rate_pct"]), (1, 4, 25))
        self.assertEqual((row["requested_review_count"], row["successful_review_count"]), (2, 1))
        self.assertAlmostEqual(row["manual_review_rate_pct"], 100 / 7)
        self.assertAlmostEqual(row["requested_review_rate_pct"], 200 / 7)
        self.assertAlmostEqual(row["automatic_decision_coverage_pct"], 400 / 7)
        self.assertAlmostEqual(row["fallback_reject_rate_pct"], 100 / 7)
        self.assertEqual(row["selective_risk_pct"], 25)
        self.assertEqual(row["automatic_defect_capture_rate_pct"], 20)
        self.assertEqual((row["pass_output_count"], row["reject_output_count"],
                          row["review_output_count"], row["error_output_count"]), (3, 2, 1, 1))
        self.assertEqual((row["mean_inference_ms"], row["mean_decision_ms"],
                          row["p95_decision_ms"], row["max_decision_ms"]), (1, 20, 35, 35))

    def test_empty_denominators_and_policy_specific_host_latency(self):
        product = self.row("normal", None, "ERROR", 1)
        product["measured_decision_by_policy_ms"] = {"M4": 3.0}
        product["file_read_and_verify_ms"] = 2.0
        row = summarize("test", [product])[0]
        for key in ("missed_defect_rate_pct", "late_sorting_command_rate_pct", "selective_risk_pct",
                    "automatic_defect_capture_rate_pct", "mean_inference_ms"):
            self.assertIsNone(row[key])
        self.assertEqual(row["false_reject_rate_pct"], 0)
        self.assertEqual(row["mean_decision_ms"], 3.0)
        self.assertEqual(row["mean_file_to_decision_ms"], 5.0)

    def test_unrecognized_output_fails_accounting(self):
        with self.assertRaisesRegex(ValueError, "Inconsistent product accounting"):
            summarize("test", [self.row("normal", "PASS", "missing", 1)])
