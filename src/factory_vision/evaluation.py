"""Evaluate strategy decisions and physical outputs on frozen observations."""

from math import ceil
from statistics import mean

from .domain import Category


COMMAND_FIELDS = {
    "primary": "primary_command",
    "review": "review_command",
    "fallback": "fallback_command",
}


def _ratio(numerator: int, denominator: int):
    return numerator / denominator if denominator else None


def _percent(numerator: int, denominator: int):
    return 100 * numerator / denominator if denominator else None


def _latencies(values: list[float]) -> tuple:
    if not values:
        return None, None, None
    ordered = sorted(values)
    return mean(ordered), ordered[ceil(0.95 * len(ordered)) - 1], ordered[-1]


def _summarize_group(name, category, group):
    if not group:
        return
    defects = [row for row in group if row["ground_truth"] == "anomalous"]
    normal = [row for row in group if row["ground_truth"] == "normal"]
    scored_defects = [row for row in defects if row["score"] is not None]
    scored_normal = [row for row in normal if row["score"] is not None]
    tp = sum(row["score"] >= row["tau"] for row in scored_defects)
    fp = sum(row["score"] >= row["tau"] for row in scored_normal)
    inference_mean, inference_p95, _ = _latencies([
        row["measured_inference_ms"] for row in group if row["measured_inference_ms"] is not None
    ])

    for policy in group[0]["policies"]:
        outcomes = [row["policies"][policy] for row in group]
        normal_routes = [row["policies"][policy] for row in normal]
        defect_routes = [row["policies"][policy] for row in defects]
        captured_defects = sum(row["actual_output"] == "REJECT" for row in defect_routes)
        missed_defects = sum(row["actual_output"] == "PASS" for row in defect_routes)
        false_rejects = sum(row["actual_output"] == "REJECT" for row in normal_routes)
        requested_reviews = sum(row["decision"] == "REVIEW" for row in outcomes)
        successful_reviews = sum(row["actual_output"] == "REVIEW" for row in outcomes)
        automatic = sum(row["decision"] in ("PASS", "REJECT") for row in outcomes)
        incorrect = (sum(row["decision"] == "REJECT" for row in normal_routes)
                     + sum(row["decision"] == "PASS" for row in defect_routes))
        fallbacks = sum(row["fallback_command"] is not None for row in outcomes)
        commands = {}
        for point, key in COMMAND_FIELDS.items():
            commands[f"{point}_issued_commands"] = sum(row[key] is not None for row in outcomes)
            commands[f"{point}_late_commands"] = sum(row[key] == "late" for row in outcomes)
        issued = sum(commands[f"{point}_issued_commands"] for point in COMMAND_FIELDS)
        late = sum(commands[f"{point}_late_commands"] for point in COMMAND_FIELDS)
        decision_latencies = [row.get("measured_decision_by_policy_ms", {}).get(policy, None if policy == "M5" else row["measured_decision_ms"])
                              for row in group]
        decision_mean, decision_p95, decision_max = _latencies([value for value in decision_latencies if value is not None])
        file_mean, file_p95, file_max = _latencies([
            latency + row["file_read_and_verify_ms"] for row, latency in zip(group, decision_latencies)
            if latency is not None and row.get("file_read_and_verify_ms") is not None
        ])
        outputs = {output: sum(row["actual_output"] == output for row in outcomes)
                   for output in ("PASS", "REJECT", "REVIEW", "ERROR")}
        if sum(outputs.values()) != len(group):
            raise ValueError(f"Inconsistent product accounting for {name}/{category}/{policy}.")

        yield {
            "scenario": name, "category": category, "policy": policy, "products": len(group),
            "normal_products": len(normal), "defective_products": len(defects),
            "pass_output_count": outputs["PASS"], "reject_output_count": outputs["REJECT"],
            "review_output_count": outputs["REVIEW"], "error_output_count": outputs["ERROR"],
            "missed_defects": missed_defects, "missed_defect_rate_pct": _percent(missed_defects, len(defects)),
            "false_rejects": false_rejects, "false_reject_rate_pct": _percent(false_rejects, len(normal)),
            "issued_commands": issued, "late_commands": late, "late_sorting_command_rate_pct": _percent(late, issued),
            **commands,
            "successful_review_count": successful_reviews, "manual_review_rate_pct": _percent(successful_reviews, len(group)),
            "requested_review_count": requested_reviews, "requested_review_rate_pct": _percent(requested_reviews, len(group)),
            "review_overflow_count": sum(row["fallback_reason"] == "review_capacity_exceeded" for row in outcomes),
            "missed_review_deadline_count": sum(row["fallback_reason"] == "review_deadline_missed" for row in outcomes),
            "fallback_reject_count": fallbacks, "fallback_reject_rate_pct": _percent(fallbacks, len(group)),
            "successful_fallback_reject_count": sum(row["fallback_command"] == "on_time" for row in outcomes),
            "failed_fallback_reject_count": sum(row["fallback_command"] == "late" for row in outcomes),
            "deadline_based_review_count": sum(row["deadline_based_review"] for row in outcomes),
            "prevented_late_commands": sum(row["prevented_late_commands"] for row in outcomes),
            "automatic_decisions": automatic, "automatic_decision_coverage_pct": _percent(automatic, len(group)),
            "incorrect_automatic_decisions": incorrect, "selective_risk_pct": _percent(incorrect, automatic),
            "automatic_defect_capture_count": captured_defects,
            "automatic_defect_capture_rate_pct": _percent(captured_defects, len(defects)),
            "mean_inference_ms": inference_mean, "p95_inference_ms": inference_p95,
            "mean_decision_ms": decision_mean, "p95_decision_ms": decision_p95, "max_decision_ms": decision_max,
            "mean_file_to_decision_ms": file_mean, "p95_file_to_decision_ms": file_p95,
            "max_file_to_decision_ms": file_max,
            "unscored": len(group) - len(scored_defects) - len(scored_normal),
            "tp": tp, "fn": len(scored_defects) - tp, "fp": fp, "tn": len(scored_normal) - fp,
            "defect_recall": _ratio(tp, len(scored_defects)),
            "raw_score_false_positive_rate": _ratio(fp, len(scored_normal)),
            "false_reject_rate": _ratio(false_rejects, len(normal)),
            "defects_required": len(defects), "defects_rejected_on_time": captured_defects,
            "on_time_sorting_rate": _ratio(captured_defects, len(defects)),
            "missed_automatic_defects": len(defects) - captured_defects, "normal_rejected_on_time": false_rejects,
            "review_count": requested_reviews, "review_rate": _ratio(requested_reviews, len(group)),
            "busy_rejector": sum(row["outcome"] == "rejector_busy" for row in outcomes),
        }


def summarize(name: str, products: list[dict], *, include_aggregate=False) -> list[dict]:
    groups = {category.value: [row for row in products if row["category"] == category.value] for category in Category}
    if include_aggregate:
        groups["all"] = products
        groups["near_threshold"] = [
            row for row in products if row["score"] is not None and abs(row["score"] - row["tau"]) <= row["delta"]
        ]
    return [metrics for category, group in groups.items() for metrics in _summarize_group(name, category, group)]
