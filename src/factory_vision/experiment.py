"""Score the frozen MVTec AD final test and replay a four-strategy ablation."""

import argparse
import hashlib
import json
import platform
import random
import tempfile
from dataclasses import asdict, replace
from decimal import Decimal
from pathlib import Path, PurePosixPath
from time import perf_counter_ns

from .conveyor import Observation, Scenario, SortingPoint, simulate
from .decisions import decide
from .domain import Category, CategoryThreshold, DecisionStrategy, InputError, Product
from .evaluation import summarize
from .exports import csv_text
from .inspection import score_image
from .vision.train import normal_rows


def load_settings(path: Path) -> tuple:
    raw = json.loads(path.read_bytes(), parse_float=Decimal)
    seed = raw["seed"]
    warmups = raw["warmup_per_category"]
    if type(seed) is not int or type(warmups) is not int or warmups < 0:
        raise ValueError("The seed must be an integer and warm-ups a nonnegative integer.")

    def number(value):
        if type(value) not in (int, Decimal):
            raise ValueError("Scenario parameters must be JSON numbers.")
        return Decimal(value)

    def point(entry, key):
        if key not in entry:
            return None
        settings = entry[key]
        return SortingPoint(
            distance_m=number(settings["distance_m"]),
            actuator_s=number(settings["actuator_s"]),
            safety_s=number(settings["safety_s"]),
        )

    scenarios = [
        Scenario(
            name=entry["name"],
            speed_m_s=number(entry["speed_m_s"]),
            distance_m=number(entry["distance_m"]),
            injection_interval_s=number(entry["injection_interval_s"]),
            actuator_s=number(entry["actuator_s"]),
            safety_s=number(entry["safety_s"]),
            processing_times_s=tuple(number(value) for value in entry["processing_times_s"]),
            review_point=point(entry, "review_point"),
            fallback_point=point(entry, "fallback_point"),
            review_capacity_ratio=number(entry.get("review_capacity_ratio", Decimal("0.10"))),
        )
        for entry in raw["scenarios"]
    ]
    if not scenarios or len({scenario.name for scenario in scenarios}) != len(scenarios):
        raise ValueError("Supply at least one scenario and give each a distinct name.")
    ratios = [number(value) for value in raw.get("review_capacity_ratios", [])]
    if len(set(ratios)) != len(ratios) or any(not ratio.is_finite() or not 0 <= ratio <= 1 for ratio in ratios):
        raise ValueError("REVIEW sensitivity ratios must be distinct and between 0 and 1.")
    runs = []
    for scenario in scenarios:
        for ratio in ratios or [scenario.review_capacity_ratio]:
            percent = format((ratio * 100).normalize(), "f")
            name = f"{scenario.name}-review-{percent}pct" if ratio != scenario.review_capacity_ratio else scenario.name
            # Keep the base scenario name in the simulator's seed for paired capacity sweeps.
            runs.append((name, replace(scenario, review_capacity_ratio=ratio)))
    if len({name for name, _ in runs}) != len(runs):
        raise ValueError("Experiment run names must be distinct after expanding REVIEW ratios.")
    return seed, warmups, runs


def _observe(root, row, model, reference):
    from .camera.captures import decode_frame
    from .camera.sources import CaptureError

    path = (root / row["image_path"]).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Image path outside dataset: {row['image_path']}")
    read_start = perf_counter_ns()
    data = path.read_bytes()
    read_ms = (perf_counter_ns() - read_start) / 1_000_000
    if hashlib.sha256(data).hexdigest() != row["sha256"]:
        raise ValueError(f"Image differs from the frozen manifest: {row['image_path']}")
    started = perf_counter_ns()
    decode_error = None
    try:
        image = decode_frame(data)
    except CaptureError as failure:
        image = None
        decode_error = str(failure)
    category = Category(row["category"])
    score, error, detail, inference_ms = score_image(category, image, model, decode_error)
    product = Product(row["product_id"], category, Decimal(0), score=score, error=error)
    ready_ns = perf_counter_ns() - started
    timing = replace(reference, processing_time_s=Decimal(ready_ns) / 1_000_000_000)
    latencies = {}
    for strategy in DecisionStrategy:
        policy_started = perf_counter_ns()
        decide(strategy, product, timing, model.thresholds)
        latencies[strategy.value] = (ready_ns + perf_counter_ns() - policy_started) / 1_000_000
    return Observation(
        product_id=row["product_id"],
        category=category,
        image_path=row["image_path"],
        ground_truth=row["ground_truth"],
        score=score, error=error,
        inference_ms=inference_ms,
        decision_ms=latencies["M4"],
        read_ms=read_ms,
        error_detail=detail,
        decision_by_policy_ms=latencies,
        file_read_and_verify_ms=(started - read_start) / 1_000_000,
    )


def _score_dataset(dataset, model_file, records, final, digest, warmup_count, reference):
    import numpy
    import PIL

    from .vision.models import load_model

    with model_file.open("rb") as stream:
        model_digest = hashlib.sha256(stream.read()).hexdigest()
        stream.seek(0)
        model = load_model(stream)
    if model.manifest_sha256 != digest:
        raise ValueError("Model artifact and frozen manifest have different SHA-256 values.")
    root = dataset.resolve()
    warmups = {}
    for category in Category:
        validation = normal_rows(records, category, "validation") if warmup_count else []
        selected = validation[:warmup_count]
        for row in selected:
            warmed = _observe(root, row, model, reference)
            if warmed.error is not None:
                raise ValueError(f"Model warm-up failed on {row['image_path']}: {warmed.error_detail}")
        warmups[category.value] = len(selected)

    observations = {}
    for row in final:
        item = asdict(_observe(root, row, model, reference))
        item.pop("ground_truth")
        item["score"] = str(item["score"]) if item["score"] is not None else None
        observations[item["product_id"]] = item
    return {
        "schema_version": 1, "dataset": "MVTec AD", "partition": "final_test",
        "manifest_sha256": digest, "model_id": model.identifier, "model_sha256": model_digest,
        "thresholds": {
            category.value: {"tau": str(value.tau), "delta": str(value.delta)}
            for category, value in model.thresholds.items()
        },
        "warmup_per_category": warmups,
        "host": {
            "os": platform.system(), "os_release": platform.release(), "architecture": platform.machine(),
            "python": platform.python_version(), "numpy": numpy.__version__, "pillow": PIL.__version__,
        },
        "observations": observations,
    }


def load_observations(dataset, manifest, model_file, score_file, seed, warmup_count, runs):
    raw = manifest.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    records = json.loads(raw)["records"]
    final = [row for row in records if row["partition"] == "final_test"]
    final.sort(key=lambda row: row["image_path"])
    product_ids = {row["product_id"] for row in final}
    if (
        {row["category"] for row in final} != {category.value for category in Category}
        or len(product_ids) != len(final)
        or any(
            row["original_split"] != "test" or row["ground_truth"] not in ("normal", "anomalous")
            or PurePosixPath(row["image_path"]).parts[:2] != (row["category"], "test")
            for row in final
        )
    ):
        raise ValueError("The final-test records must be unique original test images from all three categories.")

    score_bundle = (json.loads(score_file.read_bytes()) if score_file is not None
                    else _score_dataset(dataset, model_file, records, final, digest, warmup_count, runs[0][1].timing(Decimal(0))))
    if (score_bundle["schema_version"] != 1 or score_bundle["manifest_sha256"] != digest
            or set(score_bundle["observations"]) != product_ids):
        raise ValueError("The shared scores do not match the frozen final-test manifest.")
    thresholds = {
        Category(category): CategoryThreshold(Decimal(settings["tau"]), Decimal(settings["delta"]))
        for category, settings in score_bundle["thresholds"].items()
    }
    if set(thresholds) != set(Category):
        raise ValueError("The shared scores require calibration for all three categories.")
    random.Random(seed).shuffle(final)
    observations = []
    for row in final:
        item = dict(score_bundle["observations"][row["product_id"]])
        if any(item[key] != row[key] for key in ("product_id", "image_path", "category")):
            raise ValueError("A shared score's product identity differs from the manifest.")
        item["category"] = Category(item["category"])
        item["score"] = Decimal(item["score"]) if item["score"] is not None else None
        item["error"] = InputError(item["error"]) if item["error"] is not None else None
        observations.append(Observation(ground_truth=row["ground_truth"], **item))
    return digest, score_bundle, thresholds, observations


def run(dataset: Path, manifest: Path, model_file: Path, config: Path,
        score_file: Path = None, *, scenario_name: str = None) -> dict:
    seed, warmup_count, runs = load_settings(config)
    if scenario_name is not None:
        runs = [(name, scenario) for name, scenario in runs if name == scenario_name]
        if not runs:
            raise ValueError("Deney senaryosu bulunamadı.")
    digest, score_bundle, thresholds, observations = load_observations(
        dataset, manifest, model_file, score_file, seed, warmup_count, runs)
    comparison = {}
    summary = []
    for name, scenario in runs:
        simulation = simulate(scenario, observations, thresholds, seed)
        comparison[name] = simulation
        metrics = summarize(name, simulation["products"], include_aggregate=True)
        for row in metrics:
            totals = simulation["routing"][row["policy"]]
            row["timing_scenario"] = scenario.name
            row["review_capacity_ratio"] = scenario.review_capacity_ratio
            row["review_capacity_limit"] = totals["review_capacity_limit"]
            row["review_capacity_utilization"] = totals["review_capacity_utilization"] if row["category"] == "all" else None
        summary.extend(metrics)
    return {
        "metadata": {
            "dataset": "MVTec AD",
            "partition": "final_test",
            "manifest_sha256": digest,
            "shared_scores_sha256": hashlib.sha256(json.dumps(
                score_bundle, sort_keys=True, default=str, allow_nan=False,
            ).encode("utf-8")).hexdigest(),
            "model_id": score_bundle["model_id"],
            "model_sha256": score_bundle["model_sha256"],
            "seed": seed,
            "products": len(observations),
            "warmup_per_category": score_bundle["warmup_per_category"],
            "host": score_bundle["host"],
            "decision_latency_definition": "From available image bytes through shared decoding/scoring plus each measured local policy evaluation; excludes disk read, integrity check and simulated routing.",
            "file_to_decision_latency_definition": "File read and SHA-256 verification time plus the in-memory decision latency; camera acquisition and simulated routing are excluded.",
            "simulation_latency_definition": "Seeded synthetic processing plus the virtual worker queue.",
            "scenarios": [{"timing_scenario": scenario.name, **asdict(scenario), "name": name} for name, scenario in runs],
        },
        "score_bundle": score_bundle,
        "summary": summary,
        "scenarios": comparison,
    }


def export(report: dict, output: Path) -> None:
    if output.exists():
        raise ValueError(f"Experiment output already exists: {output}. Choose a different directory.")
    output.parent.mkdir(parents=True, exist_ok=True)
    products = []
    events = []
    for scenario, simulation in report["scenarios"].items():
        for row in simulation["products"]:
            common = {name: value for name, value in row.items() if name != "policies"}
            products.extend(
                {"scenario": scenario, **common, "policy": policy, **result}
                for policy, result in row["policies"].items()
            )
        events.extend({"scenario": scenario, **event} for event in simulation["events"])
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        bundle = Path(temporary) / "report"
        bundle.mkdir()
        (bundle / "report.json").write_text(
            json.dumps({key: value for key, value in report.items() if key != "score_bundle"},
                       indent=2, default=str, allow_nan=False) + "\n", encoding="utf-8"
        )
        (bundle / "scores.json").write_text(
            json.dumps(report["score_bundle"], indent=2, default=str, allow_nan=False) + "\n", encoding="utf-8"
        )
        for name, rows in (("summary", report["summary"]), ("products", products), ("events", events)):
            csv_rows = [
                {key: json.dumps(value, default=str) if isinstance(value, (dict, tuple)) else value
                 for key, value in row.items()}
                for row in rows
            ]
            (bundle / f"{name}.csv").write_bytes(csv_text(rows[0].keys(), csv_rows).encode("utf-8"))
        bundle.rename(output)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--model", type=Path, default=Path("models/patchcore.npz"))
    parser.add_argument("--replay-scores", type=Path, help="reuse scores.json without loading a model or reading image files")
    parser.add_argument("--config", type=Path, default=Path("configs/conveyor_experiment.json"))
    parser.add_argument("--output", type=Path, default=Path("results/experiment"))
    args = parser.parse_args(argv)
    try:
        if args.output.exists():
            raise ValueError(f"Experiment output already exists: {args.output}. Choose a different directory.")
        report = run(args.dataset, args.manifest, args.model, args.config, args.replay_scores)
        export(report, args.output)
    except ModuleNotFoundError as error:
        parser.error(f"{error}. Install the patchcore extra, or the analysis extra for the RGB baseline.")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(f"{report['metadata']['products']} final-test images, {len(report['scenarios'])} four-strategy scenarios.")
    print(f"Saved report, metrics, products and event timeline to {args.output}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
