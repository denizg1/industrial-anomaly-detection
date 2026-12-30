"""Frozen M5 routing experiment. Fit and replay are separate operations."""
import csv
import hashlib
import json
from dataclasses import asdict, replace
from decimal import Decimal
from pathlib import Path
from random import Random

from .conveyor import simulate
from .domain import Category
from .evaluation import summarize
from .experiment import load_observations, load_settings
from .vision.train import normal_rows, validation_threshold

MANIFEST = Path("results/mvtec_ad_split.json")
CONFIG = Path("configs/conveyor_experiment.json")
SCORES = Path("results/phase6_final/scores.json")
VALIDATION = Path("results/literature_comparison/validation_scores.csv")
ORDERS = range(42, 52)
MIXES = {"full": None, "1.25%": 1, "5%": 4, "10%": 8, "20%": 16}
CLOCKS = ("synthetic", "measured")


def low_capacity_runs(runs):
    """Keep the scenario name unchanged because it seeds the service times."""
    return {
        f"{base}-review-{percent}pct": replace(
            runs[base], review_capacity_ratio=Decimal(percent) / 100
        )
        for base in ("nominal", "tight_deadline", "increased_processing")
        if base in runs
        for percent in (0, 1)
    }


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze():
    records = json.loads(MANIFEST.read_bytes())["records"]
    with VALIDATION.open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["method"] == "our_academic"]
    limits = {}
    for category in Category:
        dev = normal_rows(records, category, "validation")
        values = [r for r in rows if r["category"] == category.value]
        if (sorted(r["product_id"] for r in values) != sorted(r["product_id"] for r in dev)
                or any(r["error"] or r["label"] != "normal" for r in values)):
            raise ValueError("Validation identity mismatch")
        tau, delta = validation_threshold([float(r["score"]) for r in values])
        limits[category.value] = dict(n=len(values), q95=str(tau), delta=str(delta))
    # Bundled replays may omit the large, unchanged model artifact.
    model = Path("models/patchcore.npz")
    model_hash = digest(model) if model.exists() else json.loads(SCORES.read_bytes())["model_sha256"]
    policy = dict(rule="M5-1", manifest=digest(MANIFEST), validation=digest(VALIDATION),
                  model=model_hash, thresholds=limits)
    CONFIG.with_name("m5_policy.json").write_text(json.dumps(policy, indent=2) + "\n")


class Study:
    def __init__(self, manifest=MANIFEST, config=CONFIG, scores=SCORES):
        policy = json.loads(config.with_name("m5_policy.json").read_bytes())
        self.seed, warmups, runs = load_settings(config)
        self.runs = dict(runs)
        manifest_id, bundle, self.thresholds, self.items = load_observations(
            None, manifest, None, scores, self.seed, warmups, runs)
        if (policy["rule"] != "M5-1" or policy["manifest"] != manifest_id
                or policy["model"] != bundle["model_sha256"]):
            raise ValueError("M5 model/manifest mismatch")
        self.metadata = dict(model_id=bundle["model_id"], host=bundle["host"], policy=policy,
                             scores_sha256=digest(scores), config_sha256=digest(config))
        self.limits = {}
        for category, threshold in self.thresholds.items():
            dev = policy["thresholds"][category.value]
            limit = Decimal(dev["q95"])
            # The cached validation run differs slightly in floating point precision.
            if max(abs(limit-threshold.tau), abs(Decimal(dev["delta"])-threshold.delta)) > Decimal("0.00001"):
                raise ValueError("Incompatible M5 calibration")
            self.limits[category] = limit

    def replay(self, name, clock, mix, order, *, include_baselines=False):
        if name not in self.runs or clock not in CLOCKS or mix not in MIXES or order not in ORDERS:
            raise ValueError("Invalid M5 study parameters")
        items = self.items
        count = MIXES[mix]
        if count is not None:
            good = [x for x in items if x.ground_truth == "normal"]
            bad = [x for x in items if x.ground_truth == "anomalous"]
            items = good[:80-count] + bad[:count]
        items = sorted(items, key=lambda x: x.image_path)
        Random(order).shuffle(items)
        scenario = self.runs[name]
        sim = simulate(scenario, items, self.thresholds, self.seed,
                       risk_limits=self.limits, measured=clock == "measured", include_baselines=include_baselines)
        summary = summarize(name, sim["products"], include_aggregate=True)
        # Count simultaneous deadline and budget constraints separately.
        for row in summary:
            group = row["category"]
            selected = [x for x in sim["products"] if group in ("all", x["category"]) or (
                group == "near_threshold" and x["score"] is not None and abs(x["score"]-x["tau"]) <= x["delta"])]
            row["missed_review_deadline_count"] = sum(
                "review_deadline_missed" in x["policies"][row["policy"]]["routing_reasons"] for x in selected)
            if group == "all":
                sim["routing"][row["policy"]]["missed_review_deadline_count"] = row["missed_review_deadline_count"]
        return dict(source="m5", scenario=f"{name}-{clock}-{mix}-{order}",
                    metadata=dict(self.metadata, seed=self.seed, order=order, mix=mix, clock=clock,
                                  products=len(items)), config=asdict(scenario), summary=summary,
                    differences=[paired(sim["products"], base) for base in ("M3", "M4")], **sim)


def paired(products, base):
    def changes(truth, target):
        pairs = [(x["policies"][base]["actual_output"], x["policies"]["M5"]["actual_output"])
                 for x in products if x["ground_truth"] == truth]
        return (sum(a == target and b != target for a,b in pairs),
                sum(a != target and b == target for a,b in pairs))
    saved, lost = changes("normal", "REJECT")
    recovered, extra = changes("anomalous", "PASS")
    def diff(field, target):
        return sum(int(x["policies"]["M5"][field] == target) -
                   int(x["policies"][base][field] == target) for x in products)
    return dict(base=base, prevented=saved, new_false_rejects=lost, net_saved=saved-lost,
                additional_escapes=extra, recovered=recovered, net_escapes=extra-recovered,
                review_requests_change=diff("decision","REVIEW"), review_change=diff("actual_output","REVIEW"),
                good_pass_gain=sum(int(x["policies"]["M5"]["actual_output"] == "PASS") -
                                   int(x["policies"][base]["actual_output"] == "PASS")
                                   for x in products if x["ground_truth"] == "normal"))


def export(root, *, include_baselines=False, study=None):
    import gzip
    from itertools import groupby
    from statistics import mean, stdev

    if study is None:
        study = Study()
    root.mkdir(parents=True, exist_ok=True)
    (root/"metadata.json").write_text(json.dumps(study.metadata, indent=2))
    def table(path, rows):
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    for clock in CLOCKS:
        totals, differences, averages = [], [], []
        with gzip.open(root/f"{clock}_products.csv.gz", "wt", newline="", compresslevel=4) as stream:
            writer = csv.writer(stream)
            keys = "product_id category ground_truth score tau delta injection_s queue_wait_s injected_processing_s decision_s error".split()
            fields = "decision risk_limit slots_before slots_after primary_command review_command fallback_command outcome actual_output exit_point exit_time_s".split()
            writer.writerow(["scenario","mix","order","position",*keys,"primary_slack_s","review_slack_s",
                             "fallback_slack_s","policy",*fields,"commands","routing_reasons"])
            for name in study.runs:
                for mix in MIXES:
                    for order in ORDERS:
                        run = study.replay(name, clock, mix, order, include_baselines=include_baselines)
                        meta = dict(scenario=name, mix=mix, order=order,
                                    quota=run["routing"]["M5"]["review_capacity_limit"])
                        for row in run["summary"]:
                            if row["category"] == "all":
                                totals.append({**meta, **row})
                        differences.extend({**meta, **x} for x in run["differences"])
                        for pos, item in enumerate(run["products"], 1):
                            common = [name,mix,order,pos,*(item[k] for k in keys),
                                      *(v["available_s"]-v["required_s"] for v in item["point_timing"].values())]
                            for policy, route in item["policies"].items():
                                writer.writerow([*common, policy, *(route[k] for k in fields),
                                                 "|".join(route["commands"]), "|".join(route["routing_reasons"])])
        table(root/f"{clock}_results.csv", totals)
        table(root/f"{clock}_paired.csv", differences)
        def key(r):
            return r["scenario"], r["mix"], r["base"]
        for (name,mix,base), group in groupby(sorted(differences,key=key), key):
            rows = list(group)
            entry = dict(scenario=name, mix=mix, base=base, orders=len(rows))
            for field in ("net_saved","net_escapes","review_change","review_requests_change","good_pass_gain"):
                values = [r[field] for r in rows]
                for stat in (mean,stdev,min,max):
                    entry[field+"_"+stat.__name__] = round(stat(values), 4)
            averages.append(entry)
        table(root/f"{clock}_orders.csv", averages)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["freeze", "export"])
    parser.add_argument("--output", type=Path, default=Path("results/m5"))
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
    else:
        export(args.output)
