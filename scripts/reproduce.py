"""Offline replay of the thesis decision experiments, without image inference."""
import csv
import gzip
import json
import os
import sys
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from low_capacity import run_low_capacity
from build_m5_archive import PAGE, START, build, check, limits, metrics, scored
from factory_vision.domain import CategoryThreshold
from factory_vision.m5 import CLOCKS, Study, VALIDATION, digest, export

PUBLIC = Path("reproducibility")
REFERENCE = PUBLIC / "reference"


def frozen_models(study):
    """Join score-only projections by MVTec ID, never by file order."""
    yield "our_academic", study.items, study.thresholds, study.limits
    categories = {item.product_id: item.category for item in study.items}
    profiles = defaultdict(list)
    with (PUBLIC / "model_scores.csv").open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            profiles[row["profile"]].append(row)
    for name, rows in profiles.items():
        bands = {}
        for row in rows:
            category = categories[row["product_id"]]
            band = CategoryThreshold(Decimal(row["tau"]), Decimal(row["delta"]))
            check((name, category), bands.setdefault(category, band), band)
            row["score"] = row["score"] or None
        yield name, scored(study, rows), bands, limits(bands)


def dashboard(output):
    data = json.loads(PAGE.read_text(encoding="utf-8").split(START)[1].split("</script>")[0])
    with (output / "model_routing.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["profile", "scenario", "seed", "policy", "missed_defects",
                         "false_rejects", "late_commands", "reviews", "fallback_rejects", "errors"])

        def report(name, scenario, seed, run):
            for policy in run["routing"]:
                writer.writerow([name, scenario, seed, policy, *metrics(run, policy)])

        rebuilt = build(data, models=frozen_models(Study()), report=report)
    for key, expected in data["m5"].items():
        check(key, set(expected), set(rebuilt[key]))
        for name, values in expected.items():
            check((key, name), values, rebuilt[key][name])
    print("Dashboard routing verified, including video score replays.", flush=True)


def verify(output, reference):
    check("metadata", json.loads((reference / "metadata.json").read_bytes()),
          json.loads((output / "metadata.json").read_bytes()))
    for clock in CLOCKS:
        for suffix in ("results.csv", "paired.csv", "orders.csv", "products.csv.gz"):
            name = f"{clock}_{suffix}"
            reader = gzip.open if name.endswith(".gz") else open
            with reader(reference / name, "rb") as original, reader(output / name, "rb") as replay:
                while True:
                    block = original.read(1024 * 1024)
                    if block != replay.read(1024 * 1024):
                        raise ValueError(f"Replay differs from reference in {output / name}")
                    if not block:
                        break
        print(f"{output} / {clock}: summaries, comparisons and product records verified.", flush=True)


def main():
    os.chdir(ROOT)
    output = Path("results/replay_m1_m5")
    study = Study()
    check("validation snapshot", study.metadata["policy"]["validation"], digest(VALIDATION))
    output.mkdir(parents=True, exist_ok=True)
    dashboard(output)
    print("Replaying 450 preset and 450 recorded-time scenarios...", flush=True)
    export(output, include_baselines=True)
    verify(output, REFERENCE)
    print("Replaying 300 preset and 300 recorded-time scenarios at 0% and 1%...", flush=True)
    low = run_low_capacity()
    verify(low, REFERENCE / "low_capacity")
    print("Verified 1,500 comparisons (900 standard and 600 low-capacity).")


if __name__ == "__main__":
    main()
