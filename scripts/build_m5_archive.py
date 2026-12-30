"""Rebuild M5 from frozen score snapshots. Run with PYTHONPATH=src from project root."""
import csv
import json
from dataclasses import replace
from decimal import Decimal as D
from pathlib import Path

from factory_vision.conveyor import Observation, simulate
from factory_vision.domain import Category, CategoryThreshold, InputError
from factory_vision.m5 import Study

ROOT = Path("results/literature_comparison")
PAGE = Path("src/factory_vision/camera/experiments.html")
START = 'id="report-snapshot">'


def load_models(data, study):
    yield "our_academic", study.items, study.thresholds, study.limits
    with (ROOT/"classification_per_image.csv").open() as f:
        rows = list(csv.DictReader(f))
    for name in ("official_patchcore", "padim"):
        selected = [r for r in rows if r["method"] == name and r["threshold_mode"] == "validation_calibrated"]
        thresholds = {Category(r["category"]): CategoryThreshold(D(r["tau"]), D(r["delta"])) for r in selected}
        yield name, scored(study, selected), thresholds, limits(thresholds)
    for folder, filename, names in (
        ("fv_camera_20261224_221555", "scores", ["our_camera"]),
        ("geometry_20261224_230524", "scores", ["hyb0","hyb1"]),
        ("fusion_v2", "matched_camera", ["matched0","matched1"]),
        ("fusion_guard", "scores", ["fusion0","fusion1"]),
    ):
        bundle = json.loads((ROOT/folder/(filename+".json")).read_text())
        for i, name in enumerate(names):
            record = bundle if len(names)==1 else bundle["hyb"+str(i) if name.startswith("hyb") else "fusion"+str(i)]
            if record["model"] != data["models"][name]["profile"]["id"]:
                raise ValueError(name)
            thresholds = {Category(k): CategoryThreshold(*map(lambda n: D(str(n)), pair))
                          for k,pair in record["thresholds"].items()}
            yield name, scored(study, record["test"]), thresholds, limits(thresholds)


def scored(study, rows):
    scores = {r["product_id"]: r["score"] for r in rows}
    if len(scores) != len(rows) or set(scores) != {x.product_id for x in study.items}:
        raise ValueError("Unmatched test products")
    return [replace(x, score=None if scores[x.product_id] is None else D(str(scores[x.product_id])),
                    error=InputError.INVALID_IMAGE if scores[x.product_id] is None else None) for x in study.items]


def limits(thresholds):
    # No cross-model score transfer. Each profile retains its own frozen threshold.
    return {c:t.tau for c,t in thresholds.items()}


def metrics(run, policy):
    stats = run["routing"][policy]
    def count(label, target):
        return sum(x["ground_truth"] == label and x["policies"][policy]["actual_output"] == target
                   for x in run["products"])
    return [count("anomalous","PASS"), count("normal","REJECT"),
            sum(x["late"] for x in stats["commands"].values()), stats["successful_review_count"],
            stats["successful_fallback_reject_count"], stats["outputs"]["ERROR"]]


def scenarios(study, speeds):
    base = study.runs["nominal"]
    cases = dict(study.runs)
    for s in speeds:
        cases[s] = replace(base,speed_m_s=D(s))
        for q in (5,10,20):
            cases[s+"_"+str(q)] = replace(cases[s],review_capacity_ratio=D(q)/100)
    for gap in (70,80,90,100,120):
        cases["gap"+str(gap)] = replace(cases["2"],injection_interval_s=D(gap)/1000)
    for s in ("1","1.5","2","2.25","2.5","3"):
        cases["pitch"+s] = replace(cases[s],injection_interval_s=D(".18")/D(s))
    for dist in (24,30,36):
        cases["dist"+str(dist)] = replace(cases["2.5"],distance_m=D(dist)/100)
    return cases


def check(key, old, new):
    if old != new:
        raise ValueError((key, old, new))


def build(data, *, models=None, report=None):
    study = Study()
    cases = scenarios(study, data["speed"])
    archive = {"models":{}, "video":{}, "fusionVideo":{}}
    for name, items, th, risk in (load_models(data, study) if models is None else models):
        print(name,flush=True)
        profile = data["models"][name]
        reference = dict(profile["sim"])
        if name == "our_academic":
            reference.update(data["simulation"])
        elif name.startswith("fusion"):
            reference.update(profile["simulation"])
        rows = archive["models"][name] = {}
        for key, scenario in cases.items():
            if key not in reference:
                continue
            run = simulate(scenario,items,th,study.seed,risk_limits=risk,include_baselines=True)
            for i in (1,2,3,4):
                check((name,key,i),reference[key][i-1],metrics(run,"M"+str(i)))
            rows[key] = metrics(run,"M5")
            if report:
                report(name, key, study.seed, run)
        for key in (k for k in reference if k.startswith("rep")):
            trials = [simulate(cases[key[3:]],items,th,study.seed+n,risk_limits=risk,include_baselines=True) for n in range(20)]
            if report:
                for offset, trial in enumerate(trials):
                    report(name, key, study.seed + offset, trial)
            for i in (1,2,3,4,5):
                ranges = [[min(v),max(v)] for v in zip(*(metrics(r,"M"+str(i)) for r in trials))]
                if i==5:
                    rows[key] = ranges
                else:
                    check((name,key,i),reference[key][i-1],ranges)
    for source in ("video","fusionVideo"):
        for idx, records in enumerate(data[source]):
            result = archive[source][str(idx)] = {"outcomes":{}, "speed":{}, "requests":{}}
            for cat in Category:
                group = [r for r in records if r["category"] == cat.value]
                (tau_delta,) = {(D(str(r["threshold"])),D(str(r["delta"]))) for r in group}
                tau,delta = tau_delta
                th = {cat:CategoryThreshold(tau,delta)}
                items = [Observation(str(r["index"]),cat,"",r["label"],
                                     D(str(r["score"])) if r["score"] is not None else None,
                                     InputError.INVALID_IMAGE if r["score"] is None else None,None,None,None)
                         for r in group]
                # Recorded clips have no downstream gate telemetry. Only the score request is known.
                for key in [*study.runs,*data["speed"]]:
                    run = simulate(cases[key],items,th,study.seed,risk_limits=limits(th), include_baselines=True)
                    if report:
                        report(f"{source}{idx}_{cat.value}", key, study.seed, run)
                    if key in study.runs:
                        for r, x in zip(group,run["products"]):
                            routes = x["policies"]
                            if key == "nominal":
                                result["requests"][cat.value+str(r["index"])] = routes["M5"]["decision"] or "ERROR"
                            check((source,idx,cat,key),r["outcomes"][key],
                                  [routes[p]["actual_output"] for p in ("M1","M2","M3","M4")])
                            result["outcomes"].setdefault(cat.value+str(r["index"]),{})[key] = routes["M5"]["actual_output"]
                    else:
                        totals = result["speed"].setdefault(key, [[0]*6 for _ in range(5)])
                        for j,policy in enumerate(("M1","M2","M3","M4","M5")):
                            totals[j] = [a+b for a,b in zip(totals[j],metrics(run,policy))]
            for key, totals in result["speed"].items():
                reference = (data["simulation"][("filtered" if idx else "raw")+key] if source=="video"
                             else data["models"]["fusion"+str(idx)]["simulation"]["clip"+key])
                check((source,idx,key), reference,totals[:4])
                result["speed"][key] = totals[4]
    return archive


if __name__ == "__main__":
    before, rest = PAGE.read_text().split(START)
    raw, after = rest.split("</script>",1)
    data = json.loads(raw)
    data["m5"] = build(data)
    PAGE.write_text(before+START+json.dumps(data, ensure_ascii=False, separators=(",",":"))+"</script>"+after)
