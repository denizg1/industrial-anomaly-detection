"""Replay a local academic score bundle or a small illustrative conveyor demo."""

from dataclasses import asdict, dataclass
from decimal import Decimal
from itertools import product
from pathlib import Path

from ..conveyor import Observation, Scenario, SortingPoint, simulate
from ..domain import Category, CategoryThreshold, InputError
from ..evaluation import summarize
from ..experiment import load_settings, run


DEMO = Scenario(
    name="demo", speed_m_s=Decimal("1.5"), distance_m=Decimal("0.25"),
    injection_interval_s=Decimal("0.20"),
    actuator_s=Decimal("0.03"), safety_s=Decimal("0.01"),
    processing_times_s=(Decimal("0.06"), Decimal("0.14"), Decimal("0.20")),
    review_point=SortingPoint(Decimal("0.40"), Decimal("0.03"), Decimal("0.01")),
    fallback_point=SortingPoint(Decimal("0.58"), Decimal("0.03"), Decimal("0.01")),
)


def describe(name, scenario):
    return {
        "id": name, "timing": scenario.name, "capacity": float(scenario.review_capacity_ratio),
        "speed_m_s": float(scenario.speed_m_s),
    }


def demo_report(include_m5=False):
    scores = ("0.30", "0.91", "0.58", "0.62", "0.65", "0.97", "0.56", "0.28", "0.80", None)
    labels = ("normal", "anomalous", "normal", "anomalous", "normal",
              "anomalous", "anomalous", "normal", "anomalous", "normal")
    products = [
        Observation(
            product_id=f"DEMO-{index + 1:02d}", category=category, image_path=None, ground_truth=label,
            score=Decimal(value) if value is not None else None,
            error=InputError.INVALID_IMAGE if value is None else None,
            inference_ms=None, decision_ms=None, read_ms=None,
        )
        for index, (category, (value, label)) in enumerate(product(Category, zip(scores, labels)))
    ]
    threshold = CategoryThreshold(Decimal("0.60"), Decimal("0.05"))
    simulation = simulate(DEMO, products, dict.fromkeys(Category, threshold), 42,
                          risk_limits=dict.fromkeys(Category, threshold.tau) if include_m5 else None,
                          include_baselines=include_m5)
    return {
        "metadata": {"dataset": "Sentetik demo", "model_id": None, "seed": 42,
                     "products": len(products)},
        "config": asdict(DEMO),
        "summary": summarize(DEMO.name, simulation["products"], include_aggregate=True),
        **simulation,
    }


@dataclass(frozen=True)
class ExperimentInputs:
    manifest: Path
    config: Path
    scores: Path

    def has_academic_scores(self):
        return all(path.is_file() for path in (self.manifest, self.config, self.scores))

    def catalog(self):
        sources = {"demo": [describe(DEMO.name, DEMO)]}
        if self.has_academic_scores():
            _, _, scenarios = load_settings(self.config)
            sources["mvtec"] = [describe(name, scenario) for name, scenario in scenarios]
            if self.config.with_name("m5_policy.json").is_file():
                from ..m5 import low_capacity_runs

                runs = dict(scenarios)
                runs.update(low_capacity_runs(runs))
                sources["m5"] = [describe(name, scenario) for name, scenario in runs.items()]
        return sources

    def compare(self, source, scenario, *, include_m5=False):
        if source == "demo" and scenario == DEMO.name:
            return {"source": source, "scenario": scenario, **demo_report(include_m5)}
        if source == "m5":
            from ..m5 import Study, low_capacity_runs

            name, clock, mix, order = scenario.split("|")
            study = Study(self.manifest, self.config, self.scores)
            study.runs.update(low_capacity_runs(study.runs))
            return study.replay(name, clock, mix, int(order))
        if source != "mvtec":
            raise ValueError("Veri kaynağı veya senaryo geçersiz.")
        if not self.has_academic_scores():
            raise FileNotFoundError("Yerel MVTec AD skor dosyası, manifest veya deney ayarı bulunamadı.")

        if include_m5 and self.config.with_name("m5_policy.json").is_file():
            from ..m5 import Study
            study = Study(self.manifest, self.config, self.scores)
            report = study.replay(scenario, "synthetic", "full", study.seed, include_baselines=True)
            report.update(source=source, scenario=scenario)
            return report
        report = run(None, self.manifest, None, self.config, self.scores, scenario_name=scenario)
        return {
            "source": source, "scenario": scenario, "metadata": report["metadata"],
            "config": report["metadata"]["scenarios"][0],
            "summary": report["summary"], **report["scenarios"][scenario],
        }
