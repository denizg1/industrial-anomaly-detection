"""Rescore recorded belt evidence without making a new inspection record."""

from dataclasses import replace
from decimal import Decimal

from PIL import Image

from ..decisions import decide
from ..domain import Category, CategoryThreshold, DecisionStrategy, Product, TimingParameters
from ..inspection import score_image


def compare_evidence(directory, metadata, evidence, model):
    if evidence.get("frame_issue"):
        raise ValueError("Bu kayıtta puanlanabilir bir kare bulunamadı.")
    if model is None or model.identifier != evidence["model_id"]:
        raise ValueError("Karşılaştırma için kayıtla aynı PatchCore modelini yükle.")
    category = Category(metadata["category"])
    threshold = CategoryThreshold(Decimal(str(evidence["tau"])), Decimal(str(evidence["delta"])))
    timing = TimingParameters(**{key: Decimal(value) for key, value in evidence["timing"].items()})
    with Image.open(directory / "first.png") as image:
        first = image.convert("RGB")
    with Image.open(directory / "frame.png") as image:
        selected = image.crop(metadata["analysis_box"]).convert("RGB")

    comparisons = []
    aligned_bottle = category == Category.BOTTLE and getattr(model, "aligned_bottle", False)
    stationary_turn = evidence.get("decision_budget_start") == "processing_turn"
    reference_ms = evidence.get("simulated_processing_reserve_ms", evidence["inference_ms"]) or 0
    for stage, image, spent_ms in (
        ("first", first, evidence["first"]["offset_ms"]),
        ("selected", selected, evidence["selection_ms"]),
    ):
        mask = None
        if hasattr(model, "score_foreground") and not aligned_bottle:
            with Image.open(directory / f"{stage}-mask.png") as source:
                mask = source.convert("L")
        for foreground in (False, True) if mask is not None else (False,):
            score, error, detail, measured_ms = score_image(category, image, model, foreground=mask if foreground else None)
            processing_ms = spent_ms + reference_ms
            if stationary_turn:
                processing_ms = evidence["processing_budget_used_ms"] if stage == "selected" else reference_ms
            elif stage == "selected" and evidence.get("timing_clock") == "video":
                processing_ms = evidence["simulated_processing_ms"]
            used_s = Decimal(str(processing_ms)) / 1000
            route_time = replace(timing, processing_time_s=used_s)
            product = Product(metadata["product_id"], category, Decimal(0), score=score, error=error)
            decision = decide(DecisionStrategy.M4, product, route_time, {category: threshold})
            comparisons.append({
                "frame": stage, "foreground": foreground, "score": None if score is None else float(score),
                "aligned_bottle": aligned_bottle,
                "decision": "ERROR" if decision.decision is None else decision.decision.value,
                "remaining_ms": float((timing.available_time_s - route_time.required_time_s) * 1000),
                "replay_inference_ms": measured_ms,
                "error": detail,
            })
    return comparisons
