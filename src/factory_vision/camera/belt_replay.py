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
    timing = TimingParameters(**{key: Decimal(value) for key, value in evidence["timing"].items()})
    with Image.open(directory / "first.png") as image:
        first = image.convert("RGB")
    with Image.open(directory / "frame.png") as image:
        selected = image.crop(metadata["analysis_box"]).convert("RGB")

    views = []
    for frame in evidence.get("shell_frames", []):
        with Image.open(directory / f"shell-{int(frame)}.png") as crop, Image.open(
                directory / f"shell-{int(frame)}-mask.png") as mask:
            views.append((frame, crop.convert("RGB"), mask.convert("L")))
    comparisons = []
    aligned_bottle = category == Category.BOTTLE and getattr(model, "aligned_bottle", False)
    stationary_turn = evidence.get("decision_budget_start") == "processing_turn"
    reference_ms = evidence.get("simulated_processing_reserve_ms", evidence["inference_ms"]) or 0
    for stage, image, spent_ms in (
        ("first", first, evidence["first"]["offset_ms"]),
        ("selected", selected, evidence["selection_ms"]),
    ):
        stage_timing = timing
        if stage == "first" and "remaining_at_first_ms" in evidence:
            first_s = Decimal(str(evidence["remaining_at_first_ms"])) / 1000
            stage_timing = replace(timing, distance_to_rejector_m=first_s * timing.conveyor_speed_m_s)
        mask = None
        if hasattr(model, "score_foreground") and (not aligned_bottle or getattr(model, "hybrid", False)):
            with Image.open(directory / f"{stage}-mask.png") as source:
                mask = source.convert("L")
        for foreground in (False, True) if mask is not None else (False,):
            settings = evidence
            if foreground != evidence.get("foreground", False):
                settings = evidence.get("alternate_threshold", evidence)
            threshold = CategoryThreshold(Decimal(str(settings["tau"])), Decimal(str(settings["delta"])))
            scorer = model
            if category == Category.HAZELNUT and hasattr(model, "for_shell"):
                extra = [(n, im, m if foreground else None) for n, im, m in views] if stage == "selected" else []
                scorer = model.for_shell(extra, threshold)
            score, error, detail, measured_ms = score_image(category, image, scorer, foreground=mask if foreground else None)
            processing_ms = spent_ms + reference_ms
            if evidence.get("decision_budget_start") == "position":
                # Recorded travel time already excludes selection and queue delays.
                processing_ms = evidence["processing_budget_used_ms"]
            elif stationary_turn:
                processing_ms = evidence["processing_budget_used_ms"] if stage == "selected" else reference_ms
            elif stage == "selected" and evidence.get("timing_clock") == "video":
                processing_ms = evidence["simulated_processing_ms"]
            used_s = Decimal(str(processing_ms)) / 1000
            route_time = replace(stage_timing, processing_time_s=used_s)
            product = Product(metadata["product_id"], category, Decimal(0), score=score, error=error)
            if "routing" in evidence:
                from .belt_routing import route_product
                from ..conveyor import RoutingState
                log = evidence["routing"]
                product = replace(product, injection_time_s=Decimal(log["observed_s"]))
                elapsed = (Decimal(evidence["first_turn_s"]) - product.injection_time_s + used_s
                           if stage == "first" else Decimal(log["processing_s"]))
                route_time = replace(timing, distance_to_rejector_m=Decimal(log["primary_distance_m"]),
                                     processing_time_s=elapsed)
                state = RoutingState(log["capacity"], log["capacity"]-log["slots_before"],
                                     Decimal(log["primary_free_before_s"]))
                action = route_product(product, threshold, route_time, log["strategy"], state)["actual_output"]
            else:
                decision = decide(DecisionStrategy.M4, product, route_time, {category: threshold})
                action = "ERROR" if decision.decision is None else decision.decision.value
            comparisons.append({
                "frame": stage, "foreground": foreground, "score": None if score is None else float(score),
                "aligned_bottle": aligned_bottle, "tau": float(threshold.tau), "delta": float(threshold.delta),
                "decision": action,
                "remaining_ms": float((route_time.available_time_s - route_time.required_time_s) * 1000),
                "replay_inference_ms": measured_ms,
                "error": detail,
            })
    return comparisons
