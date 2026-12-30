"""Run both routing policies on the same image score and measured latency."""

from dataclasses import replace
from datetime import datetime, timezone
from decimal import Decimal
from time import perf_counter_ns
from typing import Optional

from .decisions import deadline_aware, fixed_threshold
from .domain import Category, CategoryThreshold, InputError, Product, TimingParameters, UnscorableImage


def score_image(category, image, model, error_detail=None, *, foreground=None, regions=None):
    if image is None:
        return None, InputError.INVALID_IMAGE, error_detail, None
    if model is None:
        return None, InputError.INFERENCE_FAILURE, "model_unavailable", None
    started = perf_counter_ns()
    try:
        verify = getattr(model, "category_guard", None)
        if verify is not None:
            verify(category, image)
        if regions is not None and hasattr(model, "score_with_regions"):
            score, centers = model.score_with_regions(category, image, foreground)
        else:
            score = (model.score(category, image) if foreground is None
                     else model.score_foreground(category, image, foreground))
            centers = ()
        if not score.is_finite():
            raise ValueError("The image score is not finite.")
        if regions is not None:
            regions.extend(centers)
    except UnscorableImage as failure:
        return None, InputError.INVALID_IMAGE, str(failure), None
    except Exception as failure:
        return None, InputError.INFERENCE_FAILURE, str(failure), (perf_counter_ns() - started) / 1_000_000
    return score, None, error_detail, (perf_counter_ns() - started) / 1_000_000


def inspect(
    product_id: str,
    category: Category,
    source: str,
    image,
    started_ns: int,
    acquisition_ms: float,
    conveyor: TimingParameters,
    model,
    error_detail: Optional[str] = None,
    *,
    threshold_override: Optional[CategoryThreshold] = None,
    foreground=None,
    simulated_processing_ns: Optional[int] = None,
) -> dict:
    thresholds = model.thresholds if model is not None else {}
    if threshold_override is not None:
        thresholds = {**thresholds, category: threshold_override}
    regions = []
    score, error, error_detail, inference_ms = score_image(
        category, image, model, error_detail, foreground=foreground, regions=regions,
    )

    product = Product(product_id, category, Decimal(0), score=score, error=error)
    processing_ns = perf_counter_ns() - started_ns if simulated_processing_ns is None else simulated_processing_ns
    timing = replace(conveyor, processing_time_s=Decimal(processing_ns) / 1_000_000_000)
    baseline = fixed_threshold(product, timing, thresholds)
    result = deadline_aware(product, timing, thresholds)
    decision_ms = (perf_counter_ns() - started_ns) / 1_000_000
    threshold = thresholds.get(category)
    return {
        "product_id": product_id,
        "category": category.value,
        "source": source,
        "inspected_at": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "image_path": None,
        "model_id": model.identifier if model is not None else None,
        "score": None if score is None else float(score),
        "anomaly_regions": regions,
        "tau": None if threshold is None else float(threshold.tau),
        "delta": None if threshold is None else float(threshold.delta),
        "decision": result.decision.value,
        "baseline_decision": baseline.decision.value,
        "reason": result.reason.value,
        "error": None if error is None else error.value,
        "error_detail": error_detail,
        "acquisition_ms": acquisition_ms,
        "inference_ms": inference_ms,
        "decision_ms": decision_ms,
        "remaining_ms": float(result.remaining_time_s * 1000),
        "required_ms": float(result.required_time_s * 1000),
        "deadline_met": result.deadline_met,
        "rejected_on_time": result.rejected_on_time,
    }
