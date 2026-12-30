"""Route a tracked product using the same virtual gates as the experiment."""
from dataclasses import replace
from decimal import Decimal as D

from ..conveyor import PRIMARY, REVIEW, FALLBACK, RoutingState, _route
from ..decisions import decide
from ..domain import Product, CategoryThreshold, DecisionStrategy, InputError

NS = 1_000_000_000
GATES = {PRIMARY: D(0), REVIEW: D(".15"), FALLBACK: D(".30")}


def route_product(product, threshold, timing, strategy, state):
    """Timing is relative to first observation, including selection and worker delay."""
    points = {key: replace(timing, distance_to_rejector_m=timing.distance_to_rejector_m + offset)
              for key, offset in GATES.items()}
    request = decide(DecisionStrategy.M2 if strategy == "M5" else DecisionStrategy.M4,
                     product, timing, {product.category: threshold})
    free = state.primary_free_s
    route = _route(request, product, threshold, points, state, strategy, lambda *a, **kw: None,
                   threshold.tau if threshold else D(0))
    route.update(strategy=strategy, primary_free_before_s=str(free),
                 observed_s=str(product.injection_time_s), processing_s=str(timing.processing_time_s),
                 primary_distance_m=str(timing.distance_to_rejector_m),
                 slack_ms={k: float((t.available_time_s-t.required_time_s)*1000) for k,t in points.items()})
    if threshold is None:
        route["risk_limit"] = None
    return {k: str(v) if isinstance(v,D) else v for k,v in route.items()}


def route_track(session, track, timing, turn_ns, service_ns, result):
    settings = session["settings"]
    batch = 12 if settings.source == "video" else 100
    index = session.get("routed", 0)
    state = session.setdefault("routing", RoutingState(batch * settings.quota // 100))
    if index % batch == 0:
        state.reviews_used = 0
    # Use the original deadline, not the nonnegative remaining time displayed at
    # the first gate. Late products have already consumed some downstream time.
    observed = track.observed_ns
    timing = replace(timing,
                     distance_to_rejector_m=D(track.deadline_ns-observed)/NS * timing.conveyor_speed_m_s,
                     processing_time_s=D(turn_ns-observed+service_ns)/NS)
    product = Product(track.product_id, settings.category, D(observed)/NS,
                      score=D(str(result["score"])) if result["score"] is not None else None,
                      error=(InputError(result.get("error") or InputError.INVALID_IMAGE)
                             if result["score"] is None else None))
    threshold = (CategoryThreshold(D(str(result["tau"])), D(str(result["delta"])))
                 if result["tau"] is not None else None)
    route = route_product(product, threshold, timing, settings.strategy, state)
    route.update(batch=index//batch+1, position=index%batch+1, batch_size=batch,
                 quota_percent=settings.quota, capacity=state.review_limit)
    session["routed"] = index+1
    # The existing inspection log flags unscored inputs for manual attention.
    # Their simulated output is ERROR, and they never consume a REVIEW slot.
    if product.score is not None:
        result.update(decision=route["actual_output"], rejected_on_time=route["rejected_on_time"],
                      reason=route["reason"])
    return route


EXPORT_FIELDS = ("strategy", "request", "commands", "actual_output", "exit_point",
                 "routing_reasons", "batch", "position", "capacity", "slots_before",
                 "slots_after", "primary_slack_ms", "review_slack_ms", "fallback_slack_ms")


def export_routes(directory, rows):
    """Attach recorded routes to exports without changing the inspection database."""
    import json
    import re

    for row in rows:
        if row["source"] == "file" or not re.fullmatch("[a-f0-9]{32}", row["product_id"]):
            continue
        try:
            routing = json.loads((directory/row["product_id"]/"evidence.json").read_bytes()).get("routing")
        except (OSError, ValueError):
            continue
        if routing:
            row.update({k:routing[k] for k in ("strategy","actual_output","exit_point","batch","position",
                                               "capacity","slots_before","slots_after")})
            row.update(request=routing["decision"], commands="|".join(routing["commands"]),
                       routing_reasons="|".join(routing["routing_reasons"]),
                       primary_slack_ms=routing["slack_ms"][PRIMARY],
                       review_slack_ms=routing["slack_ms"][REVIEW],
                       fallback_slack_ms=routing["slack_ms"][FALLBACK])
