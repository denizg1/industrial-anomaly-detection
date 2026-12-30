"""Seeded virtual conveyor with three sorting points and a finite REVIEW budget."""

from dataclasses import dataclass
from decimal import Decimal
from random import Random
from typing import Mapping, Optional

from .decisions import decide
from .domain import Category, CategoryThreshold, Decision, DecisionReason, DecisionStrategy, InputError, Product, TimingParameters


ZERO = Decimal(0)
POLICIES = tuple(strategy.value for strategy in DecisionStrategy)
PRIMARY = "primary_reject"
REVIEW = "review"
FALLBACK = "fallback_reject"


@dataclass(frozen=True)
class SortingPoint:
    distance_m: Decimal
    actuator_s: Decimal
    safety_s: Decimal

    def timing(self, speed_m_s: Decimal, processing_s: Decimal) -> TimingParameters:
        return TimingParameters(speed_m_s, self.distance_m, processing_s, self.actuator_s, self.safety_s)


@dataclass(frozen=True)
class Scenario:
    name: str
    speed_m_s: Decimal
    distance_m: Decimal
    injection_interval_s: Decimal
    actuator_s: Decimal
    safety_s: Decimal
    processing_times_s: tuple[Decimal, ...]
    review_point: Optional[SortingPoint] = None
    fallback_point: Optional[SortingPoint] = None
    review_capacity_ratio: Decimal = Decimal("0.10")

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Scenario name must be nonempty.")
        if not self.injection_interval_s.is_finite() or self.injection_interval_s <= ZERO:
            raise ValueError("Injection interval must be positive.")
        if not self.processing_times_s:
            raise ValueError("Each scenario needs at least one simulated processing time.")
        for processing in self.processing_times_s:
            self.timing(processing)
        if not self.review_capacity_ratio.is_finite() or not ZERO <= self.review_capacity_ratio <= 1:
            raise ValueError("REVIEW capacity ratio must be between 0 and 1.")
        if self.review_point is None:
            object.__setattr__(self, "review_point", SortingPoint(
                self.distance_m + Decimal("0.15"), self.actuator_s, self.safety_s,
            ))
        if self.fallback_point is None:
            object.__setattr__(self, "fallback_point", SortingPoint(
                self.review_point.distance_m + Decimal("0.15"), self.actuator_s, self.safety_s,
            ))
        for point in (self.review_point, self.fallback_point):
            point.timing(self.speed_m_s, ZERO)
        if not self.distance_m < self.review_point.distance_m < self.fallback_point.distance_m:
            raise ValueError("Sorting distances must increase from primary REJECT to REVIEW to fallback REJECT.")

    def timing(self, processing_time_s: Decimal) -> TimingParameters:
        return TimingParameters(
            self.speed_m_s, self.distance_m, processing_time_s, self.actuator_s, self.safety_s
        )

    def point_timings(self, processing_s: Decimal) -> dict:
        return {
            PRIMARY: self.timing(processing_s),
            REVIEW: self.review_point.timing(self.speed_m_s, processing_s),
            FALLBACK: self.fallback_point.timing(self.speed_m_s, processing_s),
        }


@dataclass(frozen=True)
class Observation:
    product_id: str
    category: Category
    image_path: str
    ground_truth: str
    score: Optional[Decimal]
    error: Optional[InputError]
    inference_ms: Optional[float]
    decision_ms: Optional[float]
    read_ms: Optional[float]
    error_detail: Optional[str] = None
    decision_by_policy_ms: Optional[Mapping[str, float]] = None
    file_read_and_verify_ms: Optional[float] = None


@dataclass
class RoutingState:
    review_limit: int
    reviews_used: int = 0
    primary_free_s: Decimal = ZERO


def _route(result, product, threshold, timings, state, policy, emit, risk_limit=None):
    injection = product.injection_time_s
    decision_time = injection + timings[PRIMARY].processing_time_s

    def arrival(point):
        return injection + timings[point].available_time_s

    def issue(point):
        emit(decision_time, "command_issued", policy, point)
        if not timings[point].deadline_met:
            emit(decision_time, "command_late", policy, point)
            return "late", None
        start = arrival(point) - timings[point].actuator_time_s
        if point == PRIMARY and start < state.primary_free_s:
            emit(decision_time, "actuator_busy", policy, point)
            return "rejector_busy", None
        emit(start, "actuator_started", policy, point)
        if point == PRIMARY:
            state.primary_free_s = arrival(point)
        return "on_time", start

    slots = state.review_limit - state.reviews_used
    decision = result.decision
    emit(decision_time, "decision", policy, detail=decision.value if decision else result.error.value)
    primary_command = review_command = fallback_command = None
    fallback_reason = exit_point = start = None
    output, outcome = "PASS", "passed"
    if decision is None:
        output, outcome = "ERROR", "error"
    elif policy == "M5" and decision is not Decision.PASS:
        # The M2 score band supplies the request. Only the router can see the live budget.
        reject = decision is Decision.REJECT
        if decision is Decision.REVIEW:
            if slots and timings[REVIEW].deadline_met:
                review_command, start = issue(REVIEW)
                state.reviews_used += 1
                output, outcome, exit_point = "REVIEW", "review", REVIEW
            else:
                fallback_reason = "review_deadline_missed" if slots else "review_capacity_exceeded"
                reject = product.score >= risk_limit
                outcome = "risk_pass"
        if reject:
            if timings[PRIMARY].deadline_met:
                primary_command, start = issue(PRIMARY)
            if primary_command == "on_time":
                output, outcome, exit_point = "REJECT", "rejected", PRIMARY
            elif timings[FALLBACK].deadline_met:
                emit(decision_time, "fallback_requested", policy, FALLBACK,
                     fallback_reason or primary_command or "deadline_missed")
                fallback_command, start = issue(FALLBACK)
                output, outcome, exit_point = "REJECT", "fallback_rejected", FALLBACK
            else:
                outcome = "no_reject_time"
    elif decision is Decision.REJECT:
        primary_command, start = issue(PRIMARY)
        outcome = primary_command
        if primary_command == "on_time":
            output, outcome, exit_point = "REJECT", "rejected", PRIMARY
    elif decision is Decision.REVIEW:
        if state.reviews_used >= state.review_limit:
            fallback_reason = "review_capacity_exceeded"
        else:
            review_command, start = issue(REVIEW)
            if review_command == "on_time":
                state.reviews_used += 1
                output, outcome, exit_point = "REVIEW", "review", REVIEW
            else:
                fallback_reason = "review_deadline_missed"
        if fallback_reason:
            emit(decision_time, "fallback_requested", policy, FALLBACK, fallback_reason)
            fallback_command, start = issue(FALLBACK)
            outcome = "fallback_late"
            if fallback_command == "on_time":
                output, outcome, exit_point = "REJECT", "fallback_rejected", FALLBACK

    exit_time = decision_time if output == "ERROR" else arrival(exit_point or FALLBACK)
    emit(exit_time, "output", policy, exit_point, output)
    audit = {}
    if risk_limit is not None:
        reasons = [reason.value for reason in result.reasons]
        if product.score is not None:
            reasons.append("below_threshold" if product.score < threshold.tau else "at_or_above_threshold")
            if not timings[PRIMARY].deadline_met:
                reasons.append("deadline_missed")
            if decision is Decision.REVIEW:
                if not slots:
                    reasons.append("review_capacity_exceeded")
                if not timings[REVIEW].deadline_met:
                    reasons.append("review_deadline_missed")
                if policy == "M5" and fallback_reason:
                    reasons.append("risk_reject" if product.score >= risk_limit else "risk_pass")
            if primary_command == "rejector_busy":
                reasons.append(primary_command)
            if outcome == "no_reject_time" or fallback_command == "late":
                reasons.append("fallback_deadline_missed")
        audit = {
            "routing_reasons": list(dict.fromkeys(reasons)),
            "slots_before": slots, "slots_after": state.review_limit - state.reviews_used,
            "risk_limit": risk_limit if policy == "M5" else None,
            "commands": [point for point, status in ((PRIMARY, primary_command),
                         (REVIEW, review_command), (FALLBACK, fallback_command)) if status],
        }
    return {
        **audit,
        "decision": decision.value if decision else None,
        "reason": result.reason.value,
        "decision_reasons": tuple(reason.value for reason in result.reasons),
        "deadline_met": timings[PRIMARY].deadline_met,
        "primary_command": primary_command,
        "review_command": review_command,
        "fallback_command": fallback_command,
        "deadline_based_review": DecisionReason.DEADLINE_MISSED in result.reasons,
        "prevented_late_commands": int(
            result.reasons == (DecisionReason.DEADLINE_MISSED,) and product.score >= threshold.tau
        ),
        "fallback_reason": fallback_reason,
        "actuator_start_s": start,
        "outcome": outcome,
        "actual_output": output,
        "exit_point": exit_point,
        "exit_time_s": exit_time,
        "rejected_on_time": output == "REJECT",
    }


def _routing_totals(rows, capacity):
    successful_reviews = sum(row["actual_output"] == "REVIEW" for row in rows)
    return {
        "outputs": {name: sum(row["actual_output"] == name for row in rows)
                    for name in ("PASS", "REJECT", "REVIEW", "ERROR")},
        "requested_review_count": sum(row["decision"] == "REVIEW" for row in rows),
        "successful_review_count": successful_reviews,
        "review_capacity_limit": capacity,
        "review_capacity_utilization": successful_reviews / capacity if capacity else None,
        "review_overflow_count": sum(row["fallback_reason"] == "review_capacity_exceeded" for row in rows),
        "missed_review_deadline_count": sum(row["fallback_reason"] == "review_deadline_missed" for row in rows),
        "fallback_reject_count": sum(row["fallback_command"] is not None for row in rows),
        "successful_fallback_reject_count": sum(row["fallback_command"] == "on_time" for row in rows),
        "failed_fallback_reject_count": sum(row["fallback_command"] == "late" for row in rows),
        "deadline_based_review_count": sum(row["deadline_based_review"] for row in rows),
        "prevented_late_commands": sum(row["prevented_late_commands"] for row in rows),
        "commands": {
            point: {"issued": sum(row[key] is not None for row in rows),
                    "late": sum(row[key] == "late" for row in rows)}
            for point, key in ((PRIMARY, "primary_command"), (REVIEW, "review_command"), (FALLBACK, "fallback_command"))
        },
    }


def simulate(
    scenario: Scenario,
    observations: list[Observation],
    thresholds: Mapping[Category, CategoryThreshold],
    seed: int, *, risk_limits=None, measured=False, include_baselines=False,
) -> dict:
    if len({observation.product_id for observation in observations}) != len(observations):
        raise ValueError("The conveyor requires a unique product ID for each observation.")
    capacity = int(len(observations) * scenario.review_capacity_ratio)
    generator = Random(f"{seed}:{scenario.name}")
    worker_free = ZERO
    policies = POLICIES if risk_limits is None else ("M3", "M4", "M5")
    if risk_limits is not None and include_baselines:
        policies = (*POLICIES, "M5")
    states = {policy: RoutingState(capacity) for policy in policies}
    products = []
    events = []

    for index, observation in enumerate(observations):
        injection = index * scenario.injection_interval_s
        work_start = max(injection, worker_free)
        if measured:
            if observation.decision_ms is None:
                raise ValueError("Missing measured time")
            processing = Decimal(str(observation.decision_ms)) / 1000
            if not processing.is_finite() or processing < ZERO:
                raise ValueError("Invalid measured time")
        else:
            processing = generator.choice(scenario.processing_times_s)
        decision_time = work_start + processing
        worker_free = decision_time
        timings = scenario.point_timings(decision_time - injection)
        primary = timings[PRIMARY]
        product = Product(
            observation.product_id, observation.category, injection,
            score=observation.score, error=observation.error,
        )
        def emit(time_s, event, policy=None, point=None, detail=None):
            events.append({
                "time_s": time_s, "product_id": product.product_id, "event": event,
                "policy": policy, "point": point, "detail": detail,
            })

        emit(injection, "injected")
        emit(work_start, "processing_started")
        threshold = thresholds.get(observation.category)
        outcomes = {
            policy: _route(decide(DecisionStrategy.M2 if policy == "M5" else DecisionStrategy(policy), product, primary, thresholds),
                           product, threshold, timings, state, policy, emit,
                           None if risk_limits is None else risk_limits[product.category])
            for policy, state in states.items()
        }
        products.append({
            "product_id": product.product_id,
            "category": observation.category.value,
            "image_path": observation.image_path,
            "ground_truth": observation.ground_truth,
            "score": product.score,
            "tau": threshold.tau if threshold else None,
            "delta": threshold.delta if threshold else None,
            "error": None if product.error is None else product.error.value,
            "error_detail": observation.error_detail,
            "file_read_ms": observation.read_ms,
            "file_read_and_verify_ms": observation.file_read_and_verify_ms,
            "measured_inference_ms": observation.inference_ms,
            "measured_decision_ms": observation.decision_ms,
            "measured_decision_by_policy_ms": observation.decision_by_policy_ms or {},
            "injection_s": injection,
            "queue_wait_s": work_start - injection,
            "injected_processing_s": processing,
            "decision_s": decision_time,
            "rejector_arrival_s": injection + primary.available_time_s,
            "decision_deadline_s": injection + primary.available_time_s - primary.actuator_time_s - primary.safety_margin_s,
            "point_timing": {
                point: {"available_s": timing.available_time_s, "required_s": timing.required_time_s,
                        "deadline_met": timing.deadline_met}
                for point, timing in timings.items()
            },
            "policies": outcomes,
        })

    events.sort(key=lambda event: event["time_s"])
    return {
        "products": products,
        "events": events,
        "routing": {policy: _routing_totals([row["policies"][policy] for row in products], capacity)
                    for policy in policies},
    }
