"""Pure decision policies for the same product and conveyor scenario."""

from typing import Mapping

from .domain import (
    Category,
    CategoryThreshold,
    Decision,
    DecisionReason,
    DecisionStrategy,
    Product,
    SimulationResult,
    StrategyDecision,
    TimingParameters,
)


def decide(
    strategy: DecisionStrategy,
    product: Product,
    timing: TimingParameters,
    thresholds: Mapping[Category, CategoryThreshold],
) -> StrategyDecision:
    """Evaluate a precomputed score. An unscored product carries an error without a decision."""
    strategy = DecisionStrategy(strategy)
    if product.score is None:
        return StrategyDecision(None, (DecisionReason.INPUT_ERROR,), product.error)

    threshold = thresholds[product.category]
    reasons = []
    if strategy in (DecisionStrategy.M2, DecisionStrategy.M4):
        if abs(product.score - threshold.tau) <= threshold.delta:
            reasons.append(DecisionReason.UNCERTAIN)
    if strategy in (DecisionStrategy.M3, DecisionStrategy.M4):
        if not timing.deadline_met:
            reasons.append(DecisionReason.DEADLINE_MISSED)
    if reasons:
        return StrategyDecision(Decision.REVIEW, tuple(reasons))
    if product.score >= threshold.tau:
        return StrategyDecision(Decision.REJECT, (DecisionReason.AT_OR_ABOVE_THRESHOLD,))
    return StrategyDecision(Decision.PASS, (DecisionReason.BELOW_THRESHOLD,))


def _legacy_result(
    product: Product,
    timing: TimingParameters,
    outcome: StrategyDecision,
) -> SimulationResult:
    # Existing inspection logs represent input errors as REVIEW.
    decision = outcome.decision if outcome.decision is not None else Decision.REVIEW
    deadline_met = timing.deadline_met
    remaining_time_s = timing.available_time_s
    return SimulationResult(
        product=product,
        timing=timing,
        decision=decision,
        reason=outcome.reason,
        remaining_time_s=remaining_time_s,
        required_time_s=timing.required_time_s,
        deadline_met=deadline_met,
        decision_deadline_s=(
            product.injection_time_s
            + remaining_time_s
            - timing.actuator_time_s
            - timing.safety_margin_s
        ),
        rejected_on_time=decision is Decision.REJECT and deadline_met,
    )


def fixed_threshold(
    product: Product,
    timing: TimingParameters,
    thresholds: Mapping[Category, CategoryThreshold],
) -> SimulationResult:
    """Expose M1 in the legacy inspection result format."""
    return _legacy_result(product, timing, decide(DecisionStrategy.M1, product, timing, thresholds))


def deadline_aware(
    product: Product,
    timing: TimingParameters,
    thresholds: Mapping[Category, CategoryThreshold],
) -> SimulationResult:
    """Expose M4 in the legacy inspection result format."""
    return _legacy_result(product, timing, decide(DecisionStrategy.M4, product, timing, thresholds))
