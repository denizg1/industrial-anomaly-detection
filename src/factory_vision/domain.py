"""Domain types for virtual products and sorting decisions."""

from dataclasses import dataclass
from decimal import Decimal
from enum import Enum
from typing import Optional


class Category(str, Enum):
    METAL_NUT = "metal_nut"
    HAZELNUT = "hazelnut"
    BOTTLE = "bottle"


class Decision(str, Enum):
    PASS = "PASS"
    REJECT = "REJECT"
    REVIEW = "REVIEW"


class DecisionStrategy(str, Enum):
    M1 = "M1"
    M2 = "M2"
    M3 = "M3"
    M4 = "M4"


class InputError(str, Enum):
    INVALID_IMAGE = "invalid_image"
    INFERENCE_FAILURE = "inference_failure"


class UnscorableImage(ValueError):
    """An image lacks the visual evidence required by its inspection profile."""


class DecisionReason(str, Enum):
    BELOW_THRESHOLD = "below_threshold"
    AT_OR_ABOVE_THRESHOLD = "at_or_above_threshold"
    UNCERTAIN = "uncertain"
    DEADLINE_MISSED = "deadline_missed"
    INPUT_ERROR = "input_error"


@dataclass(frozen=True)
class StrategyDecision:
    decision: Optional[Decision]
    reasons: tuple[DecisionReason, ...]
    error: Optional[InputError] = None

    @property
    def reason(self) -> DecisionReason:
        return self.reasons[0]


def _require_finite(value: Decimal, name: str) -> None:
    if not isinstance(value, Decimal) or not value.is_finite():
        raise ValueError(f"{name} must be a finite Decimal")


@dataclass(frozen=True)
class Product:
    product_id: str
    category: Category
    injection_time_s: Decimal
    score: Optional[Decimal] = None
    error: Optional[InputError] = None

    def __post_init__(self) -> None:
        if not isinstance(self.product_id, str) or not self.product_id.strip():
            raise ValueError("product_id must be a nonempty string")
        _require_finite(self.injection_time_s, "injection_time_s")
        if self.injection_time_s < 0:
            raise ValueError("injection_time_s must be nonnegative")
        if (self.score is None) == (self.error is None):
            raise ValueError("a product must provide exactly one of score or error")
        if self.score is not None:
            _require_finite(self.score, "score")


@dataclass(frozen=True)
class CategoryThreshold:
    tau: Decimal
    delta: Decimal

    def __post_init__(self) -> None:
        _require_finite(self.tau, "tau")
        _require_finite(self.delta, "delta")
        if self.delta < 0:
            raise ValueError("delta must be nonnegative")


@dataclass(frozen=True)
class TimingParameters:
    conveyor_speed_m_s: Decimal
    distance_to_rejector_m: Decimal
    processing_time_s: Decimal
    actuator_time_s: Decimal
    safety_margin_s: Decimal

    def __post_init__(self) -> None:
        _require_finite(self.conveyor_speed_m_s, "conveyor_speed_m_s")
        if self.conveyor_speed_m_s <= 0:
            raise ValueError("conveyor_speed_m_s must be positive")
        for name in (
            "distance_to_rejector_m",
            "processing_time_s",
            "actuator_time_s",
            "safety_margin_s",
        ):
            value = getattr(self, name)
            _require_finite(value, name)
            if value < 0:
                raise ValueError(f"{name} must be nonnegative")

    @property
    def available_time_s(self) -> Decimal:
        """Total travel time from image acquisition to the sorting point."""
        return self.distance_to_rejector_m / self.conveyor_speed_m_s

    @property
    def remaining_time_s(self) -> Decimal:
        """Legacy name for the acquisition-to-sorting time budget."""
        return self.available_time_s

    @property
    def required_time_s(self) -> Decimal:
        return self.processing_time_s + self.actuator_time_s + self.safety_margin_s

    @property
    def deadline_met(self) -> bool:
        return self.required_time_s * self.conveyor_speed_m_s <= self.distance_to_rejector_m


@dataclass(frozen=True)
class SimulationResult:
    product: Product
    timing: TimingParameters
    decision: Decision
    reason: DecisionReason
    remaining_time_s: Decimal
    required_time_s: Decimal
    deadline_met: bool
    decision_deadline_s: Decimal
    rejected_on_time: bool
