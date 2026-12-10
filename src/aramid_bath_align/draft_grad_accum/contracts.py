"""Contracts for version-bound gradient accumulation and L2 clipping."""

from dataclasses import dataclass
from decimal import Decimal


class AccumulationVersionError(ValueError):
    """Raised when accumulated gradients cross incompatible rule versions or revisions."""


@dataclass(frozen=True, slots=True)
class GradAccumBuffer:
    """Immutable snapshot of unnormalized accumulated gradient state."""

    rule_version: str
    base_revision: int
    micro_batches_seen: int
    valid_count: int
    weight_sum: Decimal
    grad_sums: tuple[Decimal, ...]


@dataclass(frozen=True, slots=True)
class GradStepOutcome:
    """Result of finalizing an accumulated gradient step."""

    rule_version: str
    base_revision: int
    applied: bool
    next_step_index: int
    effective_lr: float
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    l2_param_delta: float
    mean_gradient: tuple[float, ...]
    updated_weights: tuple[float, ...]
