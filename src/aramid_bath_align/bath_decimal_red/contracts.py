"""Contracts for Decimal canonical-key exact gradient and lane reductions."""

from dataclasses import dataclass
from decimal import Decimal


class ReductionVersionError(ValueError):
    """Raised when reduction inputs have inconsistent rule versions or dimensions."""


@dataclass(frozen=True, slots=True)
class DecimalGradPartial:
    """Exact unnormalized Decimal partial accumulator for one micro-batch or shard."""

    rule_version: str
    base_revision: int
    valid_count: int
    weight_sum: Decimal
    grad_sums: tuple[Decimal, ...]
    loss_sum: Decimal
    pred_sum: Decimal
    lane_keys: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class LaneResidualSummary:
    """Per-lane residual and tension dispersion summary."""

    lane_id: str
    sample_count: int
    mean_abs_residual: float
    max_abs_residual: float
    mean_risk_score: float
    max_tension_z: float


@dataclass(frozen=True, slots=True)
class ReducedBatchSummary:
    """Merged exact reduction across all micro-batches and bath lanes."""

    batch_id: str
    rule_version: str
    base_revision: int
    payload_digest: str
    merged_partial: DecimalGradPartial
    lane_summaries: tuple[LaneResidualSummary, ...]
    mean_loss: float
    mean_risk_score: float
    canonical_checksum: str
