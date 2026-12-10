"""Contracts for bath replenishment arbitration, lane quarantine, and parity gates."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class LaneDisposition:
    """Arbitration outcome for a single spinning position / bath lane."""

    lane_id: str
    disposition: str
    weight_factor: float
    max_tension_z: float
    max_abs_residual: float
    reason: str


@dataclass(frozen=True, slots=True)
class GateDecision:
    """Final safety and replenishment verdict for a micro-batch step."""

    batch_id: str
    rule_version: str
    base_revision: int
    commit_allowed: bool
    stale_blocked: bool
    bath_action: str
    mean_risk_score: float
    newly_quarantined_lanes: tuple[str, ...]
    downweighted_lanes: tuple[str, ...]
    lane_dispositions: tuple[LaneDisposition, ...]
    effective_weights: tuple[float, ...]
    reason: str


@dataclass(frozen=True, slots=True)
class ParityCheckOutcome:
    """Numerical parity verification between two execution modes."""

    matched: bool
    max_weight_diff: float
    max_grad_diff: float
    step_index_matched: bool
    detail: str
