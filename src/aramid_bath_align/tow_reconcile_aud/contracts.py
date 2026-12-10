"""Contracts for reconciliation summaries and pipeline audit orchestration."""

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class BatchProcessRequest:
    """End-to-end request to ingest, align, accumulate, arbitrate, and audit a batch."""

    batch_id: str
    idempotency_key: str
    records: list[dict[str, object]]
    window_start_ms: int
    window_end_ms: int
    batch_size: int = 8
    late_grace_ms: int = 1500
    expected_revision: int | None = None
    rule_version: str | None = None
    pad_tail: bool = True
    reject_future_strict: bool = True
    created_at_ms: int = 0


@dataclass(frozen=True, slots=True)
class ReconcileReport:
    """Reconciliation summary produced after evaluating or committing a batch."""

    batch_id: str
    committed: bool
    deduplicated: bool
    stale_blocked: bool
    status: str
    rule_version: str
    base_revision: int
    committed_revision: int
    step_index: int
    bath_action: str
    valid_count: int
    padded_count: int
    sentinel_count: int
    expired_count: int
    quarantined_lanes: tuple[str, ...]
    downweighted_lanes: tuple[str, ...]
    mean_loss: float
    mean_risk_score: float
    l2_param_delta: float
    canonical_checksum: str
    weights: tuple[float, ...]
    detail: str
    trial_active: bool = False
    trial_candidate_rule_version: str = ""
    shadow_bath_action: str = ""
    shadow_risk_score: float = 0.0
    shadow_risk_delta: float = 0.0
    trial_advisory: str = ""
    takeover_ready: bool = False
    takeover_promoted: bool = False


@dataclass(frozen=True, slots=True)
class AuditSnapshotView:
    """Aggregated audit journal and batch status view."""

    active_revision: int
    active_rule_version: str
    step_index: int
    weights: tuple[float, ...]
    quarantined_lanes: tuple[str, ...]
    batches: tuple[dict[str, object], ...]
    audit_events: tuple[dict[str, object], ...] = field(default_factory=tuple)
