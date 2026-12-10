"""Data contracts and errors for the aramid rule WAL ledger."""

from dataclasses import dataclass, field


class LedgerConflictError(RuntimeError):
    """Raised on optimistic lock mismatch or conflicting idempotency payload."""


class LedgerValidationError(ValueError):
    """Raised when rule definitions, revisions, or rollback targets are invalid."""


@dataclass(frozen=True, slots=True)
class BathRuleSpec:
    """Versioned coagulation bath scaling, optimization, and gate parameters."""

    version_id: str
    temp_coeff: float = 0.015
    draw_scale: float = 1.0
    base_lr: float = 0.08
    lr_decay: float = 0.02
    clip_norm: float = 1.5
    l2_reg: float = 0.01
    replenish_threshold: float = 0.62
    dilute_threshold: float = 0.32
    quarantine_z: float = 4.2
    long_tail_z: float = 2.4
    ref_temp_c: float = 65.0
    ref_dmso_pct: float = 68.0
    created_at_ms: int = 0

    def validate(self) -> None:
        if not self.version_id.strip():
            raise LedgerValidationError("version_id must be non-empty")
        if self.base_lr <= 0.0 or self.clip_norm <= 0.0 or self.draw_scale <= 0.0:
            raise LedgerValidationError("base_lr, clip_norm, and draw_scale must be positive")
        if self.dilute_threshold >= self.replenish_threshold:
            raise LedgerValidationError("dilute_threshold must be less than replenish_threshold")


@dataclass(frozen=True, slots=True)
class LedgerSnapshot:
    """Point-in-time consistent state of the active rule and model weights."""

    revision: int
    rule_version: str
    rule: BathRuleSpec
    step_index: int
    weights: tuple[float, ...]
    quarantined_lanes: tuple[str, ...]
    status: str = "ACTIVE"


@dataclass(frozen=True, slots=True)
class CommitCheckpointRequest:
    """Request payload for committing a micro-batch checkpoint."""

    batch_id: str
    idempotency_key: str
    payload_digest: str
    expected_revision: int
    rule_version: str
    step_index: int
    weights: tuple[float, ...]
    quarantined_lanes: tuple[str, ...]
    verdict: str
    audit_summary: dict[str, object] = field(default_factory=dict)
    created_at_ms: int = 0


@dataclass(frozen=True, slots=True)
class CommitCheckpointResult:
    """Outcome of a checkpoint commit attempt."""

    revision: int
    rule_version: str
    step_index: int
    weights: tuple[float, ...]
    deduplicated: bool
    status: str


@dataclass(frozen=True, slots=True)
class RollbackResult:
    """Outcome of rolling back the ledger to an earlier revision."""

    restored_revision: int
    restored_rule_version: str
    restored_step_index: int
    restored_weights: tuple[float, ...]
    rolled_back_revisions: tuple[int, ...]
    frozen_batch_ids: tuple[str, ...]
    retracted_batch_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class AuditEntry:
    """Structured audit log row stored in the ledger."""

    seq: int
    event_type: str
    revision: int
    rule_version: str
    batch_id: str
    summary: dict[str, object]
    created_at_ms: int
