"""Contracts for batch-entry shadow trials, evidence accumulation, and rule takeover."""

from dataclasses import dataclass, field

from aramid_bath_align.aramid_rule_wal.contracts import BathRuleSpec, TrialEvidence

__all__ = [
    "BathRuleSpec",
    "PromotionDecision",
    "ShadowTrialOutcome",
    "TakeoverResult",
    "TrialEvidence",
    "TrialPolicy",
    "TrialStatus",
]


@dataclass(frozen=True, slots=True)
class TrialPolicy:
    """Promotion gate for a shadow candidate rule.

    A candidate only takes over once it has seen enough batches (including
    enough rare operating conditions), its mean risk estimate beats the
    incumbent by ``min_risk_edge``, it introduces no new false replenishment
    calls, and it clears at least ``min_false_positive_reduction`` of the
    incumbent's observed false alarms.
    """

    min_batches: int = 12
    min_rare_witnesses: int = 3
    min_risk_edge: float = 0.02
    max_shadow_false_positives: int = 0
    min_false_positive_reduction: int = 1
    rare_risk_threshold: float = 0.62

    def validate(self) -> None:
        if self.min_batches <= 0:
            raise ValueError("min_batches must be positive")
        if self.min_rare_witnesses < 0:
            raise ValueError("min_rare_witnesses must be non-negative")
        if self.min_rare_witnesses > self.min_batches:
            raise ValueError("min_rare_witnesses cannot exceed min_batches")
        if not (0.0 <= self.min_risk_edge < 1.0):
            raise ValueError("min_risk_edge must be within [0, 1)")
        if self.max_shadow_false_positives < 0:
            raise ValueError("max_shadow_false_positives must be non-negative")
        if self.min_false_positive_reduction < 0:
            raise ValueError("min_false_positive_reduction must be non-negative")
        if not (0.0 < self.rare_risk_threshold <= 1.0):
            raise ValueError("rare_risk_threshold must be within (0, 1]")


@dataclass(frozen=True, slots=True)
class ShadowTrialOutcome:
    """Per-batch comparison between the incumbent rule and a trial candidate.

    The operational rule remains the incumbent: ``official_bath_action`` is the
    verdict that gets committed and audited. ``shadow_bath_action`` is advisory
    only and is surfaced so the field team can inspect trial suggestions.
    """

    batch_id: str
    incumbent_rule_version: str
    candidate_rule_version: str
    official_bath_action: str
    shadow_bath_action: str
    incumbent_risk_score: float
    shadow_risk_score: float
    risk_delta: float
    is_rare_condition: bool
    official_false_positive: bool
    shadow_false_positive: bool
    valid_count: int
    elapsed_ms: float
    peak_memory_kib: float
    advisory_only: bool = True


@dataclass(frozen=True, slots=True)
class PromotionDecision:
    """Verdict on whether accumulated trial evidence justifies taking over."""

    ready: bool
    reason: str
    batches_seen: int
    rare_witnesses: int
    risk_edge: float
    false_positive_reduction: int
    shadow_false_positives: int
    candidate_rule_version: str
    incumbent_rule_version: str


@dataclass(frozen=True, slots=True)
class TakeoverResult:
    """Outcome of atomically publishing a candidate as the active operating rule."""

    promoted: bool
    reason: str
    previous_revision: int
    active_revision: int
    previous_rule_version: str
    active_rule_version: str
    step_index: int
    weights: tuple[float, ...]
    decision: PromotionDecision


@dataclass(frozen=True, slots=True)
class TrialStatus:
    """Read-only view of the installed candidate and its evidence."""

    candidate_installed: bool
    candidate_rule: BathRuleSpec | None
    evidence: TrialEvidence | None
    last_outcome: ShadowTrialOutcome | None = field(default=None)
