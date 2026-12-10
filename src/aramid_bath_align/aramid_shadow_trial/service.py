"""Batch-entry shadow rule trials: advisory risk scoring without touching official state."""

from dataclasses import replace
import time

from aramid_bath_align.aramid_rule_wal.contracts import BathRuleSpec, LedgerSnapshot, TrialEvidence
from aramid_bath_align.bath_decimal_red.contracts import ReducedBatchSummary
from aramid_bath_align.bath_decimal_red.service import BathDecimalReducer
from aramid_bath_align.coag_batch_ingest.contracts import IngestedBatch
from aramid_bath_align.draft_grad_accum.service import DraftGradAccumulator
from aramid_bath_align.filament_break_gate.contracts import GateDecision
from aramid_bath_align.aramid_shadow_trial.contracts import (
    PromotionDecision,
    ShadowTrialOutcome,
    TrialPolicy,
)
from aramid_bath_align.tow_pad_masker.service import TowPadMasker


def shadow_bath_action(rule: BathRuleSpec, mean_risk: float, valid_count: int) -> str:
    """Derive an advisory replenishment verdict from a rule's own thresholds."""
    if valid_count <= 0:
        return "NO_VALID_SAMPLES"
    if mean_risk >= rule.replenish_threshold:
        return "REPLENISH_DMSO"
    if mean_risk <= rule.dilute_threshold:
        return "DILUTE_H2O"
    return "HOLD_STEADY"


def _observed_mean_label(ingested: IngestedBatch) -> tuple[float, int]:
    total = 0.0
    count = 0
    for mb in ingested.micro_batches:
        for slot in mb.slots:
            if slot.is_pad or slot.sample is None:
                continue
            total += slot.sample.break_risk_label
            count += 1
    return (total / count if count else 0.0), count


class ShadowTrialEvaluator:
    """Runs a candidate rule over the already-sliced batch and reports advisory drift.

    The incumbent snapshot is never mutated. The candidate reuses the ingested
    micro-batch layout and only re-scales features, so the extra cost is one
    linear pass (masking + exact reduction), not a second ingest.
    """

    def __init__(
        self,
        policy: TrialPolicy | None = None,
        reducer: BathDecimalReducer | None = None,
        masker: TowPadMasker | None = None,
    ) -> None:
        self._policy = policy or TrialPolicy()
        self._policy.validate()
        self._reducer = reducer or BathDecimalReducer()
        self._masker = masker or TowPadMasker()

    @property
    def policy(self) -> TrialPolicy:
        return self._policy

    def evaluate(
        self,
        ingested: IngestedBatch,
        incumbent_snapshot: LedgerSnapshot,
        candidate_rule: BathRuleSpec,
        official_decision: GateDecision,
        official_assay_mean_label: float | None = None,
    ) -> tuple[ShadowTrialOutcome, ReducedBatchSummary]:
        """Compare candidate risk against the incumbent's committed verdict."""
        candidate_rule.validate()
        if candidate_rule.version_id == incumbent_snapshot.rule_version:
            raise ValueError("candidate rule must differ from the incumbent rule version")

        t0 = time.perf_counter()
        # Reuse the sliced layout with the candidate's rule-version tag to satisfy
        # the masker's version guard without paying for a second ingest/digest.
        shadow_ingested = replace(ingested, rule_version=candidate_rule.version_id)
        shadow_bundle = self._masker.mask_and_scale(
            ingested=shadow_ingested,
            rule=candidate_rule,
            quarantined_lanes=incumbent_snapshot.quarantined_lanes,
        )
        shadow_snapshot = replace(
            incumbent_snapshot,
            rule_version=candidate_rule.version_id,
            rule=candidate_rule,
        )
        shadow_reduced = self._reducer.reduce_bundle(bundle=shadow_bundle, snapshot=shadow_snapshot)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        incumbent_risk = official_decision.mean_risk_score
        shadow_risk = shadow_reduced.mean_risk_score
        shadow_action = shadow_bath_action(candidate_rule, shadow_risk, shadow_reduced.merged_partial.valid_count)
        official_action = official_decision.bath_action

        observed_label, observed_count = (
            (official_assay_mean_label, shadow_reduced.merged_partial.valid_count)
            if official_assay_mean_label is not None
            else _observed_mean_label(ingested)
        )
        # A false positive is a DMSO replenishment call while the observed
        # break-risk label stays under that rule's own replenish threshold.
        official_false_positive = (
            official_action == "REPLENISH_DMSO"
            and observed_count > 0
            and observed_label < incumbent_snapshot.rule.replenish_threshold
        )
        shadow_false_positive = (
            shadow_action == "REPLENISH_DMSO"
            and observed_count > 0
            and observed_label < candidate_rule.replenish_threshold
        )
        is_rare = any(
            lane.max_tension_z >= candidate_rule.long_tail_z for lane in shadow_reduced.lane_summaries
        ) or shadow_risk >= self._policy.rare_risk_threshold

        outcome = ShadowTrialOutcome(
            batch_id=ingested.batch_id,
            incumbent_rule_version=incumbent_snapshot.rule_version,
            candidate_rule_version=candidate_rule.version_id,
            official_bath_action=official_action,
            shadow_bath_action=shadow_action,
            incumbent_risk_score=incumbent_risk,
            shadow_risk_score=shadow_risk,
            risk_delta=incumbent_risk - shadow_risk,
            is_rare_condition=is_rare,
            official_false_positive=official_false_positive,
            shadow_false_positive=shadow_false_positive,
            valid_count=shadow_reduced.merged_partial.valid_count,
            elapsed_ms=elapsed_ms,
            peak_memory_kib=0.0,
            advisory_only=True,
        )
        return outcome, shadow_reduced

    def decide_promotion(
        self,
        evidence: TrialEvidence,
        candidate_version: str,
    ) -> PromotionDecision:
        """Evaluate accumulated evidence against the takeover gate."""
        readiness = (
            evidence.batches_seen >= self._policy.min_batches,
            evidence.rare_witnesses >= self._policy.min_rare_witnesses,
            evidence.risk_edge() >= self._policy.min_risk_edge,
            evidence.shadow_false_positives <= self._policy.max_shadow_false_positives,
            evidence.false_positive_reduction() >= self._policy.min_false_positive_reduction,
        )
        labels = (
            f"batches {evidence.batches_seen}/{self._policy.min_batches}",
            f"rare {evidence.rare_witnesses}/{self._policy.min_rare_witnesses}",
            f"risk_edge {evidence.risk_edge():.4f}/{self._policy.min_risk_edge}",
            f"shadow_false_pos {evidence.shadow_false_positives}/{self._policy.max_shadow_false_positives}",
            f"fp_reduction {evidence.false_positive_reduction()}/{self._policy.min_false_positive_reduction}",
        )
        ready = all(readiness)
        reason = "ready_for_takeover" if ready else "waiting: " + ", ".join(
            label for label, ok in zip(labels, readiness) if not ok
        )
        return PromotionDecision(
            ready=ready,
            reason=reason,
            batches_seen=evidence.batches_seen,
            rare_witnesses=evidence.rare_witnesses,
            risk_edge=evidence.risk_edge(),
            false_positive_reduction=evidence.false_positive_reduction(),
            shadow_false_positives=evidence.shadow_false_positives,
            candidate_rule_version=candidate_version,
            incumbent_rule_version=evidence.incumbent_rule_version,
        )
