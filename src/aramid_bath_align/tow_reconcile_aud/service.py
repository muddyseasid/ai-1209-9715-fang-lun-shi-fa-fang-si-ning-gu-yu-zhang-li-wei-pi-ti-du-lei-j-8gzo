"""End-to-end reconciliation and audit journal orchestrator."""

import hashlib
import json

from aramid_bath_align.aramid_rule_wal.contracts import (
    BathRuleSpec,
    CommitCheckpointRequest,
    LedgerConflictError,
    RollbackResult,
)
from aramid_bath_align.aramid_rule_wal.service import RuleWalLedger
from aramid_bath_align.aramid_shadow_trial.contracts import (
    PromotionDecision,
    ShadowTrialOutcome,
    TrialStatus,
)
from aramid_bath_align.aramid_shadow_trial.service import ShadowTrialEvaluator
from aramid_bath_align.bath_decimal_red.service import BathDecimalReducer
from aramid_bath_align.coag_batch_ingest.contracts import WindowPolicy
from aramid_bath_align.coag_batch_ingest.service import CoagBatchIngestor
from aramid_bath_align.draft_grad_accum.service import DraftGradAccumulator
from aramid_bath_align.filament_break_gate.contracts import GateDecision
from aramid_bath_align.filament_break_gate.service import FilamentBreakGate
from aramid_bath_align.tow_pad_masker.service import TowPadMasker
from aramid_bath_align.tow_reconcile_aud.contracts import (
    AuditSnapshotView,
    BatchProcessRequest,
    ReconcileReport,
)


def _weights_checksum(weights: tuple[float, ...], rule_version: str, revision: int) -> str:
    payload = json.dumps(
        {"weights": [round(w, 12) for w in weights], "rule_version": rule_version, "revision": revision},
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


class TowReconcileAuditor:
    """Coordinates ingestion, masking, Decimal reduction, accumulation, gate, and WAL audit."""

    def __init__(
        self,
        ledger: RuleWalLedger,
        ingestor: CoagBatchIngestor | None = None,
        masker: TowPadMasker | None = None,
        reducer: BathDecimalReducer | None = None,
        accumulator: DraftGradAccumulator | None = None,
        gate: FilamentBreakGate | None = None,
        trial_evaluator: ShadowTrialEvaluator | None = None,
        auto_takeover: bool = True,
    ) -> None:
        self._ledger = ledger
        self._ingestor = ingestor or CoagBatchIngestor()
        self._masker = masker or TowPadMasker()
        self._reducer = reducer or BathDecimalReducer()
        self._accumulator = accumulator or DraftGradAccumulator()
        self._gate = gate or FilamentBreakGate()
        self._trial = trial_evaluator or ShadowTrialEvaluator()
        self._auto_takeover = auto_takeover

    @property
    def ledger(self) -> RuleWalLedger:
        return self._ledger

    def install_trial_candidate(self, rule: BathRuleSpec, ts_ms: int = 0) -> BathRuleSpec:
        """Install a candidate rule for batch-entry shadow trials (non-activating)."""
        snap = self._ledger.get_snapshot()
        self._ledger.install_trial_candidate(rule, incumbent_version=snap.rule_version, ts_ms=ts_ms)
        return rule

    def trial_status(self) -> TrialStatus:
        """Return installed candidate, accumulated evidence, and last outcome."""
        candidate = self._ledger.active_trial_candidate()
        snap = self._ledger.get_snapshot()
        if candidate is None:
            return TrialStatus(candidate_installed=False, candidate_rule=None, evidence=None, last_outcome=None)
        evidence = self._ledger.get_trial_evidence(candidate.candidate_version, incumbent_revision=snap.revision)
        last = self._ledger.last_trial_outcome()
        outcome = None
        if last is not None:
            outcome = ShadowTrialOutcome(
                batch_id=str(last["batch_id"]),
                incumbent_rule_version=str(last["incumbent_version"]),
                candidate_rule_version=str(last["candidate_version"]),
                official_bath_action=str(last["official_action"]),
                shadow_bath_action=str(last["shadow_action"]),
                incumbent_risk_score=float(last["incumbent_risk"]),
                shadow_risk_score=float(last["shadow_risk"]),
                risk_delta=float(last["incumbent_risk"]) - float(last["shadow_risk"]),
                is_rare_condition=bool(last["is_rare"]),
                official_false_positive=bool(last["official_false_positive"]),
                shadow_false_positive=bool(last["shadow_false_positive"]),
                valid_count=int(last["valid_count"]),
                elapsed_ms=float(last["elapsed_ms"]),
                peak_memory_kib=float(last["peak_memory_kib"]),
                advisory_only=True,
            )
        return TrialStatus(
            candidate_installed=True,
            candidate_rule=candidate.rule,
            evidence=evidence,
            last_outcome=outcome,
        )

    def trial_decision(self, evidence, candidate_version: str):
        """Public wrapper to evaluate the promotion gate for a candidate."""
        return self._trial.decide_promotion(evidence, candidate_version)

    def _evaluate_shadow_trial(
        self,
        ingested,
        snapshot,
        official_decision: GateDecision,
    ) -> tuple[str, ShadowTrialOutcome] | None:
        """Pure trial computation at batch entry; no persistence, advisory only."""
        candidate = self._ledger.active_trial_candidate()
        if candidate is None or candidate.candidate_version == snapshot.rule_version:
            return None
        # A candidate is bound to the incumbent it was installed against. Once the
        # active rule changes (manual publish/rollback), it is no longer comparable.
        if candidate.incumbent_version != snapshot.rule_version:
            return None
        try:
            outcome, _ = self._trial.evaluate(
                ingested=ingested,
                incumbent_snapshot=snapshot,
                candidate_rule=candidate.rule,
                official_decision=official_decision,
            )
        except ValueError:
            return None
        return candidate.candidate_version, outcome

    def _record_trial(
        self,
        candidate_version: str,
        outcome: ShadowTrialOutcome,
        snapshot,
        ts_ms: int,
    ) -> PromotionDecision:
        """Persist evidence for a batch that officially committed (non-dedup)."""
        evidence = self._ledger.record_trial_evidence(
            candidate_version=candidate_version,
            incumbent_rule_version=snapshot.rule_version,
            incumbent_revision=snapshot.revision,
            incumbent_risk=outcome.incumbent_risk_score,
            shadow_risk=outcome.shadow_risk_score,
            is_rare=outcome.is_rare_condition,
            batch_id=outcome.batch_id,
            official_false_positive=outcome.official_false_positive,
            shadow_false_positive=outcome.shadow_false_positive,
            ts_ms=ts_ms,
        )
        self._ledger.record_trial_outcome(
            {
                "batch_id": outcome.batch_id,
                "candidate_rule_version": outcome.candidate_rule_version,
                "incumbent_rule_version": outcome.incumbent_rule_version,
                "official_bath_action": outcome.official_bath_action,
                "shadow_bath_action": outcome.shadow_bath_action,
                "incumbent_risk_score": outcome.incumbent_risk_score,
                "shadow_risk_score": outcome.shadow_risk_score,
                "is_rare_condition": outcome.is_rare_condition,
                "official_false_positive": outcome.official_false_positive,
                "shadow_false_positive": outcome.shadow_false_positive,
                "valid_count": outcome.valid_count,
                "elapsed_ms": outcome.elapsed_ms,
                "peak_memory_kib": outcome.peak_memory_kib,
            },
            ts_ms=ts_ms,
        )
        return self._trial.decide_promotion(evidence, candidate_version)

    def _attempt_takeover(
        self,
        decision: PromotionDecision,
        expected_revision: int,
        ts_ms: int,
    ) -> tuple[bool, str]:
        """Promote candidate atomically; on any failure the incumbent stays active."""
        if not decision.ready:
            return False, decision.reason
        try:
            self._ledger.promote_trial_candidate(
                candidate_version=decision.candidate_rule_version,
                expected_revision=expected_revision,
                ts_ms=ts_ms,
            )
            return True, "takeover_committed"
        except Exception as exc:
            # Promote is transactional: any failure leaves the incumbent pointer
            # untouched, so the old rule keeps serving traffic.
            try:
                self._ledger.record_audit_event(
                    event_type="TRIAL_TAKEOVER_ABORTED",
                    revision=expected_revision,
                    rule_version=decision.incumbent_rule_version,
                    batch_id="",
                    summary={"candidate": decision.candidate_rule_version, "error": str(exc)},
                    ts_ms=ts_ms,
                )
            except Exception:
                pass
            return False, f"takeover_aborted: {exc}"

    def process_batch(self, request: BatchProcessRequest) -> ReconcileReport:
        """Execute full aramid bath pipeline and persist reconciliation audit."""
        snapshot = self._ledger.get_snapshot()
        expected_rev = snapshot.revision if request.expected_revision is None else request.expected_revision
        if expected_rev != snapshot.revision:
            raise LedgerConflictError(
                f"optimistic lock conflict: expected_revision={expected_rev}, active={snapshot.revision}"
            )

        requested_rule = request.rule_version or snapshot.rule_version
        if requested_rule != snapshot.rule_version:
            self._ledger.record_audit_event(
                event_type="STALE_RULE_BLOCKED",
                revision=snapshot.revision,
                rule_version=snapshot.rule_version,
                batch_id=request.batch_id,
                summary={"requested_rule_version": requested_rule, "active_rule_version": snapshot.rule_version},
                ts_ms=request.created_at_ms,
            )
            return ReconcileReport(
                batch_id=request.batch_id,
                committed=False,
                deduplicated=False,
                stale_blocked=True,
                status="FROZEN_STALE",
                rule_version=requested_rule,
                base_revision=snapshot.revision,
                committed_revision=snapshot.revision,
                step_index=snapshot.step_index,
                bath_action="FREEZE_STALE",
                valid_count=0,
                padded_count=0,
                sentinel_count=0,
                expired_count=0,
                quarantined_lanes=snapshot.quarantined_lanes,
                downweighted_lanes=(),
                mean_loss=0.0,
                mean_risk_score=0.0,
                l2_param_delta=0.0,
                canonical_checksum=_weights_checksum(snapshot.weights, snapshot.rule_version, snapshot.revision),
                weights=snapshot.weights,
                detail=f"stale rule_version {requested_rule!r} vs active {snapshot.rule_version!r}",
            )

        policy = WindowPolicy(
            window_start_ms=request.window_start_ms,
            window_end_ms=request.window_end_ms,
            late_grace_ms=request.late_grace_ms,
            batch_size=request.batch_size,
            pad_tail=request.pad_tail,
            reject_future_strict=request.reject_future_strict,
        )
        ingested = self._ingestor.ingest(
            batch_id=request.batch_id,
            records=request.records,
            policy=policy,
            rule_version=snapshot.rule_version,
            base_revision=snapshot.revision,
        )
        masked = self._masker.mask_and_scale(
            ingested=ingested,
            rule=snapshot.rule,
            quarantined_lanes=snapshot.quarantined_lanes,
        )
        reduced = self._reducer.reduce_bundle(bundle=masked, snapshot=snapshot)
        step = self._accumulator.step_from_reduced(reduced=reduced, snapshot=snapshot)
        gate_decision = self._gate.arbitrate(reduced=reduced, step=step, active_snapshot=snapshot)

        merged_quarantine = tuple(sorted(set(snapshot.quarantined_lanes) | set(gate_decision.newly_quarantined_lanes)))
        pre_digest = _weights_checksum(snapshot.weights, snapshot.rule_version, snapshot.revision)

        if not gate_decision.commit_allowed:
            self._ledger.record_audit_event(
                event_type="BATCH_SKIPPED",
                revision=snapshot.revision,
                rule_version=snapshot.rule_version,
                batch_id=request.batch_id,
                summary={
                    "reason": gate_decision.reason,
                    "bath_action": gate_decision.bath_action,
                    "valid_count": masked.total_valid,
                    "padded_count": masked.total_padded,
                    "sentinel_count": masked.total_sentinels,
                },
                ts_ms=request.created_at_ms,
            )
            return ReconcileReport(
                batch_id=request.batch_id,
                committed=False,
                deduplicated=False,
                stale_blocked=gate_decision.stale_blocked,
                status="FROZEN_STALE" if gate_decision.stale_blocked else "SKIPPED",
                rule_version=snapshot.rule_version,
                base_revision=snapshot.revision,
                committed_revision=snapshot.revision,
                step_index=snapshot.step_index,
                bath_action=gate_decision.bath_action,
                valid_count=masked.total_valid,
                padded_count=masked.total_padded,
                sentinel_count=masked.total_sentinels,
                expired_count=len(ingested.expired_sample_ids),
                quarantined_lanes=merged_quarantine,
                downweighted_lanes=gate_decision.downweighted_lanes,
                mean_loss=reduced.mean_loss,
                mean_risk_score=reduced.mean_risk_score,
                l2_param_delta=0.0,
                canonical_checksum=reduced.canonical_checksum,
                weights=snapshot.weights,
                detail=gate_decision.reason,
            )

        # Shadow trial is computed at the batch entry after the official verdict
        # is known. Official verdict (bath_action) and weight update stay on the
        # incumbent rule; evidence is persisted only after the official commit
        # actually advances (not on idempotent replays).
        trial = self._evaluate_shadow_trial(
            ingested=ingested,
            snapshot=snapshot,
            official_decision=gate_decision,
        )
        trial_candidate_version = trial[0] if trial is not None else ""
        trial_outcome = trial[1] if trial is not None else None

        audit_summary = {
            "pre_checksum": pre_digest,
            "canonical_checksum": reduced.canonical_checksum,
            "bath_action": gate_decision.bath_action,
            "valid_count": masked.total_valid,
            "padded_count": masked.total_padded,
            "sentinel_count": masked.total_sentinels,
            "expired_count": len(ingested.expired_sample_ids),
            "newly_quarantined": list(gate_decision.newly_quarantined_lanes),
            "downweighted_lanes": list(gate_decision.downweighted_lanes),
            "mean_loss": round(reduced.mean_loss, 8),
            "mean_risk_score": round(reduced.mean_risk_score, 8),
            "l2_param_delta": round(step.l2_param_delta, 10),
        }
        if trial_outcome is not None:
            audit_summary["trial"] = {
                "candidate": trial_outcome.candidate_rule_version,
                "official_action": trial_outcome.official_bath_action,
                "shadow_action": trial_outcome.shadow_bath_action,
                "shadow_risk": round(trial_outcome.shadow_risk_score, 8),
                "risk_delta": round(trial_outcome.risk_delta, 8),
                "rare": trial_outcome.is_rare_condition,
                "official_false_positive": trial_outcome.official_false_positive,
                "shadow_false_positive": trial_outcome.shadow_false_positive,
            }

        commit_res = self._ledger.commit_checkpoint(
            CommitCheckpointRequest(
                batch_id=request.batch_id,
                idempotency_key=request.idempotency_key,
                payload_digest=ingested.payload_digest,
                expected_revision=snapshot.revision,
                rule_version=snapshot.rule_version,
                step_index=step.next_step_index,
                weights=gate_decision.effective_weights,
                quarantined_lanes=merged_quarantine,
                verdict=gate_decision.bath_action,
                audit_summary=audit_summary,
                created_at_ms=request.created_at_ms,
            )
        )

        takeover_promoted = False
        takeover_advisory = ""
        trial_decision = None
        if trial_outcome is not None and not commit_res.deduplicated:
            trial_decision = self._record_trial(
                candidate_version=trial_candidate_version,
                outcome=trial_outcome,
                snapshot=snapshot,
                ts_ms=request.created_at_ms,
            )
        if (
            trial_decision is not None
            and trial_decision.ready
            and not commit_res.deduplicated
            and self._auto_takeover
        ):
            takeover_promoted, takeover_advisory = self._attempt_takeover(
                decision=trial_decision,
                expected_revision=commit_res.revision,
                ts_ms=request.created_at_ms,
            )

        return ReconcileReport(
            batch_id=request.batch_id,
            committed=not commit_res.deduplicated,
            deduplicated=commit_res.deduplicated,
            stale_blocked=False,
            status=commit_res.status,
            rule_version=commit_res.rule_version,
            base_revision=snapshot.revision,
            committed_revision=commit_res.revision,
            step_index=commit_res.step_index,
            bath_action=gate_decision.bath_action,
            valid_count=masked.total_valid,
            padded_count=masked.total_padded,
            sentinel_count=masked.total_sentinels,
            expired_count=len(ingested.expired_sample_ids),
            quarantined_lanes=merged_quarantine,
            downweighted_lanes=gate_decision.downweighted_lanes,
            mean_loss=reduced.mean_loss,
            mean_risk_score=reduced.mean_risk_score,
            l2_param_delta=step.l2_param_delta,
            canonical_checksum=reduced.canonical_checksum,
            weights=commit_res.weights,
            detail=gate_decision.reason,
            trial_active=trial_outcome is not None,
            trial_candidate_rule_version=(
                trial_outcome.candidate_rule_version if trial_outcome is not None else ""
            ),
            shadow_bath_action=trial_outcome.shadow_bath_action if trial_outcome is not None else "",
            shadow_risk_score=trial_outcome.shadow_risk_score if trial_outcome is not None else 0.0,
            shadow_risk_delta=trial_outcome.risk_delta if trial_outcome is not None else 0.0,
            trial_advisory=takeover_advisory,
            takeover_ready=bool(trial_decision and trial_decision.ready),
            takeover_promoted=takeover_promoted,
        )

    def rollback_policy(
        self,
        target_revision: int,
        reason: str,
        retract_batch_ids: tuple[str, ...] = (),
        ts_ms: int = 0,
    ) -> RollbackResult:
        """Roll back ledger checkpoint and freeze stale downstream batches."""
        return self._ledger.rollback_to(
            target_revision=target_revision,
            reason=reason,
            retract_batch_ids=retract_batch_ids,
            ts_ms=ts_ms,
        )

    def get_audit_view(self, limit: int = 50) -> AuditSnapshotView:
        """Read consolidated state, batch statuses, and audit journal events."""
        snap = self._ledger.get_snapshot()
        batches = tuple(self._ledger.list_batches(limit=limit))
        events = tuple(
            {
                "seq": e.seq,
                "event_type": e.event_type,
                "revision": e.revision,
                "rule_version": e.rule_version,
                "batch_id": e.batch_id,
                "summary": e.summary,
                "created_at_ms": e.created_at_ms,
            }
            for e in self._ledger.list_audit_events(limit=limit)
        )
        return AuditSnapshotView(
            active_revision=snap.revision,
            active_rule_version=snap.rule_version,
            step_index=snap.step_index,
            weights=snap.weights,
            quarantined_lanes=snap.quarantined_lanes,
            batches=batches,
            audit_events=events,
        )
