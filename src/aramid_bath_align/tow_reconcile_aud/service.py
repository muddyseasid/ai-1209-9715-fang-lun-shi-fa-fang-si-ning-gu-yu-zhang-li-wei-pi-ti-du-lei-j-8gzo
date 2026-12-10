"""End-to-end reconciliation and audit journal orchestrator."""

import hashlib
import json

from aramid_bath_align.aramid_rule_wal.contracts import (
    CommitCheckpointRequest,
    LedgerConflictError,
    RollbackResult,
)
from aramid_bath_align.aramid_rule_wal.service import RuleWalLedger
from aramid_bath_align.bath_decimal_red.service import BathDecimalReducer
from aramid_bath_align.coag_batch_ingest.contracts import WindowPolicy
from aramid_bath_align.coag_batch_ingest.service import CoagBatchIngestor
from aramid_bath_align.draft_grad_accum.service import DraftGradAccumulator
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
    ) -> None:
        self._ledger = ledger
        self._ingestor = ingestor or CoagBatchIngestor()
        self._masker = masker or TowPadMasker()
        self._reducer = reducer or BathDecimalReducer()
        self._accumulator = accumulator or DraftGradAccumulator()
        self._gate = gate or FilamentBreakGate()

    @property
    def ledger(self) -> RuleWalLedger:
        return self._ledger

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
