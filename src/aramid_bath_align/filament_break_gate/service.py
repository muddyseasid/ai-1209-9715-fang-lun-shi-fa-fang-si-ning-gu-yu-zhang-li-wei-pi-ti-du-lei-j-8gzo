"""Arbitration gate for coagulation bath replenishment and spinning lane quarantine."""

from aramid_bath_align.aramid_rule_wal.contracts import LedgerSnapshot
from aramid_bath_align.bath_decimal_red.contracts import LaneResidualSummary, ReducedBatchSummary
from aramid_bath_align.draft_grad_accum.contracts import GradStepOutcome
from aramid_bath_align.filament_break_gate.contracts import (
    GateDecision,
    LaneDisposition,
    ParityCheckOutcome,
)


class FilamentBreakGate:
    """Arbitrates bath replenishment, lane quarantine, and stale-version blocking."""

    def __init__(self, outlier_residual_limit: float = 0.65) -> None:
        self._outlier_residual_limit = outlier_residual_limit

    def classify_lane(
        self,
        lane: LaneResidualSummary,
        quarantine_z: float,
        long_tail_z: float,
    ) -> LaneDisposition:
        """Distinguish severe outlier spinning positions from legitimate long-tail runs."""
        if lane.max_tension_z >= quarantine_z and lane.max_abs_residual >= self._outlier_residual_limit:
            return LaneDisposition(
                lane_id=lane.lane_id,
                disposition="QUARANTINE",
                weight_factor=0.0,
                max_tension_z=lane.max_tension_z,
                max_abs_residual=lane.max_abs_residual,
                reason="severe_tension_and_residual_outlier",
            )
        if lane.max_tension_z >= long_tail_z:
            excess = max(0.0, lane.max_tension_z - long_tail_z)
            factor = round(max(0.25, 1.0 / (1.0 + excess)), 6)
            return LaneDisposition(
                lane_id=lane.lane_id,
                disposition="DOWNWEIGHT",
                weight_factor=factor,
                max_tension_z=lane.max_tension_z,
                max_abs_residual=lane.max_abs_residual,
                reason="long_tail_high_tension_preserved",
            )
        return LaneDisposition(
            lane_id=lane.lane_id,
            disposition="KEEP",
            weight_factor=1.0,
            max_tension_z=lane.max_tension_z,
            max_abs_residual=lane.max_abs_residual,
            reason="nominal_operating_band",
        )

    def arbitrate(
        self,
        reduced: ReducedBatchSummary,
        step: GradStepOutcome,
        active_snapshot: LedgerSnapshot,
    ) -> GateDecision:
        """Evaluate version parity, lane anomalies, and bath replenishment action."""
        if (
            reduced.rule_version != active_snapshot.rule_version
            or reduced.base_revision != active_snapshot.revision
            or step.rule_version != active_snapshot.rule_version
            or step.base_revision != active_snapshot.revision
        ):
            return GateDecision(
                batch_id=reduced.batch_id,
                rule_version=reduced.rule_version,
                base_revision=reduced.base_revision,
                commit_allowed=False,
                stale_blocked=True,
                bath_action="FREEZE_STALE",
                mean_risk_score=reduced.mean_risk_score,
                newly_quarantined_lanes=(),
                downweighted_lanes=(),
                lane_dispositions=(),
                effective_weights=active_snapshot.weights,
                reason=(
                    f"stale snapshot ({reduced.rule_version}, rev={reduced.base_revision}) "
                    f"against active ({active_snapshot.rule_version}, rev={active_snapshot.revision})"
                ),
            )

        rule = active_snapshot.rule
        dispositions: list[LaneDisposition] = []
        quarantined: list[str] = []
        downweighted: list[str] = []
        for lane in reduced.lane_summaries:
            disp = self.classify_lane(lane, rule.quarantine_z, rule.long_tail_z)
            dispositions.append(disp)
            if disp.disposition == "QUARANTINE":
                quarantined.append(lane.lane_id)
            elif disp.disposition == "DOWNWEIGHT":
                downweighted.append(lane.lane_id)

        if reduced.merged_partial.valid_count == 0 or not step.applied:
            return GateDecision(
                batch_id=reduced.batch_id,
                rule_version=active_snapshot.rule_version,
                base_revision=active_snapshot.revision,
                commit_allowed=False,
                stale_blocked=False,
                bath_action="NO_VALID_SAMPLES",
                mean_risk_score=0.0,
                newly_quarantined_lanes=tuple(quarantined),
                downweighted_lanes=tuple(downweighted),
                lane_dispositions=tuple(dispositions),
                effective_weights=active_snapshot.weights,
                reason="batch contained zero active non-padded samples",
            )

        if reduced.mean_risk_score >= rule.replenish_threshold:
            bath_action = "REPLENISH_DMSO"
        elif reduced.mean_risk_score <= rule.dilute_threshold:
            bath_action = "DILUTE_H2O"
        else:
            bath_action = "HOLD_STEADY"

        return GateDecision(
            batch_id=reduced.batch_id,
            rule_version=active_snapshot.rule_version,
            base_revision=active_snapshot.revision,
            commit_allowed=True,
            stale_blocked=False,
            bath_action=bath_action,
            mean_risk_score=reduced.mean_risk_score,
            newly_quarantined_lanes=tuple(quarantined),
            downweighted_lanes=tuple(downweighted),
            lane_dispositions=tuple(dispositions),
            effective_weights=step.updated_weights,
            reason=f"verdict={bath_action} risk={reduced.mean_risk_score:.4f}",
        )

    @staticmethod
    def verify_parity(
        baseline: GradStepOutcome,
        candidate: GradStepOutcome,
        tolerance: float = 1e-9,
    ) -> ParityCheckOutcome:
        """Compare updated weights and gradients between two gradient step outcomes."""
        if len(baseline.updated_weights) != len(candidate.updated_weights):
            return ParityCheckOutcome(
                matched=False,
                max_weight_diff=float("inf"),
                max_grad_diff=float("inf"),
                step_index_matched=False,
                detail="weight vector dimension mismatch",
            )
        w_diff = max(
            (abs(a - b) for a, b in zip(baseline.updated_weights, candidate.updated_weights)),
            default=0.0,
        )
        g_diff = max(
            (abs(a - b) for a, b in zip(baseline.mean_gradient, candidate.mean_gradient)),
            default=0.0,
        )
        step_match = baseline.next_step_index == candidate.next_step_index
        matched = w_diff <= tolerance and g_diff <= tolerance and step_match
        return ParityCheckOutcome(
            matched=matched,
            max_weight_diff=w_diff,
            max_grad_diff=g_diff,
            step_index_matched=step_match,
            detail="parity_ok" if matched else f"w_diff={w_diff:.3e} g_diff={g_diff:.3e}",
        )
