"""Unit tests for filament_break_gate."""

from decimal import Decimal
import unittest

from aramid_bath_align.aramid_rule_wal import BathRuleSpec, LedgerSnapshot
from aramid_bath_align.bath_decimal_red.contracts import (
    DecimalGradPartial,
    LaneResidualSummary,
    ReducedBatchSummary,
)
from aramid_bath_align.draft_grad_accum.contracts import GradStepOutcome
from aramid_bath_align.filament_break_gate import FilamentBreakGate


class TestFilamentBreakGate(unittest.TestCase):
    def setUp(self) -> None:
        self.gate = FilamentBreakGate(outlier_residual_limit=0.65)
        self.rule = BathRuleSpec(
            version_id="bath-v1.0",
            replenish_threshold=0.62,
            dilute_threshold=0.32,
            quarantine_z=4.2,
            long_tail_z=2.4,
        )
        self.snap = LedgerSnapshot(
            revision=3,
            rule_version="bath-v1.0",
            rule=self.rule,
            step_index=2,
            weights=(0.12, -0.08, 0.15, 0.05),
            quarantined_lanes=(),
        )

    def _reduced(self, risk: float, lanes: tuple[LaneResidualSummary, ...], rev: int = 3, valid: int = 4) -> ReducedBatchSummary:
        return ReducedBatchSummary(
            batch_id="b-gate",
            rule_version="bath-v1.0",
            base_revision=rev,
            payload_digest="dig",
            merged_partial=DecimalGradPartial(
                rule_version="bath-v1.0",
                base_revision=rev,
                valid_count=valid,
                weight_sum=Decimal(valid),
                grad_sums=(Decimal(0), Decimal(0), Decimal(0), Decimal(0)),
                loss_sum=Decimal(0),
                pred_sum=Decimal(str(risk * valid)),
                lane_keys=tuple(l.lane_id for l in lanes),
            ),
            lane_summaries=lanes,
            mean_loss=0.25,
            mean_risk_score=risk,
            canonical_checksum="chk",
        )

    def _step(self, rev: int = 3, applied: bool = True) -> GradStepOutcome:
        return GradStepOutcome(
            rule_version="bath-v1.0",
            base_revision=rev,
            applied=applied,
            next_step_index=3 if applied else 2,
            effective_lr=0.07,
            raw_grad_norm=0.2,
            clipped_grad_norm=0.2,
            was_clipped=False,
            l2_param_delta=0.01,
            mean_gradient=(0.01, 0.01, 0.01, 0.01),
            updated_weights=(0.11, -0.09, 0.14, 0.04),
        )

    def test_stale_revision_blocks_commit_and_preserves_weights(self) -> None:
        reduced = self._reduced(0.5, (), rev=2)
        decision = self.gate.arbitrate(reduced, self._step(rev=2), self.snap)
        self.assertFalse(decision.commit_allowed)
        self.assertTrue(decision.stale_blocked)
        self.assertEqual(decision.bath_action, "FREEZE_STALE")
        self.assertEqual(decision.effective_weights, self.snap.weights)

    def test_outlier_lane_quarantined_while_long_tail_downweighted(self) -> None:
        lanes = (
            LaneResidualSummary("lane-BAD", 2, 0.72, 0.88, 0.5, 5.1),
            LaneResidualSummary("lane-TAIL", 2, 0.25, 0.35, 0.5, 3.1),
            LaneResidualSummary("lane-OK", 4, 0.10, 0.15, 0.5, 0.9),
        )
        decision = self.gate.arbitrate(self._reduced(0.5, lanes), self._step(), self.snap)
        self.assertTrue(decision.commit_allowed)
        self.assertEqual(decision.newly_quarantined_lanes, ("lane-BAD",))
        self.assertEqual(decision.downweighted_lanes, ("lane-TAIL",))

    def test_replenish_and_dilute_thresholds(self) -> None:
        high = self.gate.arbitrate(self._reduced(0.75, ()), self._step(), self.snap)
        low = self.gate.arbitrate(self._reduced(0.20, ()), self._step(), self.snap)
        mid = self.gate.arbitrate(self._reduced(0.45, ()), self._step(), self.snap)
        self.assertEqual(high.bath_action, "REPLENISH_DMSO")
        self.assertEqual(low.bath_action, "DILUTE_H2O")
        self.assertEqual(mid.bath_action, "HOLD_STEADY")

    def test_zero_valid_samples_disallows_commit(self) -> None:
        decision = self.gate.arbitrate(self._reduced(0.0, (), valid=0), self._step(applied=False), self.snap)
        self.assertFalse(decision.commit_allowed)
        self.assertEqual(decision.bath_action, "NO_VALID_SAMPLES")

    def test_verify_parity_detects_match_and_drift(self) -> None:
        s1 = self._step()
        s2 = self._step()
        s3 = GradStepOutcome(
            rule_version="bath-v1.0",
            base_revision=3,
            applied=True,
            next_step_index=3,
            effective_lr=0.07,
            raw_grad_norm=0.2,
            clipped_grad_norm=0.2,
            was_clipped=False,
            l2_param_delta=0.01,
            mean_gradient=(0.01, 0.01, 0.01, 0.01),
            updated_weights=(0.99, -0.09, 0.14, 0.04),
        )
        self.assertTrue(self.gate.verify_parity(s1, s2).matched)
        self.assertFalse(self.gate.verify_parity(s1, s3).matched)


if __name__ == "__main__":
    unittest.main()
