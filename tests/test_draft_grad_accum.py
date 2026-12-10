"""Unit tests for draft_grad_accum."""

from decimal import Decimal
import unittest

from aramid_bath_align.aramid_rule_wal import BathRuleSpec, LedgerSnapshot
from aramid_bath_align.bath_decimal_red import BathDecimalReducer, DecimalGradPartial
from aramid_bath_align.coag_batch_ingest import CoagBatchIngestor, WindowPolicy
from aramid_bath_align.draft_grad_accum import AccumulationVersionError, DraftGradAccumulator
from aramid_bath_align.tow_pad_masker import TowPadMasker


def _rows(n: int = 8) -> list[dict[str, object]]:
    return [
        {
            "sample_id": f"g-{i}",
            "lane_id": "lane-A1" if i % 2 == 0 else "lane-B1",
            "assay_ts_ms": 1000 + i * 100,
            "dmso_pct": 66.0 + i * 0.4,
            "bath_temp_c": 65.0 + (i % 2),
            "tow_tension_cn": 135.0 + i * 4.0,
            "draw_ratio": 2.2,
            "break_risk_label": 0.3 + 0.05 * i,
        }
        for i in range(n)
    ]


class TestDraftGradAccum(unittest.TestCase):
    def setUp(self) -> None:
        self.ingestor = CoagBatchIngestor()
        self.masker = TowPadMasker()
        self.reducer = BathDecimalReducer()
        self.accum = DraftGradAccumulator()
        self.rule = BathRuleSpec(version_id="bath-v1.0", clip_norm=1.2, base_lr=0.1, lr_decay=0.05)
        self.snap = LedgerSnapshot(
            revision=1,
            rule_version=self.rule.version_id,
            rule=self.rule,
            step_index=0,
            weights=(0.12, -0.08, 0.15, 0.05),
            quarantined_lanes=(),
        )

    def test_micro_batch_accumulation_matches_full_batch_step(self) -> None:
        rows = _rows(7)
        ing_full = self.ingestor.ingest("full", rows, WindowPolicy(900, 3000, batch_size=7), "bath-v1.0", 1)
        red_full = self.reducer.reduce_bundle(self.masker.mask_and_scale(ing_full, self.rule), self.snap)
        step_full = self.accum.step_from_reduced(red_full, self.snap)

        buf = self.accum.empty_buffer(self.snap)
        for chunk in (rows[:2], rows[2:5], rows[5:]):
            ing_c = self.ingestor.ingest("micro", chunk, WindowPolicy(900, 3000, batch_size=3), "bath-v1.0", 1)
            red_c = self.reducer.reduce_bundle(self.masker.mask_and_scale(ing_c, self.rule), self.snap)
            buf = self.accum.add_partial(buf, red_c.merged_partial)
        step_micro = self.accum.finalize_step(buf, self.snap)
        self.assertEqual(step_full.updated_weights, step_micro.updated_weights)
        self.assertEqual(step_full.mean_gradient, step_micro.mean_gradient)

    def test_l2_norm_clipping_caps_large_gradients(self) -> None:
        buf = self.accum.empty_buffer(self.snap)
        huge = DecimalGradPartial(
            rule_version=self.rule.version_id,
            base_revision=1,
            valid_count=1,
            weight_sum=Decimal(1),
            grad_sums=(Decimal(10), Decimal(-10), Decimal(10), Decimal(10)),
            loss_sum=Decimal(1),
            pred_sum=Decimal("0.5"),
            lane_keys=("lane-A1",),
        )
        buf = self.accum.add_partial(buf, huge)
        step = self.accum.finalize_step(buf, self.snap)
        self.assertTrue(step.was_clipped)
        self.assertAlmostEqual(step.clipped_grad_norm, self.rule.clip_norm, places=9)

    def test_empty_or_all_padding_buffer_produces_noop_step(self) -> None:
        buf = self.accum.empty_buffer(self.snap)
        step = self.accum.finalize_step(buf, self.snap)
        self.assertFalse(step.applied)
        self.assertEqual(step.updated_weights, self.snap.weights)
        self.assertEqual(step.next_step_index, self.snap.step_index)

    def test_step_decay_schedule_reduces_effective_lr(self) -> None:
        lr0 = self.accum.scheduled_lr(self.rule, 0)
        lr4 = self.accum.scheduled_lr(self.rule, 4)
        self.assertGreater(lr0, lr4)
        self.assertAlmostEqual(lr4, 0.1 / 1.2, places=9)

    def test_mismatched_rule_version_partial_rejected(self) -> None:
        buf = self.accum.empty_buffer(self.snap)
        stale_partial = DecimalGradPartial(
            rule_version="bath-v0.9",
            base_revision=1,
            valid_count=1,
            weight_sum=Decimal(1),
            grad_sums=(Decimal(1), Decimal(0), Decimal(0), Decimal(0)),
            loss_sum=Decimal(0),
            pred_sum=Decimal(0),
            lane_keys=("lane-A1",),
        )
        with self.assertRaises(AccumulationVersionError):
            self.accum.add_partial(buf, stale_partial)

    def test_finalize_rejects_snapshot_revision_drift(self) -> None:
        buf = self.accum.empty_buffer(self.snap)
        drifted = LedgerSnapshot(
            revision=self.snap.revision + 1,
            rule_version=self.snap.rule_version,
            rule=self.snap.rule,
            step_index=self.snap.step_index,
            weights=self.snap.weights,
            quarantined_lanes=(),
        )
        with self.assertRaises(AccumulationVersionError):
            self.accum.finalize_step(buf, drifted)


if __name__ == "__main__":
    unittest.main()
