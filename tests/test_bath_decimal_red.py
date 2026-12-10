"""Unit tests for bath_decimal_red."""

from decimal import Decimal
import random
import unittest

from aramid_bath_align.aramid_rule_wal import BathRuleSpec, LedgerSnapshot
from aramid_bath_align.bath_decimal_red import (
    BathDecimalReducer,
    ReductionVersionError,
    exact_decimal_sum,
)
from aramid_bath_align.coag_batch_ingest import CoagBatchIngestor, WindowPolicy
from aramid_bath_align.tow_pad_masker import TowPadMasker


def _make_rows(n: int = 10) -> list[dict[str, object]]:
    lanes = ("lane-A1", "lane-B1", "lane-C1")
    return [
        {
            "sample_id": f"r-{i:03d}",
            "lane_id": lanes[i % len(lanes)],
            "assay_ts_ms": 1000 + i * 50,
            "dmso_pct": 64.0 + (i % 4) * 1.5,
            "bath_temp_c": 63.0 + (i % 3) * 1.2,
            "tow_tension_cn": 130.0 + i * 3.5,
            "draw_ratio": 2.1 + (i % 3) * 0.2,
            "break_risk_label": 0.2 + 0.05 * (i % 5),
        }
        for i in range(n)
    ]


class TestBathDecimalRed(unittest.TestCase):
    def setUp(self) -> None:
        self.ingestor = CoagBatchIngestor()
        self.masker = TowPadMasker()
        self.reducer = BathDecimalReducer()
        self.rule = BathRuleSpec(version_id="bath-v1.0")
        self.snap = LedgerSnapshot(
            revision=1,
            rule_version=self.rule.version_id,
            rule=self.rule,
            step_index=0,
            weights=(0.12, -0.08, 0.15, 0.05),
            quarantined_lanes=(),
        )

    def test_exact_decimal_sum_avoids_large_offset_cancellation(self) -> None:
        total = exact_decimal_sum([1e18, 0.5, -1e18, 0.25, 0.25])
        self.assertEqual(total, Decimal("1.00"))

    def test_permutation_and_micro_batch_size_invariance(self) -> None:
        rows = _make_rows(11)
        shuffled = list(rows)
        random.Random(42).shuffle(shuffled)

        ing_a = self.ingestor.ingest("ba", rows, WindowPolicy(900, 3000, batch_size=3, pad_tail=True), "bath-v1.0", 1)
        ing_b = self.ingestor.ingest("bb", shuffled, WindowPolicy(900, 3000, batch_size=7, pad_tail=True), "bath-v1.0", 1)

        red_a = self.reducer.reduce_bundle(self.masker.mask_and_scale(ing_a, self.rule), self.snap)
        red_b = self.reducer.reduce_bundle(self.masker.mask_and_scale(ing_b, self.rule), self.snap)
        self.assertEqual(red_a.canonical_checksum, red_b.canonical_checksum)
        self.assertEqual(red_a.merged_partial.grad_sums, red_b.merged_partial.grad_sums)

    def test_sharded_lane_merge_matches_unified_reduction(self) -> None:
        rows = _make_rows(9)
        ing_full = self.ingestor.ingest("bf", rows, WindowPolicy(900, 3000, batch_size=9), "bath-v1.0", 1)
        red_full = self.reducer.reduce_bundle(self.masker.mask_and_scale(ing_full, self.rule), self.snap)

        partials = []
        for lane in ("lane-C1", "lane-A1", "lane-B1"):
            lane_rows = [r for r in rows if r["lane_id"] == lane]
            ing_l = self.ingestor.ingest(f"b-{lane}", lane_rows, WindowPolicy(900, 3000, batch_size=2), "bath-v1.0", 1)
            red_l = self.reducer.reduce_bundle(self.masker.mask_and_scale(ing_l, self.rule), self.snap)
            partials.append(red_l.merged_partial)
        merged = self.reducer.merge_partials(partials)
        self.assertEqual(merged.grad_sums, red_full.merged_partial.grad_sums)
        self.assertEqual(merged.weight_sum, red_full.merged_partial.weight_sum)

    def test_all_padding_bundle_produces_zero_partial(self) -> None:
        rows = [
            {
                "sample_id": "bad-only",
                "lane_id": "lane-A1",
                "assay_ts_ms": 1200,
                "dmso_pct": 66.0,
                "bath_temp_c": 65.0,
                "tow_tension_cn": -9999.0,
                "draw_ratio": 2.0,
                "break_risk_label": 0.4,
            }
        ]
        ing = self.ingestor.ingest("b-empty", rows, WindowPolicy(900, 3000, batch_size=4), "bath-v1.0", 1)
        red = self.reducer.reduce_bundle(self.masker.mask_and_scale(ing, self.rule), self.snap)
        self.assertEqual(red.merged_partial.valid_count, 0)
        self.assertEqual(red.merged_partial.weight_sum, Decimal(0))

    def test_snapshot_revision_mismatch_rejected(self) -> None:
        rows = _make_rows(3)
        ing = self.ingestor.ingest("b-rev", rows, WindowPolicy(900, 3000, batch_size=3), "bath-v1.0", 99)
        masked = self.masker.mask_and_scale(ing, self.rule)
        with self.assertRaises(ReductionVersionError):
            self.reducer.reduce_bundle(masked, self.snap)

    def test_merge_rejects_empty_or_mismatched_partials(self) -> None:
        with self.assertRaises(ReductionVersionError):
            self.reducer.merge_partials([])
        rows = _make_rows(2)
        ing = self.ingestor.ingest("b-1", rows, WindowPolicy(900, 3000, batch_size=2), "bath-v1.0", 1)
        red = self.reducer.reduce_bundle(self.masker.mask_and_scale(ing, self.rule), self.snap)
        p_other = type(red.merged_partial)(
            rule_version="bath-v2.0",
            base_revision=1,
            valid_count=1,
            weight_sum=Decimal(1),
            grad_sums=red.merged_partial.grad_sums,
            loss_sum=Decimal(0),
            pred_sum=Decimal(0),
            lane_keys=("lane-A1",),
        )
        with self.assertRaises(ReductionVersionError):
            self.reducer.merge_partials([red.merged_partial, p_other])


if __name__ == "__main__":
    unittest.main()
