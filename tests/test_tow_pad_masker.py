"""Unit tests for tow_pad_masker."""

import math
import unittest

from aramid_bath_align.aramid_rule_wal import BathRuleSpec
from aramid_bath_align.coag_batch_ingest import CoagBatchIngestor, WindowPolicy
from aramid_bath_align.tow_pad_masker import (
    MaskingVersionError,
    TowPadMasker,
    compute_shifted_moments,
)


def _row(sid: str, ts: int, tension: float = 140.0, dmso: float = 68.0, lane: str = "lane-A1") -> dict[str, object]:
    return {
        "sample_id": sid,
        "lane_id": lane,
        "assay_ts_ms": ts,
        "dmso_pct": dmso,
        "bath_temp_c": 65.0,
        "tow_tension_cn": tension,
        "draw_ratio": 2.0,
        "break_risk_label": 0.5,
    }


class TestTowPadMasker(unittest.TestCase):
    def setUp(self) -> None:
        self.ingestor = CoagBatchIngestor()
        self.masker = TowPadMasker(min_scale_floor=1e-6)
        self.rule = BathRuleSpec(version_id="bath-v1.0")

    def test_padding_slots_have_zero_contribution_to_moments(self) -> None:
        rows = [_row("s1", 1000, tension=120.0), _row("s2", 1100, tension=160.0)]
        ing_unpadded = self.ingestor.ingest(
            "b1", rows, WindowPolicy(900, 2000, batch_size=2, pad_tail=False), "bath-v1.0", 1
        )
        ing_padded = self.ingestor.ingest(
            "b1", rows, WindowPolicy(900, 2000, batch_size=5, pad_tail=True), "bath-v1.0", 1
        )
        m1 = self.masker.mask_and_scale(ing_unpadded, self.rule)
        m2 = self.masker.mask_and_scale(ing_padded, self.rule)
        self.assertEqual(m1.total_valid, m2.total_valid)
        self.assertEqual(m2.total_padded, 3)
        self.assertEqual(m1.moment_stats.means, m2.moment_stats.means)
        self.assertEqual(m1.moment_stats.variances, m2.moment_stats.variances)
        for rec in m2.micro_batches[0].records:
            if rec.is_pad:
                self.assertFalse(rec.active)
                self.assertEqual(rec.weight, 0.0)
                self.assertEqual(rec.features, (0.0, 0.0, 0.0, 0.0))

    def test_broken_tensometer_and_non_finite_sentinels_isolated(self) -> None:
        rows = [
            _row("ok-1", 1000, tension=130.0),
            _row("ok-2", 1100, tension=150.0),
            _row("bad-neg", 1200, tension=-9999.0),
            _row("bad-hi", 1300, tension=99999.0),
            _row("bad-nan", 1400, tension=math.nan),
            _row("bad-dmso", 1500, dmso=105.0),
        ]
        ing = self.ingestor.ingest("b-sent", rows, WindowPolicy(900, 2000, batch_size=6), "bath-v1.0", 1)
        masked = self.masker.mask_and_scale(ing, self.rule)
        self.assertEqual(masked.total_valid, 2)
        self.assertEqual(masked.total_sentinels, 4)

    def test_shifted_moments_resist_large_offset_cancellation(self) -> None:
        stats = compute_shifted_moments(
            [[1e10 + 1.0, 42.0], [1e10 + 3.0, 42.0], [1e10 + 5.0, 42.0]],
            min_scale_floor=1e-6,
        )
        self.assertAlmostEqual(stats.means[0], 1e10 + 3.0, places=6)
        self.assertAlmostEqual(stats.variances[0], 8.0 / 3.0, places=10)

    def test_zero_variance_uses_min_scale_floor(self) -> None:
        stats = compute_shifted_moments([[50.0, 12.0], [50.0, 12.0], [50.0, 12.0]], min_scale_floor=1e-5)
        self.assertEqual(stats.variances[0], 0.0)
        self.assertGreaterEqual(stats.stds[0], 1e-5)

    def test_quarantined_lane_samples_masked_out(self) -> None:
        rows = [_row("s1", 1000, lane="lane-A1"), _row("s2", 1100, lane="lane-BAD")]
        ing = self.ingestor.ingest("b-q", rows, WindowPolicy(900, 2000, batch_size=2), "bath-v1.0", 1)
        masked = self.masker.mask_and_scale(ing, self.rule, quarantined_lanes=("lane-BAD",))
        self.assertEqual(masked.total_valid, 1)
        self.assertEqual(masked.total_sentinels, 1)
        self.assertEqual(masked.quarantined_sample_ids, ("s2",))

    def test_rule_version_mismatch_rejected(self) -> None:
        rows = [_row("s1", 1000)]
        ing = self.ingestor.ingest("b-ver", rows, WindowPolicy(900, 2000, batch_size=2), "bath-v2.0", 1)
        with self.assertRaises(MaskingVersionError):
            self.masker.mask_and_scale(ing, self.rule)


if __name__ == "__main__":
    unittest.main()
