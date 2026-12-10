"""Unit tests for coag_batch_ingest."""

import unittest

from aramid_bath_align.coag_batch_ingest import (
    CoagBatchIngestor,
    WindowBoundaryError,
    WindowPolicy,
    compute_payload_digest,
)


def _sample(sample_id: str, ts_ms: int, lane_id: str = "lane-A1") -> dict[str, object]:
    return {
        "sample_id": sample_id,
        "lane_id": lane_id,
        "assay_ts_ms": ts_ms,
        "dmso_pct": 66.5,
        "bath_temp_c": 64.0,
        "tow_tension_cn": 142.0,
        "draw_ratio": 2.3,
        "break_risk_label": 0.4,
    }


class TestCoagBatchIngest(unittest.TestCase):
    def setUp(self) -> None:
        self.ingestor = CoagBatchIngestor()

    def test_future_window_leakage_raises(self) -> None:
        policy = WindowPolicy(window_start_ms=1000, window_end_ms=2000, late_grace_ms=500, batch_size=2)
        rows = [_sample("s1", 1500), _sample("s2", 2001)]
        with self.assertRaises(WindowBoundaryError):
            self.ingestor.ingest("b-future", rows, policy, "bath-v1.0", 1)

    def test_future_window_soft_drop_records_blocked_ids(self) -> None:
        policy = WindowPolicy(
            window_start_ms=1000,
            window_end_ms=2000,
            late_grace_ms=500,
            batch_size=2,
            reject_future_strict=False,
        )
        rows = [_sample("s1", 1500), _sample("s2", 2400)]
        ingested = self.ingestor.ingest("b-soft", rows, policy, "bath-v1.0", 1)
        self.assertEqual(ingested.accepted_count, 1)
        self.assertEqual(ingested.blocked_future_ids, ("s2",))

    def test_expired_late_sample_rejected_outside_grace(self) -> None:
        policy = WindowPolicy(window_start_ms=5000, window_end_ms=8000, late_grace_ms=1000, batch_size=2)
        rows = [_sample("s-old", 3999), _sample("s-grace", 4200), _sample("s-ok", 6000)]
        ingested = self.ingestor.ingest("b-late", rows, policy, "bath-v1.0", 1)
        self.assertEqual(ingested.accepted_count, 2)
        self.assertEqual(ingested.expired_sample_ids, ("s-old",))

    def test_micro_batch_slicing_and_tail_padding(self) -> None:
        policy = WindowPolicy(window_start_ms=1000, window_end_ms=5000, batch_size=3, pad_tail=True)
        rows = [_sample(f"s{i}", 1100 + i * 100) for i in range(5)]
        ingested = self.ingestor.ingest("b-pad", rows, policy, "bath-v1.0", 1)
        self.assertEqual(len(ingested.micro_batches), 2)
        self.assertEqual(ingested.micro_batches[0].real_count, 3)
        self.assertEqual(ingested.micro_batches[0].pad_count, 0)
        self.assertEqual(ingested.micro_batches[1].real_count, 2)
        self.assertEqual(ingested.micro_batches[1].pad_count, 1)
        self.assertTrue(ingested.micro_batches[1].slots[-1].is_pad)

    def test_duplicate_sample_id_rejected(self) -> None:
        policy = WindowPolicy(window_start_ms=1000, window_end_ms=5000, batch_size=2)
        rows = [_sample("dup-1", 1200), _sample("dup-1", 1300)]
        with self.assertRaises(WindowBoundaryError):
            self.ingestor.ingest("b-dup", rows, policy, "bath-v1.0", 1)

    def test_payload_digest_invariant_to_input_order(self) -> None:
        s1 = self.ingestor.coerce_samples([_sample("s1", 1200, "lane-A"), _sample("s2", 1400, "lane-B")])
        s2 = list(reversed(s1))
        d1 = compute_payload_digest(s1, "bath-v1.0", 1000, 2000)
        d2 = compute_payload_digest(s2, "bath-v1.0", 1000, 2000)
        self.assertEqual(d1, d2)


if __name__ == "__main__":
    unittest.main()
