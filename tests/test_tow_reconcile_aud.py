"""Unit tests for tow_reconcile_aud."""

import unittest

from aramid_bath_align.aramid_rule_wal import BathRuleSpec, LedgerConflictError, RuleWalLedger
from aramid_bath_align.tow_reconcile_aud import BatchProcessRequest, TowReconcileAuditor


def _records(count: int = 4, base_ts: int = 10_000, sentinel_last: bool = False) -> list[dict[str, object]]:
    rows = []
    for i in range(count):
        rows.append(
            {
                "sample_id": f"aud-{base_ts}-{i}",
                "lane_id": "lane-A1" if i % 2 == 0 else "lane-B1",
                "assay_ts_ms": base_ts + i * 100,
                "dmso_pct": 67.0 + i * 0.5,
                "bath_temp_c": 65.0,
                "tow_tension_cn": -9999.0 if (sentinel_last and i == count - 1) else 140.0 + i * 2.0,
                "draw_ratio": 2.2,
                "break_risk_label": 0.45,
            }
        )
    return rows


class TestTowReconcileAud(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = RuleWalLedger(":memory:")
        self.auditor = TowReconcileAuditor(self.ledger)

    def tearDown(self) -> None:
        self.ledger.close()

    def test_end_to_end_process_batch_updates_weights_and_audit(self) -> None:
        report = self.auditor.process_batch(
            BatchProcessRequest(
                batch_id="aud-b1",
                idempotency_key="aud-k1",
                records=_records(5, sentinel_last=True),
                window_start_ms=10_000,
                window_end_ms=15_000,
                batch_size=3,
            )
        )
        self.assertTrue(report.committed)
        self.assertEqual(report.valid_count, 4)
        self.assertEqual(report.sentinel_count, 1)
        self.assertEqual(report.padded_count, 1)
        self.assertGreater(report.l2_param_delta, 0.0)
        view = self.auditor.get_audit_view()
        self.assertEqual(view.active_revision, report.committed_revision)
        self.assertEqual(len(view.batches), 1)

    def test_idempotent_batch_resubmission_deduplicates(self) -> None:
        req = BatchProcessRequest(
            batch_id="aud-idem",
            idempotency_key="idem-same",
            records=_records(4),
            window_start_ms=10_000,
            window_end_ms=15_000,
            batch_size=4,
        )
        first = self.auditor.process_batch(req)
        second = self.auditor.process_batch(req)
        self.assertTrue(first.committed)
        self.assertFalse(second.committed)
        self.assertTrue(second.deduplicated)
        self.assertEqual(first.committed_revision, second.committed_revision)

    def test_stale_rule_version_blocks_commit_without_mutating_state(self) -> None:
        snap_before = self.ledger.get_snapshot()
        report = self.auditor.process_batch(
            BatchProcessRequest(
                batch_id="aud-stale-rule",
                idempotency_key="k-stale-rule",
                records=_records(4),
                window_start_ms=10_000,
                window_end_ms=15_000,
                rule_version="bath-v0.1",
            )
        )
        snap_after = self.ledger.get_snapshot()
        self.assertFalse(report.committed)
        self.assertTrue(report.stale_blocked)
        self.assertEqual(report.bath_action, "FREEZE_STALE")
        self.assertEqual(snap_before.weights, snap_after.weights)
        self.assertEqual(snap_before.revision, snap_after.revision)

    def test_expected_revision_conflict_raises(self) -> None:
        with self.assertRaises(LedgerConflictError):
            self.auditor.process_batch(
                BatchProcessRequest(
                    batch_id="aud-conflict",
                    idempotency_key="k-conflict",
                    records=_records(3),
                    window_start_ms=10_000,
                    window_end_ms=15_000,
                    expected_revision=77,
                )
            )

    def test_rule_upgrade_and_rollback_freezes_v2_batches(self) -> None:
        r1 = self.auditor.process_batch(
            BatchProcessRequest(
                batch_id="b-v1",
                idempotency_key="k-v1",
                records=_records(4, base_ts=10_000),
                window_start_ms=10_000,
                window_end_ms=15_000,
            )
        )
        self.ledger.publish_rule(
            BathRuleSpec(version_id="bath-v2.0", draw_scale=1.3),
            expected_revision=r1.committed_revision,
        )
        r2 = self.auditor.process_batch(
            BatchProcessRequest(
                batch_id="b-v2",
                idempotency_key="k-v2",
                records=_records(4, base_ts=20_000),
                window_start_ms=20_000,
                window_end_ms=25_000,
                rule_version="bath-v2.0",
            )
        )
        self.assertTrue(r2.committed)
        rb = self.auditor.rollback_policy(target_revision=r1.committed_revision, reason="revert_v2")
        self.assertEqual(rb.restored_rule_version, "bath-v1.0")
        self.assertTrue(self.ledger.is_batch_frozen("b-v2"))

    def test_all_sentinel_batch_is_skipped_and_audited(self) -> None:
        bad_rows = [
            {
                "sample_id": "only-bad",
                "lane_id": "lane-A1",
                "assay_ts_ms": 10_200,
                "dmso_pct": 66.0,
                "bath_temp_c": 65.0,
                "tow_tension_cn": -9999.0,
                "draw_ratio": 2.0,
                "break_risk_label": 0.5,
            }
        ]
        report = self.auditor.process_batch(
            BatchProcessRequest(
                batch_id="b-skip",
                idempotency_key="k-skip",
                records=bad_rows,
                window_start_ms=10_000,
                window_end_ms=15_000,
            )
        )
        self.assertFalse(report.committed)
        self.assertEqual(report.bath_action, "NO_VALID_SAMPLES")
        events = self.auditor.get_audit_view().audit_events
        self.assertEqual(events[0]["event_type"], "BATCH_SKIPPED")


if __name__ == "__main__":
    unittest.main()
