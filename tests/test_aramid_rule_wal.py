"""Unit tests for aramid_rule_wal."""

from pathlib import Path
import tempfile
import unittest

from aramid_bath_align.aramid_rule_wal import (
    BathRuleSpec,
    CommitCheckpointRequest,
    LedgerConflictError,
    LedgerValidationError,
    RuleWalLedger,
)


class TestAramidRuleWal(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = RuleWalLedger(":memory:")

    def tearDown(self) -> None:
        self.ledger.close()

    def test_bootstrap_initial_snapshot_and_rule_publish(self) -> None:
        snap0 = self.ledger.get_snapshot()
        self.assertEqual(snap0.revision, 1)
        self.assertEqual(snap0.rule_version, "bath-v1.0")
        snap1 = self.ledger.publish_rule(BathRuleSpec(version_id="bath-v2.0", draw_scale=1.25), expected_revision=1)
        self.assertEqual(snap1.revision, 2)
        self.assertEqual(snap1.rule_version, "bath-v2.0")
        self.assertEqual(snap1.rule.draw_scale, 1.25)

    def test_idempotent_replay_returns_deduplicated_without_advancing_revision(self) -> None:
        req = CommitCheckpointRequest(
            batch_id="b-1",
            idempotency_key="idem-1",
            payload_digest="sha-1",
            expected_revision=1,
            rule_version="bath-v1.0",
            step_index=1,
            weights=(0.1, -0.05, 0.14, 0.04),
            quarantined_lanes=(),
            verdict="HOLD_STEADY",
        )
        res1 = self.ledger.commit_checkpoint(req)
        res2 = self.ledger.commit_checkpoint(req)
        self.assertFalse(res1.deduplicated)
        self.assertTrue(res2.deduplicated)
        self.assertEqual(res1.revision, res2.revision)
        self.assertEqual(self.ledger.get_snapshot().revision, res1.revision)

    def test_idempotency_key_conflict_with_different_digest_raises(self) -> None:
        self.ledger.commit_checkpoint(
            CommitCheckpointRequest(
                batch_id="b-1",
                idempotency_key="idem-x",
                payload_digest="digest-A",
                expected_revision=1,
                rule_version="bath-v1.0",
                step_index=1,
                weights=(0.1, 0.0, 0.1, 0.0),
                quarantined_lanes=(),
                verdict="HOLD_STEADY",
            )
        )
        with self.assertRaises(LedgerConflictError):
            self.ledger.commit_checkpoint(
                CommitCheckpointRequest(
                    batch_id="b-2",
                    idempotency_key="idem-x",
                    payload_digest="digest-B",
                    expected_revision=2,
                    rule_version="bath-v1.0",
                    step_index=2,
                    weights=(0.2, 0.0, 0.2, 0.0),
                    quarantined_lanes=(),
                    verdict="HOLD_STEADY",
                )
            )

    def test_optimistic_lock_rejects_stale_revision(self) -> None:
        with self.assertRaises(LedgerConflictError):
            self.ledger.commit_checkpoint(
                CommitCheckpointRequest(
                    batch_id="b-stale",
                    idempotency_key="idem-stale",
                    payload_digest="dig",
                    expected_revision=99,
                    rule_version="bath-v1.0",
                    step_index=1,
                    weights=(0.1, 0.0, 0.1, 0.0),
                    quarantined_lanes=(),
                    verdict="HOLD_STEADY",
                )
            )

    def test_rollback_and_retraction_freeze_superseded_batches(self) -> None:
        r1 = self.ledger.commit_checkpoint(
            CommitCheckpointRequest(
                batch_id="b-1",
                idempotency_key="k-1",
                payload_digest="d-1",
                expected_revision=1,
                rule_version="bath-v1.0",
                step_index=1,
                weights=(0.11, -0.07, 0.14, 0.04),
                quarantined_lanes=(),
                verdict="HOLD_STEADY",
            )
        )
        r2 = self.ledger.commit_checkpoint(
            CommitCheckpointRequest(
                batch_id="b-2",
                idempotency_key="k-2",
                payload_digest="d-2",
                expected_revision=r1.revision,
                rule_version="bath-v1.0",
                step_index=2,
                weights=(0.22, -0.01, 0.19, 0.09),
                quarantined_lanes=("lane-D4",),
                verdict="REPLENISH_DMSO",
            )
        )
        rb = self.ledger.rollback_to(
            target_revision=r1.revision,
            reason="retract_corrupted_assay",
            retract_batch_ids=("b-2",),
        )
        self.assertEqual(rb.restored_revision, r1.revision)
        self.assertIn("b-2", rb.frozen_batch_ids)
        self.assertIn("b-2", rb.retracted_batch_ids)
        self.assertTrue(self.ledger.is_batch_frozen("b-2"))
        self.assertEqual(self.ledger.get_snapshot().weights, (0.11, -0.07, 0.14, 0.04))
        with self.assertRaises(LedgerValidationError):
            self.ledger.rollback_to(target_revision=999, reason="missing")

    def test_file_backed_wal_persists_across_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = Path(tmp) / "wal_test.sqlite3"
            led1 = RuleWalLedger(db_path=db_file)
            led1.commit_checkpoint(
                CommitCheckpointRequest(
                    batch_id="disk-b1",
                    idempotency_key="disk-k1",
                    payload_digest="disk-d1",
                    expected_revision=1,
                    rule_version="bath-v1.0",
                    step_index=1,
                    weights=(0.2, -0.1, 0.3, 0.1),
                    quarantined_lanes=(),
                    verdict="HOLD_STEADY",
                )
            )
            led1.close()

            led2 = RuleWalLedger(db_path=db_file)
            try:
                snap = led2.get_snapshot()
                self.assertEqual(snap.revision, 2)
                self.assertEqual(snap.weights, (0.2, -0.1, 0.3, 0.1))
            finally:
                led2.close()


if __name__ == "__main__":
    unittest.main()
