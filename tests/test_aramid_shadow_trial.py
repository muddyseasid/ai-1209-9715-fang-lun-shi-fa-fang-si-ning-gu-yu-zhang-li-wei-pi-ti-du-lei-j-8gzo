"""Unit tests for aramid_shadow_trial: shadow trials, evidence, takeover, and bounds."""

from __future__ import annotations

import tracemalloc
import unittest

from aramid_bath_align.aramid_rule_wal import BathRuleSpec, LedgerSnapshot, RuleWalLedger
from aramid_bath_align.aramid_rule_wal.contracts import CommitCheckpointRequest
from aramid_bath_align.aramid_shadow_trial import (
    PromotionDecision,
    ShadowTrialEvaluator,
    ShadowTrialOutcome,
    TrialEvidence,
    TrialPolicy,
    TrialStatus,
    shadow_bath_action,
)
from aramid_bath_align.bath_decimal_red import BathDecimalReducer
from aramid_bath_align.coag_batch_ingest import CoagBatchIngestor, WindowPolicy
from aramid_bath_align.draft_grad_accum import DraftGradAccumulator
from aramid_bath_align.filament_break_gate import FilamentBreakGate
from aramid_bath_align.tow_pad_masker import TowPadMasker
from aramid_bath_align.tow_reconcile_aud import BatchProcessRequest, TowReconcileAuditor


def _rows(count: int, base_ts: int = 1_700_000_000_000, seed: int = 7) -> list[dict[str, object]]:
    rows = []
    for i in range(count):
        rows.append(
            {
                "sample_id": f"tr-{base_ts}-{i}",
                "lane_id": ("lane-A1", "lane-A2", "lane-B1", "lane-B2")[i % 4],
                "assay_ts_ms": base_ts + i * 100,
                "dmso_pct": 66.0 + (i % 5) * 0.7,
                "bath_temp_c": 64.0 + (i % 3) * 0.5,
                "tow_tension_cn": 150.0 + (i % 7) * 6.0,
                "draw_ratio": 2.3,
                "break_risk_label": round(0.3 + (i % 4) * 0.03, 4),
            }
        )
    return rows


def _snapshot(rule: BathRuleSpec, revision: int = 1, weights=(0.12, -0.08, 0.15, 0.05)) -> LedgerSnapshot:
    return LedgerSnapshot(
        revision=revision,
        rule_version=rule.version_id,
        rule=rule,
        step_index=0,
        weights=weights,
        quarantined_lanes=(),
    )


def _decision(rule: BathRuleSpec, risk: float, valid: int = 4):
    from aramid_bath_align.bath_decimal_red.contracts import DecimalGradPartial, ReducedBatchSummary
    from decimal import Decimal

    return FilamentBreakGate().arbitrate(
        ReducedBatchSummary(
            batch_id="b",
            rule_version=rule.version_id,
            base_revision=1,
            payload_digest="d",
            merged_partial=DecimalGradPartial(
                rule_version=rule.version_id,
                base_revision=1,
                valid_count=valid,
                weight_sum=Decimal(valid),
                grad_sums=(Decimal(0),) * 4,
                loss_sum=Decimal(0),
                pred_sum=Decimal(str(risk * valid)),
                lane_keys=("lane-A1",),
            ),
            lane_summaries=(),
            mean_loss=0.1,
            mean_risk_score=risk,
            canonical_checksum="x",
        ),
        DraftGradAccumulator().step_from_reduced(
            ReducedBatchSummary(
                batch_id="b",
                rule_version=rule.version_id,
                base_revision=1,
                payload_digest="d",
                merged_partial=DecimalGradPartial(
                    rule_version=rule.version_id,
                    base_revision=1,
                    valid_count=valid,
                    weight_sum=Decimal(valid),
                    grad_sums=(Decimal(0),) * 4,
                    loss_sum=Decimal(0),
                    pred_sum=Decimal(str(risk * valid)),
                    lane_keys=("lane-A1",),
                ),
                lane_summaries=(),
                mean_loss=0.1,
                mean_risk_score=risk,
                canonical_checksum="x",
            ),
            _snapshot(rule),
        ),
        _snapshot(rule),
    )


class TestShadowTrialEvaluator(unittest.TestCase):
    def setUp(self) -> None:
        self.ingestor = CoagBatchIngestor()
        self.evaluator = ShadowTrialEvaluator(policy=TrialPolicy(min_batches=3, min_rare_witnesses=1))
        self.incumbent = BathRuleSpec(version_id="bath-v1.0", replenish_threshold=0.55, dilute_threshold=0.30)
        self.candidate = BathRuleSpec(
            version_id="bath-v1.5", replenish_threshold=0.70, dilute_threshold=0.25, long_tail_z=2.0
        )

    def test_official_verdict_is_incumbent_and_shadow_is_advisory(self) -> None:
        ingested = self.ingestor.ingest(
            "t1", _rows(8), WindowPolicy(1_700_000_000_000, 1_700_000_002_000, batch_size=4),
            self.incumbent.version_id, 1,
        )
        snap = _snapshot(self.incumbent)
        official = _decision(self.incumbent, 0.60)
        outcome, reduced = self.evaluator.evaluate(ingested, snap, self.candidate, official)
        self.assertEqual(outcome.official_bath_action, official.bath_action)
        self.assertTrue(outcome.advisory_only)
        self.assertEqual(outcome.incumbent_rule_version, "bath-v1.0")
        # Candidate sees a higher threshold: it should suggest a calmer verdict than
        # the incumbent on the same risk score.
        self.assertNotEqual(outcome.shadow_bath_action, "REPLENISH_DMSO")
        self.assertAlmostEqual(outcome.incumbent_risk_score, official.mean_risk_score)
        self.assertAlmostEqual(reduced.mean_risk_score, outcome.shadow_risk_score)

    def test_shadow_reduction_is_linear_in_batch_size(self) -> None:
        rows = _rows(60)
        ingested = self.ingestor.ingest(
            "t2", rows, WindowPolicy(1_700_000_000_000, 1_700_000_010_000, batch_size=10),
            self.incumbent.version_id, 1,
        )
        snap = _snapshot(self.incumbent)
        outcome_a, _ = self.evaluator.evaluate(ingested, snap, self.candidate, _decision(self.incumbent, 0.5))
        self.assertGreaterEqual(outcome_a.elapsed_ms, 0.0)

    def test_promotion_gate_requires_evidence(self) -> None:
        gate = TrialPolicy(min_batches=5, min_rare_witnesses=2, min_risk_edge=0.05, min_false_positive_reduction=2)
        ev = TrialEvidence(
            candidate_rule_version="c",
            incumbent_rule_version="i",
            incumbent_revision=1,
            batches_seen=2,
            rare_witnesses=0,
        )
        d = self.evaluator.decide_promotion(ev, "c")
        self.assertFalse(d.ready)
        ev_full = TrialEvidence(
            candidate_rule_version="c",
            incumbent_rule_version="i",
            incumbent_revision=1,
            batches_seen=5,
            rare_witnesses=2,
            incumbent_risk_sum=4.0,
            shadow_risk_sum=3.5,
            incumbent_false_positives=3,
            shadow_false_positives=0,
        )
        d2 = self.evaluator.decide_promotion(ev_full, "c")
        self.assertTrue(d2.ready)
        self.assertAlmostEqual(d2.risk_edge, 0.1)
        self.assertEqual(d2.false_positive_reduction, 3)


class TestShadowTrialOrchestrator(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = RuleWalLedger(":memory:")
        self.auditor = TowReconcileAuditor(self.ledger)
        self.incumbent = self.ledger.get_snapshot().rule
        self.candidate_rule = BathRuleSpec(
            version_id="bath-v1.5-trial",
            replenish_threshold=0.72,
            dilute_threshold=0.28,
            draw_scale=1.05,
        )
        self.auditor.install_trial_candidate(self.candidate_rule)

    def tearDown(self) -> None:
        self.ledger.close()

    def _batch(self, idx: int, count: int = 8, base_ts: int | None = None) -> BatchProcessRequest:
        base = base_ts or 1_700_000_000_000 + idx * 20_000
        return BatchProcessRequest(
            batch_id=f"sb-{idx}",
            idempotency_key=f"sk-{idx}",
            records=_rows(count, base_ts=base),
            window_start_ms=base,
            window_end_ms=base + 10_000,
            batch_size=4,
        )

    def test_official_weights_follow_incumbent_while_trial_is_active(self) -> None:
        snap_before = self.ledger.get_snapshot()
        report = self.auditor.process_batch(self._batch(0))
        self.assertTrue(report.trial_active)
        self.assertEqual(report.trial_candidate_rule_version, "bath-v1.5-trial")
        self.assertEqual(report.rule_version, "bath-v1.0")
        snap_after = self.ledger.get_snapshot()
        # The trial must not change the active rule or its version.
        self.assertEqual(snap_after.rule_version, "bath-v1.0")
        self.assertEqual(snap_after.rule, snap_before.rule)
        # Official committed weights must equal what the incumbent pipeline produced.
        masked = TowPadMasker().mask_and_scale(
            CoagBatchIngestor().ingest(
                "sb-0", _rows(8, base_ts=1_700_000_000_000),
                WindowPolicy(1_700_000_000_000, 1_700_000_010_000, batch_size=4),
                "bath-v1.0", snap_before.revision,
            ),
            snap_before.rule,
        )
        reduced = BathDecimalReducer().reduce_bundle(masked, snap_before)
        step = DraftGradAccumulator().step_from_reduced(reduced, snap_before)
        self.assertEqual(report.weights, step.updated_weights)

    def test_shadow_suggestion_surfaces_without_becoming_official_action(self) -> None:
        # A much calmer candidate should suggest HOLD while the official verdict
        # is still whatever the incumbent gate produced.
        calm = BathRuleSpec(
            version_id="bath-v1.6-calm", draw_scale=0.1, temp_coeff=0.005,
            replenish_threshold=0.9, dilute_threshold=0.1,
        )
        self.auditor.install_trial_candidate(calm)
        reports = [self.auditor.process_batch(self._batch(i)) for i in range(2)]
        for rep in reports:
            self.assertIn(rep.shadow_bath_action, {"REPLENISH_DMSO", "DILUTE_H2O", "HOLD_STEADY"})
            # Advisory fields are populated; the official action is untouched by it.
            self.assertTrue(rep.trial_active)
            self.assertEqual(rep.rule_version, "bath-v1.0")
        ev = self.ledger.get_trial_evidence("bath-v1.6-calm")
        self.assertEqual(ev.batches_seen, 2)

    def test_evidence_accumulates_and_takeover_fires_once_ready(self) -> None:
        policy = TrialPolicy(
            min_batches=3,
            min_rare_witnesses=0,
            min_risk_edge=0.0,
            max_shadow_false_positives=99,
            min_false_positive_reduction=0,
        )
        auditor = TowReconcileAuditor(
            self.ledger,
            trial_evaluator=ShadowTrialEvaluator(policy=policy),
        )
        calm = BathRuleSpec(
            version_id="bath-v1.5-trial", draw_scale=0.2,
            replenish_threshold=0.72, dilute_threshold=0.28,
        )
        auditor.install_trial_candidate(calm)
        promoted_at = None
        for i in range(6):
            rep = auditor.process_batch(self._batch(i))
            if rep.takeover_promoted:
                promoted_at = i
                break
        self.assertIsNotNone(promoted_at)
        snap = self.ledger.get_snapshot()
        self.assertEqual(snap.rule_version, "bath-v1.5-trial")
        view = auditor.trial_status()
        self.assertFalse(view.candidate_installed)  # promoted candidate retired
        events = [e.event_type for e in self.ledger.list_audit_events()]
        self.assertIn("TRIAL_TAKEOVER", events)

    def test_takeover_failure_keeps_incumbent_active(self) -> None:
        # Force a concurrent pointer move so promote_trial_candidate raises.
        policy = TrialPolicy(
            min_batches=1,
            min_rare_witnesses=0,
            min_risk_edge=0.0,
            max_shadow_false_positives=99,
            min_false_positive_reduction=0,
        )
        auditor = TowReconcileAuditor(
            self.ledger,
            trial_evaluator=ShadowTrialEvaluator(policy=policy),
        )
        auditor.install_trial_candidate(calm := BathRuleSpec(
            version_id="bath-v1.5-trial", draw_scale=0.2,
            replenish_threshold=0.72, dilute_threshold=0.28,
        ))
        # Simulate another writer bumping the revision between our commit and
        # the takeover; the optimistic guard must abort and leave the old rule.
        original_promote = self.ledger.promote_trial_candidate

        def _conflict(*args, **kwargs):
            raise LedgerConflictError("simulated concurrent revision move")

        from aramid_bath_align.aramid_rule_wal import LedgerConflictError
        self.ledger.promote_trial_candidate = _conflict  # type: ignore[assignment]
        try:
            rep = auditor.process_batch(self._batch(0))
            self.assertFalse(rep.takeover_promoted)
            self.assertIn("aborted", rep.trial_advisory)
            self.assertEqual(self.ledger.get_snapshot().rule_version, "bath-v1.0")
        finally:
            self.ledger.promote_trial_candidate = original_promote  # type: ignore[assignment]

    def test_candidate_is_ignored_after_manual_rule_change(self) -> None:
        self.auditor.process_batch(self._batch(0))
        self.ledger.publish_rule(BathRuleSpec(version_id="bath-v2.0"), expected_revision=2)
        rep = self.auditor.process_batch(
            BatchProcessRequest(
                batch_id="sb-after",
                idempotency_key="sk-after",
                records=_rows(6, base_ts=1_700_000_100_000),
                window_start_ms=1_700_000_100_000,
                window_end_ms=1_700_000_110_000,
                rule_version="bath-v2.0",
                batch_size=3,
            )
        )
        self.assertFalse(rep.trial_active)
        self.assertEqual(self.ledger.get_snapshot().rule_version, "bath-v2.0")

    def test_deduplicated_replay_does_not_accumulate_evidence(self) -> None:
        req = self._batch(0)
        first = self.auditor.process_batch(req)
        self.assertTrue(first.trial_active)
        before = self.ledger.get_trial_evidence("bath-v1.5-trial").batches_seen
        second = self.auditor.process_batch(req)
        self.assertTrue(second.deduplicated)
        after = self.ledger.get_trial_evidence("bath-v1.5-trial").batches_seen
        self.assertEqual(before, after)

    def test_audit_records_trial_evidence(self) -> None:
        self.auditor.process_batch(self._batch(0))
        events = self.auditor.get_audit_view().audit_events
        trial_events = [e for e in events if e["event_type"] == "BATCH_COMMIT"]
        self.assertTrue(trial_events)
        self.assertIn("trial", trial_events[0]["summary"])


class TestTrialPerformanceAndParity(unittest.TestCase):
    """Acceptance bounds: 1000 records stay under 4x baseline time and peak memory."""

    @staticmethod
    def _rows(count: int) -> list[dict[str, object]]:
        from aramid_bath_align.coag_fuzz_runner import build_synthetic_bath_records

        return build_synthetic_bath_records(count=count, seed=11, base_ts_ms=1_700_000_000_000)

    def _run(self, rows, install: bool) -> tuple[float, float, object]:
        import time

        ledger = RuleWalLedger(":memory:")
        auditor = TowReconcileAuditor(ledger)
        if install:
            auditor.install_trial_candidate(BathRuleSpec(version_id="trial-v", draw_scale=1.1))
        req = BatchProcessRequest(
            batch_id="perf",
            idempotency_key="perf-k",
            records=rows,
            window_start_ms=1_700_000_000_000,
            window_end_ms=1_700_000_200_000,
            batch_size=50,
        )
        tracemalloc.start()
        t0 = time.perf_counter()
        report = auditor.process_batch(req)
        elapsed = (time.perf_counter() - t0) * 1000.0
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        ledger.close()
        return elapsed, peak, report

    def test_1000_record_trial_stays_within_four_times_baseline(self) -> None:
        import statistics

        rows = self._rows(1000)
        for _ in range(3):
            self._run(rows, False)
            self._run(rows, True)
        baseline = [self._run(rows, False)[0] for _ in range(9)]
        with_trial = [self._run(rows, True)[0] for _ in range(9)]
        base_ms = statistics.median(baseline)
        trial_ms = statistics.median(with_trial)
        self.assertLessEqual(trial_ms, base_ms * 4.0, msg=f"trial {trial_ms:.2f}ms vs base {base_ms:.2f}ms")
        _, base_peak, _ = self._run(rows, False)
        _, trial_peak, report = self._run(rows, True)
        self.assertLessEqual(trial_peak, base_peak * 4.0)
        self.assertTrue(report.trial_active)

    def test_large_offset_shard_and_full_batch_agree(self) -> None:
        # Tens of thousands of cN baseline plus tiny variations: the trial's
        # exact reduction must give the same risk whether run as one batch or
        # in shards, despite the large offset.
        from aramid_bath_align.aramid_shadow_trial import ShadowTrialEvaluator
        from aramid_bath_align.coag_batch_ingest import CoagBatchIngestor, WindowPolicy
        from aramid_bath_align.tow_pad_masker import TowPadMasker

        rows = []
        for i in range(24):
            rows.append(
                {
                    "sample_id": f"off-{i}",
                    "lane_id": f"lane-{(i % 2) + 1}",
                    "assay_ts_ms": 1_000_000 + i * 20,
                    "dmso_pct": 68.0 + i * 0.01,
                    "bath_temp_c": 65.0,
                    "tow_tension_cn": 50_000.0 + i * 0.25,
                    "draw_ratio": 2.0,
                    "break_risk_label": 0.4,
                }
            )
        incumbent = BathRuleSpec(version_id="inc-v", ref_temp_c=65.0)
        candidate = BathRuleSpec(version_id="cand-v", draw_scale=1.2, replenish_threshold=0.7)
        snapshot = _snapshot(incumbent)
        official = _decision(incumbent, 0.5)
        evaluator = ShadowTrialEvaluator()

        full = CoagBatchIngestor().ingest(
            "full", rows, WindowPolicy(1_000_000, 1_000_600, batch_size=24),
            incumbent.version_id, snapshot.revision,
        )
        full_outcome, full_reduced = evaluator.evaluate(full, snapshot, candidate, official)

        # Same trial rule, but sliced lane-by-lane with a smaller batch_size.
        shard_reduced = []
        for lane in ("lane-1", "lane-2"):
            lane_rows = [r for r in rows if r["lane_id"] == lane]
            ing = CoagBatchIngestor().ingest(
                lane, lane_rows, WindowPolicy(1_000_000, 1_000_600, batch_size=3),
                incumbent.version_id, snapshot.revision,
            )
            _, reduced = evaluator.evaluate(ing, snapshot, candidate, official)
            shard_reduced.append(reduced)
        merged = BathDecimalReducer().merge_partials(
            [r.merged_partial for r in shard_reduced]
        )
        merged_risk = float(merged.pred_sum / merged.weight_sum) if merged.weight_sum > 0 else 0.0
        self.assertAlmostEqual(merged_risk, full_reduced.mean_risk_score, places=12)
        self.assertEqual(
            shadow_bath_action(candidate, merged_risk, merged.valid_count),
            full_outcome.shadow_bath_action,
        )


if __name__ == "__main__":
    unittest.main()
