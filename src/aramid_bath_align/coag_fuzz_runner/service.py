"""Parity verification, adversarial fault replay, and linear tracemalloc benchmark."""

import random
import time
import tracemalloc

from aramid_bath_align.aramid_rule_wal.contracts import BathRuleSpec, LedgerSnapshot
from aramid_bath_align.aramid_rule_wal.service import RuleWalLedger
from aramid_bath_align.bath_decimal_red.service import BathDecimalReducer, exact_decimal_sum
from aramid_bath_align.coag_batch_ingest.contracts import WindowBoundaryError, WindowPolicy
from aramid_bath_align.coag_batch_ingest.service import CoagBatchIngestor
from aramid_bath_align.coag_fuzz_runner.contracts import (
    FaultReplayReport,
    FiveWayParityReport,
    LinearBenchReport,
)
from aramid_bath_align.draft_grad_accum.contracts import GradStepOutcome
from aramid_bath_align.draft_grad_accum.service import DraftGradAccumulator
from aramid_bath_align.filament_break_gate.service import FilamentBreakGate
from aramid_bath_align.tow_pad_masker.service import TowPadMasker, compute_shifted_moments
from aramid_bath_align.tow_reconcile_aud.contracts import BatchProcessRequest
from aramid_bath_align.tow_reconcile_aud.service import TowReconcileAuditor


def build_synthetic_bath_records(
    count: int = 24,
    seed: int = 9715,
    base_ts_ms: int = 1_700_000_000_000,
    include_sentinel: bool = False,
) -> list[dict[str, object]]:
    """Generate deterministic aramid coagulation bath and tow tension records."""
    rng = random.Random(seed)
    lanes = ("lane-A1", "lane-A2", "lane-B1", "lane-B2")
    rows: list[dict[str, object]] = []
    for idx in range(count):
        lane = lanes[idx % len(lanes)]
        dmso = round(65.0 + rng.uniform(-6.0, 7.5), 4)
        temp = round(63.5 + rng.uniform(-2.5, 3.5), 4)
        tension = round(140.0 + rng.uniform(-28.0, 42.0), 4)
        draw = round(2.2 + rng.uniform(-0.35, 0.55), 4)
        risk = round(min(0.95, max(0.05, 0.25 + 0.004 * (tension - 135.0) + 0.08 * (draw - 2.2))), 4)
        if include_sentinel and idx == count - 1:
            tension = -9999.0
        rows.append(
            {
                "sample_id": f"s-{idx:05d}",
                "lane_id": lane,
                "assay_ts_ms": base_ts_ms + idx * 120,
                "dmso_pct": dmso,
                "bath_temp_c": temp,
                "tow_tension_cn": tension,
                "draw_ratio": draw,
                "break_risk_label": risk,
            }
        )
    return rows


class CoagFuzzRunner:
    """Executes 5-way numerical parity checks, fault replays, and O(N) benchmarks."""

    def __init__(self) -> None:
        self._ingestor = CoagBatchIngestor()
        self._masker = TowPadMasker()
        self._reducer = BathDecimalReducer()
        self._accumulator = DraftGradAccumulator()
        self._gate = FilamentBreakGate()

    def _run_topology(
        self,
        records: list[dict[str, object]],
        snapshot: LedgerSnapshot,
        batch_size: int,
        pad_tail: bool,
        window_start_ms: int,
        window_end_ms: int,
    ) -> GradStepOutcome:
        policy = WindowPolicy(
            window_start_ms=window_start_ms,
            window_end_ms=window_end_ms,
            late_grace_ms=10_000,
            batch_size=batch_size,
            pad_tail=pad_tail,
        )
        ingested = self._ingestor.ingest(
            batch_id=f"parity-{batch_size}",
            records=records,
            policy=policy,
            rule_version=snapshot.rule_version,
            base_revision=snapshot.revision,
        )
        masked = self._masker.mask_and_scale(ingested, snapshot.rule, snapshot.quarantined_lanes)
        reduced = self._reducer.reduce_bundle(masked, snapshot)
        return self._accumulator.step_from_reduced(reduced, snapshot)

    def run_five_way_parity(
        self,
        records: list[dict[str, object]] | None = None,
        seed: int = 9715,
        tolerance: float = 1e-11,
    ) -> FiveWayParityReport:
        """Verify exact equivalence across single, micro, full, shuffled, and sharded runs."""
        base_ts = 1_700_000_000_000
        rows = records if records is not None else build_synthetic_bath_records(count=19, seed=seed, include_sentinel=True)
        min_ts = min(int(r["assay_ts_ms"]) for r in rows)
        max_ts = max(int(r["assay_ts_ms"]) for r in rows)
        win_start = min(base_ts, min_ts)
        win_end = max(base_ts + 100_000, max_ts + 1000)

        rule = BathRuleSpec(version_id="bath-parity-v1")
        snapshot = LedgerSnapshot(
            revision=1,
            rule_version=rule.version_id,
            rule=rule,
            step_index=2,
            weights=(0.14, -0.06, 0.11, 0.03),
            quarantined_lanes=(),
        )

        single = self._run_topology(rows, snapshot, batch_size=1, pad_tail=False, window_start_ms=win_start, window_end_ms=win_end)
        micro = self._run_topology(rows, snapshot, batch_size=3, pad_tail=True, window_start_ms=win_start, window_end_ms=win_end)
        full = self._run_topology(rows, snapshot, batch_size=len(rows), pad_tail=False, window_start_ms=win_start, window_end_ms=win_end)

        rng = random.Random(seed + 17)
        shuffled_rows = list(rows)
        rng.shuffle(shuffled_rows)
        shuffled = self._run_topology(shuffled_rows, snapshot, batch_size=4, pad_tail=True, window_start_ms=win_start, window_end_ms=win_end)

        lane_groups: dict[str, list[dict[str, object]]] = {}
        for row in rows:
            lane_groups.setdefault(str(row["lane_id"]), []).append(row)
        partials = []
        for lane_id in sorted(lane_groups):
            lane_rows = lane_groups[lane_id]
            pol = WindowPolicy(window_start_ms=win_start, window_end_ms=win_end, late_grace_ms=10_000, batch_size=3, pad_tail=True)
            ing = self._ingestor.ingest(f"shard-{lane_id}", lane_rows, pol, snapshot.rule_version, snapshot.revision)
            msk = self._masker.mask_and_scale(ing, snapshot.rule, snapshot.quarantined_lanes)
            red = self._reducer.reduce_bundle(msk, snapshot)
            if red.merged_partial.valid_count > 0:
                partials.append(red.merged_partial)
        merged_shard = self._reducer.merge_partials(partials)
        buf = self._accumulator.empty_buffer(snapshot)
        buf = self._accumulator.add_partial(buf, merged_shard)
        sharded = self._accumulator.finalize_step(buf, snapshot)

        modes = {
            "single_row": single,
            "micro_batch": micro,
            "full_batch": full,
            "shuffled_order": shuffled,
            "sharded_lanes": sharded,
        }
        max_w = 0.0
        max_g = 0.0
        all_ok = True
        details: dict[str, str] = {}
        for name, outcome in modes.items():
            check = self._gate.verify_parity(full, outcome, tolerance=tolerance)
            max_w = max(max_w, check.max_weight_diff)
            max_g = max(max_g, check.max_grad_diff)
            all_ok = all_ok and check.matched
            details[name] = check.detail

        return FiveWayParityReport(
            all_matched=all_ok,
            sample_count=len(rows),
            max_weight_diff=max_w,
            max_grad_diff=max_g,
            mode_weights={k: v.updated_weights for k, v in modes.items()},
            mode_details=details,
        )

    def run_fault_replay(self, seed: int = 9715) -> FaultReplayReport:
        """Run adversarial checks covering cancellation, future leak, sentinels, and rollback."""
        parity = self.run_five_way_parity(seed=seed)

        large_sum = exact_decimal_sum([1e16, 1.25, -1e16, 0.75])
        moments = compute_shifted_moments([[1e9 + 1.0, 50.0], [1e9 + 3.0, 50.0], [1e9 + 5.0, 50.0]])
        cancellation_ok = (large_sum == 2) and abs(moments.variances[0] - (8.0 / 3.0)) < 1e-12 and moments.stds[1] >= 1e-6

        future_blocked = False
        try:
            pol = WindowPolicy(window_start_ms=1000, window_end_ms=2000, batch_size=2)
            rows = build_synthetic_bath_records(count=2, base_ts_ms=1500)
            rows[1]["assay_ts_ms"] = 2500
            self._ingestor.ingest("future-test", rows, pol, "bath-v1.0", 1)
        except WindowBoundaryError:
            future_blocked = True

        ledger = RuleWalLedger(":memory:")
        auditor = TowReconcileAuditor(ledger)
        r1 = build_synthetic_bath_records(count=6, seed=seed + 1, base_ts_ms=10_000)
        rep1 = auditor.process_batch(
            BatchProcessRequest(
                batch_id="replay-b1",
                idempotency_key="replay-k1",
                records=r1,
                window_start_ms=10_000,
                window_end_ms=20_000,
                batch_size=4,
            )
        )
        snap_after_b1 = ledger.get_snapshot()
        ledger.publish_rule(BathRuleSpec(version_id="bath-v2.0", draw_scale=1.15), expected_revision=snap_after_b1.revision)
        r2 = build_synthetic_bath_records(count=6, seed=seed + 2, base_ts_ms=21_000)
        rep2 = auditor.process_batch(
            BatchProcessRequest(
                batch_id="replay-b2",
                idempotency_key="replay-k2",
                records=r2,
                window_start_ms=21_000,
                window_end_ms=30_000,
                batch_size=4,
                rule_version="bath-v2.0",
            )
        )
        rb = auditor.rollback_policy(target_revision=rep1.committed_revision, reason="fault_replay_verify")
        stale_rep = auditor.process_batch(
            BatchProcessRequest(
                batch_id="replay-stale",
                idempotency_key="replay-stale-k",
                records=r2,
                window_start_ms=21_000,
                window_end_ms=30_000,
                batch_size=4,
                rule_version="bath-v2.0",
            )
        )
        rollback_ok = (
            rep2.committed
            and ledger.is_batch_frozen("replay-b2")
            and rb.restored_revision == rep1.committed_revision
            and stale_rep.stale_blocked
        )
        ledger.close()

        checks = {
            "five_way_parity": parity.all_matched,
            "offset_cancellation_and_floor": cancellation_ok,
            "future_window_blocked": future_blocked,
            "rollback_and_stale_freeze": rollback_ok,
        }
        return FaultReplayReport(
            passed=all(checks.values()),
            parity=parity,
            checks=checks,
            diagnostics={
                "restored_revision": rb.restored_revision,
                "frozen_batches": list(rb.frozen_batch_ids),
                "max_weight_diff": parity.max_weight_diff,
            },
        )

    def _execute_pipeline_pass(self, items: int, batch_size: int) -> tuple[float, list[float], str]:
        base_ts = 1_700_000_000_000
        rows = build_synthetic_bath_records(count=items, seed=9715, base_ts_ms=base_ts)
        rule = BathRuleSpec(version_id="bath-bench-v1")
        snapshot = LedgerSnapshot(
            revision=1,
            rule_version=rule.version_id,
            rule=rule,
            step_index=0,
            weights=(0.12, -0.08, 0.15, 0.05),
            quarantined_lanes=(),
        )
        policy = WindowPolicy(
            window_start_ms=base_ts,
            window_end_ms=base_ts + items * 200 + 1000,
            late_grace_ms=5000,
            batch_size=batch_size,
            pad_tail=True,
        )
        slice_times_ms: list[float] = []
        t0 = time.perf_counter()
        ingested = self._ingestor.ingest("bench-batch", rows, policy, rule.version_id, snapshot.revision)
        masked = self._masker.mask_and_scale(ingested, rule, ())
        buf = self._accumulator.empty_buffer(snapshot)
        for mb in masked.micro_batches:
            st0 = time.perf_counter()
            partial = self._reducer.accumulate_slice(mb.records, snapshot.weights, rule.version_id, snapshot.revision)
            buf = self._accumulator.add_partial(buf, partial)
            slice_times_ms.append((time.perf_counter() - st0) * 1000.0)
        step = self._accumulator.finalize_step(buf, snapshot)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        checksum = f"{step.updated_weights[0]:.8f}:{step.l2_param_delta:.8f}"
        return elapsed_ms, slice_times_ms, checksum

    def run_linear_bench(self, items: int = 1500, batch_size: int = 50) -> LinearBenchReport:
        """Measure O(N) runtime, P95 slice latency, and tracemalloc peak memory."""
        small_items = max(100, items // 3)
        # Warm up and measure small vs full passes under identical non-traced timing
        self._execute_pipeline_pass(min(50, small_items), min(25, batch_size))
        small_ms, _, _ = self._execute_pipeline_pass(small_items, min(batch_size, small_items))
        elapsed_ms, slice_times, checksum = self._execute_pipeline_pass(items, batch_size)

        tracemalloc.start()
        try:
            self._execute_pipeline_pass(items, batch_size)
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        sorted_slices = sorted(slice_times) or [0.0]
        p95_idx = min(len(sorted_slices) - 1, int(0.95 * (len(sorted_slices) - 1)))
        p95_ms = sorted_slices[p95_idx]
        ips = (items / (elapsed_ms / 1000.0)) if elapsed_ms > 0 else 0.0
        peak_kib = peak_bytes / 1024.0
        bpi = peak_bytes / max(1, items)
        expected_scale = items / small_items
        scaling_ratio = (elapsed_ms / max(small_ms, 0.01)) / expected_scale

        return LinearBenchReport(
            items=items,
            batch_size=batch_size,
            elapsed_ms=round(elapsed_ms, 3),
            items_per_sec=round(ips, 1),
            p95_slice_ms=round(p95_ms, 4),
            peak_memory_kib=round(peak_kib, 2),
            bytes_per_item=round(bpi, 2),
            scaling_ratio=round(scaling_ratio, 3),
            canonical_checksum=checksum,
        )
