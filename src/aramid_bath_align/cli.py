"""Command-line interface for aramid coagulation bath numerical alignment."""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
from typing import Sequence

from aramid_bath_align.aramid_rule_wal.contracts import BathRuleSpec
from aramid_bath_align.aramid_rule_wal.service import RuleWalLedger
from aramid_bath_align.coag_fuzz_runner.service import CoagFuzzRunner, build_synthetic_bath_records
from aramid_bath_align.http_api import create_server
from aramid_bath_align.tow_reconcile_aud.contracts import BatchProcessRequest
from aramid_bath_align.tow_reconcile_aud.service import TowReconcileAuditor


def load_default_config(config_path: str | None = None) -> dict[str, object]:
    """Load runtime defaults from JSON configuration if available."""
    candidate = config_path or os.environ.get("ARAMID_CONFIG_PATH")
    if candidate and Path(candidate).is_file():
        return dict(json.loads(Path(candidate).read_text(encoding="utf-8")))
    local_cfg = Path(__file__).resolve().parents[2] / "config" / "defaults.json"
    if local_cfg.is_file():
        return dict(json.loads(local_cfg.read_text(encoding="utf-8")))
    return {}


def run_demo_workflow(db_path: str = ":memory:") -> dict[str, object]:
    """Execute end-to-end aramid bath alignment demo with shadow trials and rollback."""
    cfg = load_default_config()
    init_weights = tuple(float(x) for x in cfg.get("initial_weights", (0.12, -0.08, 0.15, 0.05)))
    rule_v1 = BathRuleSpec(
        version_id=str(cfg.get("default_rule_version", "bath-v1.0")),
        base_lr=float(cfg.get("base_lr", 0.08)),
        lr_decay=float(cfg.get("lr_decay", 0.02)),
        clip_norm=float(cfg.get("clip_norm", 1.5)),
        l2_reg=float(cfg.get("l2_reg", 0.01)),
    )
    ledger = RuleWalLedger(db_path=db_path, initial_rule=rule_v1, initial_weights=init_weights)
    try:
        auditor = TowReconcileAuditor(ledger)
        base_ts = 1_700_000_000_000
        rows_a = build_synthetic_bath_records(count=12, seed=101, base_ts_ms=base_ts, include_sentinel=True)
        rep_a = auditor.process_batch(
            BatchProcessRequest(
                batch_id="demo-batch-01",
                idempotency_key="demo-idem-01",
                records=rows_a,
                window_start_ms=base_ts,
                window_end_ms=base_ts + 50_000,
                batch_size=5,
            )
        )
        # Install a shadow candidate: advisory risk/suggestion only. The official
        # verdict above and below continues to come from the incumbent rule.
        candidate_cfg = dict(cfg.get("trial_candidate", {}))
        if candidate_cfg:
            auditor.install_trial_candidate(BathRuleSpec.from_mapping(candidate_cfg), ts_ms=base_ts)
        rows_t = build_synthetic_bath_records(count=10, seed=303, base_ts_ms=base_ts + 55_000)
        rep_trial = auditor.process_batch(
            BatchProcessRequest(
                batch_id="demo-batch-trial",
                idempotency_key="demo-idem-trial",
                records=rows_t,
                window_start_ms=base_ts + 55_000,
                window_end_ms=base_ts + 70_000,
                batch_size=5,
            )
        )
        snap = ledger.get_snapshot()
        rule_v2 = BathRuleSpec(version_id="bath-v2.0", draw_scale=1.18, base_lr=0.06)
        ledger.publish_rule(rule_v2, expected_revision=snap.revision)
        rows_b = build_synthetic_bath_records(count=8, seed=202, base_ts_ms=base_ts + 60_000)
        rep_b = auditor.process_batch(
            BatchProcessRequest(
                batch_id="demo-batch-02",
                idempotency_key="demo-idem-02",
                records=rows_b,
                window_start_ms=base_ts + 60_000,
                window_end_ms=base_ts + 90_000,
                batch_size=4,
                rule_version="bath-v2.0",
            )
        )
        rb = auditor.rollback_policy(
            target_revision=rep_a.committed_revision,
            reason="demo_rule_rollback",
        )
        return {
            "batch_01": asdict(rep_a),
            "batch_trial": asdict(rep_trial),
            "trial_status": asdict(auditor.trial_status()),
            "batch_02": asdict(rep_b),
            "rollback": asdict(rb),
            "final_snapshot": {
                "revision": ledger.get_snapshot().revision,
                "rule_version": ledger.get_snapshot().rule_version,
                "weights": list(ledger.get_snapshot().weights),
                "frozen_batch_02": ledger.is_batch_frozen("demo-batch-02"),
            },
        }
    finally:
        ledger.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="aramid_bath_align", description="Aramid coagulation bath aligner CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run end-to-end diagnostic workflow")
    p_demo.add_argument("--db", default=":memory:", help="SQLite WAL database path")

    p_bench = sub.add_parser("bench", help="Run O(N) linear latency and tracemalloc benchmark")
    p_bench.add_argument("--items", type=int, default=1500, help="Number of assay records")
    p_bench.add_argument("--batch-size", type=int, default=50, help="Micro-batch size")

    p_fault = sub.add_parser("fault-replay", aliases=["fuzz"], help="Run 5-way parity and fault replay suite")
    p_fault.add_argument("--seed", type=int, default=9715, help="Deterministic RNG seed")

    p_serve = sub.add_parser("serve", help="Start standard-library ThreadingHTTPServer")
    p_serve.add_argument("--host", default="0.0.0.0", help="Bind host")
    p_serve.add_argument("--port", type=int, default=8000, help="Bind port")
    p_serve.add_argument("--db", default=os.environ.get("ARAMID_DB_PATH", ":memory:"), help="SQLite DB path")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    runner = CoagFuzzRunner()

    if args.command == "demo":
        print(json.dumps(run_demo_workflow(db_path=args.db), indent=2, ensure_ascii=False))
        return 0
    if args.command == "bench":
        report = runner.run_linear_bench(items=args.items, batch_size=args.batch_size)
        print(json.dumps(asdict(report), indent=2, ensure_ascii=False))
        return 0
    if args.command in {"fault-replay", "fuzz"}:
        report = runner.run_fault_replay(seed=args.seed)
        print(json.dumps(asdict(report), indent=2, ensure_ascii=False))
        return 0 if report.passed else 1
    if args.command == "serve":
        server = create_server(host=args.host, port=args.port, db_path=args.db)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
