"""Tests for CLI entrypoints and standard-library HTTP API."""

import contextlib
import io
import json
import threading
import unittest
import urllib.request

from aramid_bath_align.aramid_rule_wal import RuleWalLedger
from aramid_bath_align.cli import main as cli_main
from aramid_bath_align.coag_fuzz_runner import build_synthetic_bath_records
from aramid_bath_align.http_api import create_server, dispatch_http
from aramid_bath_align.tow_reconcile_aud import TowReconcileAuditor


class TestCliAndHttp(unittest.TestCase):
    def test_direct_http_dispatch_health_routes_and_404(self) -> None:
        ledger = RuleWalLedger(":memory:")
        try:
            auditor = TowReconcileAuditor(ledger)
            st_h, body_h = dispatch_http(auditor, "GET", "/healthz")
            self.assertEqual(st_h, 200)
            self.assertEqual(body_h["status"], "ok")

            st_r, body_r = dispatch_http(auditor, "GET", "/routes")
            self.assertEqual(st_r, 200)
            self.assertIn("POST /api/v1/aramid/batches", body_r["routes"])

            st_u, body_u = dispatch_http(auditor, "GET", "/unknown/endpoint")
            self.assertEqual(st_u, 404)
            self.assertEqual(body_u["error"], "not_found")
        finally:
            ledger.close()

    def test_direct_http_batch_commit_audit_and_rollback(self) -> None:
        ledger = RuleWalLedger(":memory:")
        try:
            auditor = TowReconcileAuditor(ledger)
            rows = build_synthetic_bath_records(count=4, seed=55, base_ts_ms=10_000)
            payload = {
                "batch_id": "http-b1",
                "idempotency_key": "http-k1",
                "window_start_ms": 10_000,
                "window_end_ms": 15_000,
                "batch_size": 2,
                "expected_revision": 1,
                "records": rows,
            }
            st_post, res_post = dispatch_http(
                auditor, "POST", "/api/v1/aramid/batches", json.dumps(payload).encode("utf-8")
            )
            self.assertEqual(st_post, 200)
            self.assertTrue(res_post["committed"])

            st_state, res_state = dispatch_http(auditor, "GET", "/api/v1/aramid/state")
            self.assertEqual(st_state, 200)
            self.assertEqual(res_state["revision"], res_post["committed_revision"])

            st_rb, res_rb = dispatch_http(
                auditor,
                "POST",
                "/api/v1/aramid/policies/rollback",
                json.dumps({"target_revision": 1, "reason": "http_test"}).encode("utf-8"),
            )
            self.assertEqual(st_rb, 200)
            self.assertIn("http-b1", res_rb["frozen_batch_ids"])

            st_aud, res_aud = dispatch_http(auditor, "GET", "/api/v1/aramid/audit?limit=10")
            self.assertEqual(st_aud, 200)
            self.assertGreaterEqual(len(res_aud["audit_events"]), 2)
        finally:
            ledger.close()

    def test_direct_http_conflict_and_bad_request(self) -> None:
        ledger = RuleWalLedger(":memory:")
        try:
            auditor = TowReconcileAuditor(ledger)
            bad_req = {"batch_id": "x", "window_start_ms": 10, "window_end_ms": 20, "records": "not-a-list"}
            st_bad, _ = dispatch_http(
                auditor, "POST", "/api/v1/aramid/batches", json.dumps(bad_req).encode("utf-8")
            )
            self.assertEqual(st_bad, 400)

            conflict_req = {
                "batch_id": "x",
                "window_start_ms": 10,
                "window_end_ms": 20,
                "expected_revision": 999,
                "records": build_synthetic_bath_records(count=2, base_ts_ms=10),
            }
            st_conf, _ = dispatch_http(
                auditor, "POST", "/api/v1/aramid/batches", json.dumps(conflict_req).encode("utf-8")
            )
            self.assertEqual(st_conf, 409)
        finally:
            ledger.close()

    def test_ephemeral_socket_http_healthz_smoke(self) -> None:
        server = create_server(host="127.0.0.1", port=0, db_path=":memory:")
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_direct_http_trial_install_status_and_takeover(self) -> None:
        ledger = RuleWalLedger(":memory:")
        try:
            auditor = TowReconcileAuditor(ledger)
            st_install, body_install = dispatch_http(
                auditor,
                "POST",
                "/api/v1/aramid/trials",
                json.dumps({"rule": {"version_id": "bath-v1.5-trial", "draw_scale": 0.2}}).encode("utf-8"),
            )
            self.assertEqual(st_install, 200)
            self.assertTrue(body_install["candidate_installed"])
            self.assertEqual(body_install["candidate_rule"]["version_id"], "bath-v1.5-trial")

            st_get, body_get = dispatch_http(auditor, "GET", "/api/v1/aramid/trials")
            self.assertEqual(st_get, 200)
            self.assertEqual(body_get["evidence"]["batches_seen"], 0)

            # Not enough evidence yet -> takeover must be refused, rule unchanged.
            st_to, body_to = dispatch_http(
                auditor, "POST", "/api/v1/aramid/trials/takeover", b"{}"
            )
            self.assertEqual(st_to, 409)
            self.assertEqual(body_to["error"], "not_ready")
            self.assertEqual(ledger.get_snapshot().rule_version, "bath-v1.0")
        finally:
            ledger.close()

    def test_cli_demo_and_fault_replay(self) -> None:
        buf_demo = io.StringIO()
        with contextlib.redirect_stdout(buf_demo):
            rc_demo = cli_main(["demo"])
        self.assertEqual(rc_demo, 0)
        demo_out = json.loads(buf_demo.getvalue())
        self.assertTrue(demo_out["final_snapshot"]["frozen_batch_02"])

        buf_fuzz = io.StringIO()
        with contextlib.redirect_stdout(buf_fuzz):
            rc_fuzz = cli_main(["fault-replay"])
        self.assertEqual(rc_fuzz, 0)
        fuzz_out = json.loads(buf_fuzz.getvalue())
        self.assertTrue(fuzz_out["passed"])

    def test_cli_bench_outputs_metrics(self) -> None:
        buf_bench = io.StringIO()
        with contextlib.redirect_stdout(buf_bench):
            rc_bench = cli_main(["bench", "--items", "150", "--batch-size", "25"])
        self.assertEqual(rc_bench, 0)
        bench_out = json.loads(buf_bench.getvalue())
        self.assertEqual(bench_out["items"], 150)
        self.assertGreater(bench_out["peak_memory_kib"], 0.0)


if __name__ == "__main__":
    unittest.main()
