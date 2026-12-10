"""Standard-library ThreadingHTTPServer API and direct route dispatcher."""

from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from urllib.parse import parse_qs, urlparse

from aramid_bath_align.aramid_rule_wal.contracts import BathRuleSpec, LedgerConflictError, LedgerValidationError
from aramid_bath_align.aramid_rule_wal.service import RuleWalLedger
from aramid_bath_align.bath_decimal_red.contracts import ReductionVersionError
from aramid_bath_align.coag_batch_ingest.contracts import WindowBoundaryError
from aramid_bath_align.draft_grad_accum.contracts import AccumulationVersionError
from aramid_bath_align.tow_pad_masker.contracts import MaskingVersionError
from aramid_bath_align.tow_reconcile_aud.contracts import BatchProcessRequest
from aramid_bath_align.tow_reconcile_aud.service import TowReconcileAuditor

REGISTERED_ROUTES = (
    "GET /healthz",
    "GET /routes",
    "GET /api/v1/aramid/state",
    "POST /api/v1/aramid/batches",
    "POST /api/v1/aramid/policies/rollback",
    "GET /api/v1/aramid/audit",
    "POST /api/v1/aramid/trials",
    "GET /api/v1/aramid/trials",
    "POST /api/v1/aramid/trials/takeover",
)


def _decode_json(raw_body: bytes) -> dict[str, object]:
    if not raw_body:
        return {}
    data = json.loads(raw_body.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("JSON request body must be an object")
    return data


def dispatch_http(
    auditor: TowReconcileAuditor,
    method: str,
    raw_path: str,
    raw_body: bytes = b"",
) -> tuple[int, dict[str, object]]:
    """Route an HTTP request to the aramid domain services and return (status, payload)."""
    parsed = urlparse(raw_path)
    path = parsed.path
    query = parse_qs(parsed.query)
    upper_method = method.upper()

    if upper_method == "GET" and path == "/healthz":
        snap = auditor.ledger.get_snapshot()
        return HTTPStatus.OK, {
            "status": "ok",
            "service": "aramid_bath_align",
            "rule_version": snap.rule_version,
            "revision": snap.revision,
        }

    if upper_method == "GET" and path == "/routes":
        return HTTPStatus.OK, {"routes": list(REGISTERED_ROUTES)}

    if upper_method == "GET" and path == "/api/v1/aramid/state":
        snap = auditor.ledger.get_snapshot()
        return HTTPStatus.OK, {
            "revision": snap.revision,
            "rule_version": snap.rule_version,
            "step_index": snap.step_index,
            "weights": list(snap.weights),
            "quarantined_lanes": list(snap.quarantined_lanes),
            "status": snap.status,
            "rule": asdict(snap.rule),
        }

    if upper_method == "GET" and path == "/api/v1/aramid/audit":
        raw_limit = query.get("limit", ["50"])[0]
        try:
            limit = max(1, min(500, int(raw_limit)))
        except ValueError:
            return HTTPStatus.BAD_REQUEST, {"error": "invalid_limit"}
        view = auditor.get_audit_view(limit=limit)
        return HTTPStatus.OK, asdict(view)

    if upper_method == "POST" and path == "/api/v1/aramid/trials":
        try:
            payload = _decode_json(raw_body)
            if not isinstance(payload.get("rule"), dict):
                raise ValueError("rule must be a JSON object")
            rule = BathRuleSpec.from_mapping(dict(payload["rule"]))
            auditor.install_trial_candidate(rule, ts_ms=int(payload.get("ts_ms", 0)))
            return HTTPStatus.OK, asdict(auditor.trial_status())
        except LedgerConflictError as exc:
            return HTTPStatus.CONFLICT, {"error": "conflict", "message": str(exc)}
        except (LedgerValidationError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": "bad_request", "message": str(exc)}

    if upper_method == "GET" and path == "/api/v1/aramid/trials":
        return HTTPStatus.OK, asdict(auditor.trial_status())

    if upper_method == "POST" and path == "/api/v1/aramid/trials/takeover":
        try:
            payload = _decode_json(raw_body)
            snap = auditor.ledger.get_snapshot()
            candidate = auditor.ledger.active_trial_candidate()
            if candidate is None:
                return HTTPStatus.CONFLICT, {"error": "conflict", "message": "no trial candidate installed"}
            evidence = auditor.ledger.get_trial_evidence(candidate.candidate_version, incumbent_revision=snap.revision)
            decision = auditor.trial_decision(evidence, candidate.candidate_version)
            if not decision.ready:
                return HTTPStatus.CONFLICT, {
                    "error": "not_ready",
                    "message": decision.reason,
                    "decision": asdict(decision),
                }
            expected = payload.get("expected_revision")
            promoted = auditor.ledger.promote_trial_candidate(
                candidate.candidate_version,
                expected_revision=None if expected is None else int(expected),
                ts_ms=int(payload.get("ts_ms", 0)),
            )
            return HTTPStatus.OK, {
                "promoted": True,
                "revision": promoted.revision,
                "rule_version": promoted.rule_version,
                "weights": list(promoted.weights),
                "decision": asdict(decision),
            }
        except LedgerConflictError as exc:
            return HTTPStatus.CONFLICT, {"error": "conflict", "message": str(exc)}
        except (LedgerValidationError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": "bad_request", "message": str(exc)}

    if upper_method == "POST" and path == "/api/v1/aramid/batches":
        try:
            payload = _decode_json(raw_body)
            records = payload.get("records")
            if not isinstance(records, list):
                raise ValueError("records must be a JSON array")
            req = BatchProcessRequest(
                batch_id=str(payload["batch_id"]),
                idempotency_key=str(payload.get("idempotency_key") or payload["batch_id"]),
                records=records,
                window_start_ms=int(payload["window_start_ms"]),
                window_end_ms=int(payload["window_end_ms"]),
                batch_size=int(payload.get("batch_size", 8)),
                late_grace_ms=int(payload.get("late_grace_ms", 1500)),
                expected_revision=(
                    None if payload.get("expected_revision") is None else int(payload["expected_revision"])
                ),
                rule_version=(
                    None if payload.get("rule_version") is None else str(payload["rule_version"])
                ),
                pad_tail=bool(payload.get("pad_tail", True)),
                reject_future_strict=bool(payload.get("reject_future_strict", True)),
                created_at_ms=int(payload.get("created_at_ms", 0)),
            )
            report = auditor.process_batch(req)
            return HTTPStatus.OK, asdict(report)
        except LedgerConflictError as exc:
            return HTTPStatus.CONFLICT, {"error": "conflict", "message": str(exc)}
        except (
            WindowBoundaryError,
            MaskingVersionError,
            ReductionVersionError,
            AccumulationVersionError,
            LedgerValidationError,
            KeyError,
            TypeError,
            ValueError,
            json.JSONDecodeError,
        ) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": "bad_request", "message": str(exc)}

    if upper_method == "POST" and path == "/api/v1/aramid/policies/rollback":
        try:
            payload = _decode_json(raw_body)
            target_rev = int(payload["target_revision"])
            reason = str(payload.get("reason", "manual_rollback"))
            retract_ids = tuple(str(x) for x in payload.get("retract_batch_ids", ()))
            ts_ms = int(payload.get("ts_ms", 0))
            res = auditor.rollback_policy(
                target_revision=target_rev,
                reason=reason,
                retract_batch_ids=retract_ids,
                ts_ms=ts_ms,
            )
            return HTTPStatus.OK, asdict(res)
        except LedgerConflictError as exc:
            return HTTPStatus.CONFLICT, {"error": "conflict", "message": str(exc)}
        except (LedgerValidationError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": "bad_request", "message": str(exc)}

    return HTTPStatus.NOT_FOUND, {"error": "not_found", "method": upper_method, "path": path}


class AramidThreadingServer(ThreadingHTTPServer):
    """ThreadingHTTPServer bound to a TowReconcileAuditor instance."""

    daemon_threads = True

    def __init__(self, server_address: tuple[str, int], auditor: TowReconcileAuditor) -> None:
        self.auditor = auditor
        super().__init__(server_address, _AramidRequestHandler)


class _AramidRequestHandler(BaseHTTPRequestHandler):
    """HTTP request handler delegating to dispatch_http."""

    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def _send_json(self, status: int, body: dict[str, object]) -> None:
        encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self) -> None:  # noqa: N802
        auditor: TowReconcileAuditor = self.server.auditor  # type: ignore[attr-defined]
        status, payload = dispatch_http(auditor, "GET", self.path)
        self._send_json(status, payload)

    def do_POST(self) -> None:  # noqa: N802
        auditor: TowReconcileAuditor = self.server.auditor  # type: ignore[attr-defined]
        length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(length) if length > 0 else b""
        status, payload = dispatch_http(auditor, "POST", self.path, raw_body)
        self._send_json(status, payload)


def create_server(host: str = "127.0.0.1", port: int = 8000, db_path: str = ":memory:") -> AramidThreadingServer:
    """Instantiate a configured AramidThreadingServer."""
    ledger = RuleWalLedger(db_path=db_path)
    auditor = TowReconcileAuditor(ledger)
    return AramidThreadingServer((host, port), auditor)
