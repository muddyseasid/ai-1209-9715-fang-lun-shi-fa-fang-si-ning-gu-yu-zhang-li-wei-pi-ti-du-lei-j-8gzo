"""SQLite WAL ledger implementation for versioned rules, checkpoints, and rollbacks."""

from contextlib import contextmanager
from dataclasses import asdict
import json
from pathlib import Path
import sqlite3
from typing import Iterator

from aramid_bath_align.aramid_rule_wal.contracts import (
    AuditEntry,
    BathRuleSpec,
    CommitCheckpointRequest,
    CommitCheckpointResult,
    LedgerConflictError,
    LedgerSnapshot,
    LedgerValidationError,
    RollbackResult,
    TrialCandidateRecord,
    TrialEvidence,
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS rule_versions (
    version_id TEXT PRIMARY KEY, temp_coeff REAL NOT NULL, draw_scale REAL NOT NULL,
    base_lr REAL NOT NULL, lr_decay REAL NOT NULL, clip_norm REAL NOT NULL,
    l2_reg REAL NOT NULL, replenish_threshold REAL NOT NULL, dilute_threshold REAL NOT NULL,
    quarantine_z REAL NOT NULL, long_tail_z REAL NOT NULL, ref_temp_c REAL NOT NULL,
    ref_dmso_pct REAL NOT NULL, created_at_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS ledger_checkpoints (
    revision INTEGER PRIMARY KEY AUTOINCREMENT, rule_version TEXT NOT NULL,
    step_index INTEGER NOT NULL, weights_json TEXT NOT NULL, quarantined_lanes_json TEXT NOT NULL,
    batch_id TEXT NOT NULL, idempotency_key TEXT UNIQUE NOT NULL, payload_digest TEXT NOT NULL,
    status TEXT NOT NULL, parent_revision INTEGER NOT NULL, created_at_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS batch_registry (
    batch_id TEXT PRIMARY KEY, idempotency_key TEXT UNIQUE NOT NULL, payload_digest TEXT NOT NULL,
    rule_version TEXT NOT NULL, base_revision INTEGER NOT NULL, committed_revision INTEGER NOT NULL,
    status TEXT NOT NULL, verdict TEXT NOT NULL, created_at_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS audit_journal (
    seq INTEGER PRIMARY KEY AUTOINCREMENT, event_type TEXT NOT NULL, revision INTEGER NOT NULL,
    rule_version TEXT NOT NULL, batch_id TEXT NOT NULL, summary_json TEXT NOT NULL,
    created_at_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS active_pointer (
    id INTEGER PRIMARY KEY CHECK (id = 1), current_revision INTEGER NOT NULL, active_rule_version TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS trial_candidates (
    candidate_version TEXT PRIMARY KEY, incumbent_version TEXT NOT NULL,
    rule_json TEXT NOT NULL, status TEXT NOT NULL, created_at_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS trial_evidence (
    candidate_version TEXT PRIMARY KEY, incumbent_version TEXT NOT NULL,
    batches_seen INTEGER NOT NULL, rare_witnesses INTEGER NOT NULL,
    incumbent_risk_sum REAL NOT NULL, shadow_risk_sum REAL NOT NULL,
    incumbent_false_positives INTEGER NOT NULL, shadow_false_positives INTEGER NOT NULL,
    last_batch_id TEXT NOT NULL, created_at_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS trial_outcomes (
    seq INTEGER PRIMARY KEY AUTOINCREMENT, batch_id TEXT NOT NULL, candidate_version TEXT NOT NULL,
    incumbent_version TEXT NOT NULL, official_action TEXT NOT NULL, shadow_action TEXT NOT NULL,
    incumbent_risk REAL NOT NULL, shadow_risk REAL NOT NULL, is_rare INTEGER NOT NULL,
    official_false_positive INTEGER NOT NULL, shadow_false_positive INTEGER NOT NULL,
    valid_count INTEGER NOT NULL, elapsed_ms REAL NOT NULL, peak_memory_kib REAL NOT NULL,
    created_at_ms INTEGER NOT NULL
);
"""


class RuleWalLedger:
    """Thread-safe SQLite WAL persistence for aramid spinning rules and checkpoints."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        initial_rule: BathRuleSpec | None = None,
        initial_weights: tuple[float, ...] = (0.12, -0.08, 0.15, 0.05),
    ) -> None:
        self._db_path = str(db_path)
        self._is_memory = self._db_path == ":memory:"
        if not self._is_memory:
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._shared_conn: sqlite3.Connection | None = None
        if self._is_memory:
            self._shared_conn = sqlite3.connect(":memory:", check_same_thread=False)
            self._shared_conn.row_factory = sqlite3.Row
        self._bootstrap(initial_rule or BathRuleSpec(version_id="bath-v1.0"), initial_weights)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        if self._shared_conn is not None:
            yield self._shared_conn
            return
        conn = sqlite3.connect(self._db_path, timeout=5.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA busy_timeout=5000")
            yield conn
        finally:
            conn.close()

    def close(self) -> None:
        if self._shared_conn is not None:
            self._shared_conn.close()
            self._shared_conn = None

    def _bootstrap(self, default_rule: BathRuleSpec, initial_weights: tuple[float, ...]) -> None:
        default_rule.validate()
        with self._connect() as conn:
            conn.executescript(_SCHEMA_SQL)
            if conn.execute("SELECT current_revision FROM active_pointer WHERE id = 1").fetchone() is not None:
                return
            conn.execute("BEGIN IMMEDIATE")
            try:
                self._upsert_rule_row(conn, default_rule)
                cur = conn.execute(
                    "INSERT INTO ledger_checkpoints (rule_version, step_index, weights_json, "
                    "quarantined_lanes_json, batch_id, idempotency_key, payload_digest, status, "
                    "parent_revision, created_at_ms) VALUES (?, 0, ?, '[]', 'bootstrap', "
                    "'bootstrap-init', 'bootstrap', 'ACTIVE', 0, 0)",
                    (default_rule.version_id, json.dumps(list(initial_weights))),
                )
                rev = int(cur.lastrowid)
                conn.execute(
                    "INSERT INTO active_pointer (id, current_revision, active_rule_version) VALUES (1, ?, ?)",
                    (rev, default_rule.version_id),
                )
                conn.execute(
                    "INSERT INTO audit_journal (event_type, revision, rule_version, batch_id, summary_json, created_at_ms) "
                    "VALUES ('BOOTSTRAP', ?, ?, 'bootstrap', ?, 0)",
                    (rev, default_rule.version_id, json.dumps({"weights": list(initial_weights)})),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    @staticmethod
    def _upsert_rule_row(conn: sqlite3.Connection, rule: BathRuleSpec) -> None:
        conn.execute(
            "INSERT INTO rule_versions (version_id, temp_coeff, draw_scale, base_lr, lr_decay, "
            "clip_norm, l2_reg, replenish_threshold, dilute_threshold, quarantine_z, long_tail_z, "
            "ref_temp_c, ref_dmso_pct, created_at_ms) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(version_id) DO UPDATE SET temp_coeff=excluded.temp_coeff, "
            "draw_scale=excluded.draw_scale, base_lr=excluded.base_lr, lr_decay=excluded.lr_decay, "
            "clip_norm=excluded.clip_norm, l2_reg=excluded.l2_reg, "
            "replenish_threshold=excluded.replenish_threshold, dilute_threshold=excluded.dilute_threshold, "
            "quarantine_z=excluded.quarantine_z, long_tail_z=excluded.long_tail_z, "
            "ref_temp_c=excluded.ref_temp_c, ref_dmso_pct=excluded.ref_dmso_pct",
            (
                rule.version_id, rule.temp_coeff, rule.draw_scale, rule.base_lr, rule.lr_decay,
                rule.clip_norm, rule.l2_reg, rule.replenish_threshold, rule.dilute_threshold,
                rule.quarantine_z, rule.long_tail_z, rule.ref_temp_c, rule.ref_dmso_pct, rule.created_at_ms,
            ),
        )

    @staticmethod
    def _row_to_rule(row: sqlite3.Row) -> BathRuleSpec:
        return BathRuleSpec(
            version_id=str(row["version_id"]), temp_coeff=float(row["temp_coeff"]),
            draw_scale=float(row["draw_scale"]), base_lr=float(row["base_lr"]),
            lr_decay=float(row["lr_decay"]), clip_norm=float(row["clip_norm"]),
            l2_reg=float(row["l2_reg"]), replenish_threshold=float(row["replenish_threshold"]),
            dilute_threshold=float(row["dilute_threshold"]), quarantine_z=float(row["quarantine_z"]),
            long_tail_z=float(row["long_tail_z"]), ref_temp_c=float(row["ref_temp_c"]),
            ref_dmso_pct=float(row["ref_dmso_pct"]), created_at_ms=int(row["created_at_ms"]),
        )

    def publish_rule(self, rule: BathRuleSpec, expected_revision: int | None = None) -> LedgerSnapshot:
        """Persist a new active rule version and checkpoint pointer."""
        rule.validate()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                cur_rev = int(conn.execute("SELECT current_revision FROM active_pointer WHERE id = 1").fetchone()["current_revision"])
                if expected_revision is not None and expected_revision != cur_rev:
                    raise LedgerConflictError(f"expected revision {expected_revision}, active revision is {cur_rev}")
                ckpt = conn.execute(
                    "SELECT step_index, weights_json, quarantined_lanes_json FROM ledger_checkpoints WHERE revision = ?",
                    (cur_rev,),
                ).fetchone()
                self._upsert_rule_row(conn, rule)
                cur = conn.execute(
                    "INSERT INTO ledger_checkpoints (rule_version, step_index, weights_json, "
                    "quarantined_lanes_json, batch_id, idempotency_key, payload_digest, status, "
                    "parent_revision, created_at_ms) VALUES (?, ?, ?, ?, ?, ?, ?, 'ACTIVE', ?, ?)",
                    (
                        rule.version_id, int(ckpt["step_index"]), ckpt["weights_json"], ckpt["quarantined_lanes_json"],
                        f"rule-publish-{rule.version_id}-{cur_rev + 1}", f"rule:{rule.version_id}:{cur_rev}",
                        f"rule:{rule.version_id}", cur_rev, rule.created_at_ms,
                    ),
                )
                new_rev = int(cur.lastrowid)
                conn.execute("UPDATE active_pointer SET current_revision = ?, active_rule_version = ? WHERE id = 1", (new_rev, rule.version_id))
                conn.execute(
                    "INSERT INTO audit_journal (event_type, revision, rule_version, batch_id, summary_json, created_at_ms) "
                    "VALUES ('RULE_PUBLISH', ?, ?, '', ?, ?)",
                    (new_rev, rule.version_id, json.dumps({"parent_revision": cur_rev}), rule.created_at_ms),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        return self.get_snapshot()

    def get_snapshot(self) -> LedgerSnapshot:
        """Read current active rule version, weights, and quarantined spinning positions."""
        with self._connect() as conn:
            rev = int(conn.execute("SELECT current_revision FROM active_pointer WHERE id = 1").fetchone()["current_revision"])
            ckpt = conn.execute("SELECT * FROM ledger_checkpoints WHERE revision = ?", (rev,)).fetchone()
            rule_row = conn.execute("SELECT * FROM rule_versions WHERE version_id = ?", (ckpt["rule_version"],)).fetchone()
            return LedgerSnapshot(
                revision=rev, rule_version=str(ckpt["rule_version"]), rule=self._row_to_rule(rule_row),
                step_index=int(ckpt["step_index"]),
                weights=tuple(float(v) for v in json.loads(ckpt["weights_json"])),
                quarantined_lanes=tuple(str(v) for v in json.loads(ckpt["quarantined_lanes_json"])),
                status=str(ckpt["status"]),
            )

    def commit_checkpoint(self, req: CommitCheckpointRequest) -> CommitCheckpointResult:
        """Commit an idempotent batch checkpoint guarded by optimistic revision lock."""
        if not req.batch_id.strip() or not req.idempotency_key.strip():
            raise LedgerValidationError("batch_id and idempotency_key must be non-empty")
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                existing = conn.execute("SELECT * FROM batch_registry WHERE idempotency_key = ?", (req.idempotency_key,)).fetchone()
                if existing is not None:
                    if str(existing["payload_digest"]) != req.payload_digest:
                        raise LedgerConflictError(f"idempotency_key {req.idempotency_key!r} reused with different payload")
                    ckpt = conn.execute("SELECT * FROM ledger_checkpoints WHERE revision = ?", (int(existing["committed_revision"]),)).fetchone()
                    conn.execute("COMMIT")
                    return CommitCheckpointResult(
                        revision=int(ckpt["revision"]), rule_version=str(ckpt["rule_version"]),
                        step_index=int(ckpt["step_index"]),
                        weights=tuple(float(v) for v in json.loads(ckpt["weights_json"])),
                        deduplicated=True, status=str(existing["status"]),
                    )
                ptr = conn.execute("SELECT current_revision, active_rule_version FROM active_pointer WHERE id = 1").fetchone()
                cur_rev, active_rule = int(ptr["current_revision"]), str(ptr["active_rule_version"])
                if req.expected_revision != cur_rev:
                    raise LedgerConflictError(f"stale expected_revision={req.expected_revision}, current={cur_rev}")
                if req.rule_version != active_rule:
                    raise LedgerConflictError(f"stale rule_version={req.rule_version!r}, active={active_rule!r}")
                cur = conn.execute(
                    "INSERT INTO ledger_checkpoints (rule_version, step_index, weights_json, "
                    "quarantined_lanes_json, batch_id, idempotency_key, payload_digest, status, "
                    "parent_revision, created_at_ms) VALUES (?, ?, ?, ?, ?, ?, ?, 'ACTIVE', ?, ?)",
                    (
                        req.rule_version, req.step_index, json.dumps(list(req.weights)),
                        json.dumps(sorted(set(req.quarantined_lanes))), req.batch_id,
                        req.idempotency_key, req.payload_digest, cur_rev, req.created_at_ms,
                    ),
                )
                new_rev = int(cur.lastrowid)
                conn.execute(
                    "INSERT INTO batch_registry (batch_id, idempotency_key, payload_digest, rule_version, "
                    "base_revision, committed_revision, status, verdict, created_at_ms) "
                    "VALUES (?, ?, ?, ?, ?, ?, 'COMMITTED', ?, ?)",
                    (req.batch_id, req.idempotency_key, req.payload_digest, req.rule_version, req.expected_revision, new_rev, req.verdict, req.created_at_ms),
                )
                conn.execute("UPDATE active_pointer SET current_revision = ? WHERE id = 1", (new_rev,))
                conn.execute(
                    "INSERT INTO audit_journal (event_type, revision, rule_version, batch_id, summary_json, created_at_ms) "
                    "VALUES ('BATCH_COMMIT', ?, ?, ?, ?, ?)",
                    (new_rev, req.rule_version, req.batch_id, json.dumps(req.audit_summary), req.created_at_ms),
                )
                conn.execute("COMMIT")
                return CommitCheckpointResult(
                    revision=new_rev, rule_version=req.rule_version, step_index=req.step_index,
                    weights=req.weights, deduplicated=False, status="COMMITTED",
                )
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def rollback_to(
        self, target_revision: int, reason: str, retract_batch_ids: tuple[str, ...] = (), ts_ms: int = 0
    ) -> RollbackResult:
        """Roll back active pointer and freeze superseded or retracted batches."""
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                target = conn.execute("SELECT * FROM ledger_checkpoints WHERE revision = ?", (target_revision,)).fetchone()
                if target is None:
                    raise LedgerValidationError(f"target_revision {target_revision} does not exist")
                if str(target["status"]) in {"ROLLED_BACK", "RETRACTED"}:
                    raise LedgerConflictError(f"target_revision {target_revision} is {target['status']}")
                superseded_revs = tuple(
                    int(r["revision"]) for r in conn.execute(
                        "SELECT revision FROM ledger_checkpoints WHERE revision > ? AND status = 'ACTIVE'", (target_revision,)
                    ).fetchall()
                )
                conn.execute("UPDATE ledger_checkpoints SET status = 'ROLLED_BACK' WHERE revision > ? AND status = 'ACTIVE'", (target_revision,))
                frozen_ids = [
                    str(r["batch_id"]) for r in conn.execute(
                        "SELECT batch_id FROM batch_registry WHERE committed_revision > ? AND status = 'COMMITTED'", (target_revision,)
                    ).fetchall()
                ]
                conn.execute("UPDATE batch_registry SET status = 'FROZEN_STALE' WHERE committed_revision > ? AND status = 'COMMITTED'", (target_revision,))
                retracted_list: list[str] = []
                for bid in retract_batch_ids:
                    if conn.execute("SELECT batch_id FROM batch_registry WHERE batch_id = ?", (bid,)).fetchone() is not None:
                        conn.execute("UPDATE batch_registry SET status = 'RETRACTED' WHERE batch_id = ?", (bid,))
                        conn.execute("UPDATE ledger_checkpoints SET status = 'RETRACTED' WHERE batch_id = ?", (bid,))
                        retracted_list.append(bid)
                conn.execute("UPDATE active_pointer SET current_revision = ?, active_rule_version = ? WHERE id = 1", (target_revision, str(target["rule_version"])))
                conn.execute(
                    "INSERT INTO audit_journal (event_type, revision, rule_version, batch_id, summary_json, created_at_ms) "
                    "VALUES ('ROLLBACK', ?, ?, '', ?, ?)",
                    (target_revision, str(target["rule_version"]), json.dumps({"reason": reason, "frozen_batches": frozen_ids, "retracted_batches": retracted_list, "rolled_back_revisions": list(superseded_revs)}), ts_ms),
                )
                conn.execute("COMMIT")
                return RollbackResult(
                    restored_revision=target_revision, restored_rule_version=str(target["rule_version"]),
                    restored_step_index=int(target["step_index"]),
                    restored_weights=tuple(float(v) for v in json.loads(target["weights_json"])),
                    rolled_back_revisions=superseded_revs, frozen_batch_ids=tuple(frozen_ids), retracted_batch_ids=tuple(retracted_list),
                )
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def record_audit_event(
        self, event_type: str, revision: int, rule_version: str, batch_id: str, summary: dict[str, object], ts_ms: int = 0
    ) -> int:
        """Append a standalone diagnostic or quarantine event to the audit journal."""
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                cur = conn.execute(
                    "INSERT INTO audit_journal (event_type, revision, rule_version, batch_id, summary_json, created_at_ms) VALUES (?, ?, ?, ?, ?, ?)",
                    (event_type, revision, rule_version, batch_id, json.dumps(summary), ts_ms),
                )
                conn.execute("COMMIT")
                return int(cur.lastrowid)
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def is_batch_frozen(self, batch_id: str) -> bool:
        """Check whether a batch has been frozen or retracted after rollback."""
        with self._connect() as conn:
            row = conn.execute("SELECT status FROM batch_registry WHERE batch_id = ?", (batch_id,)).fetchone()
            return row is not None and str(row["status"]) in {"FROZEN_STALE", "RETRACTED"}

    # ------------------------------------------------------------------
    # Shadow trial candidate / evidence / takeover persistence
    # ------------------------------------------------------------------

    def install_trial_candidate(self, rule: BathRuleSpec, incumbent_version: str, ts_ms: int = 0) -> TrialCandidateRecord:
        """Register a candidate rule for shadow trials without activating it."""
        rule.validate()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                snap = self.get_snapshot()
                if rule.version_id == snap.rule_version:
                    raise LedgerValidationError("candidate rule must differ from the active rule version")
                # Only one candidate may hold the trial slot at a time.
                conn.execute(
                    "UPDATE trial_candidates SET status = 'SUPERSEDED' "
                    "WHERE status = 'TRIAL' AND candidate_version != ?",
                    (rule.version_id,),
                )
                conn.execute(
                    "INSERT INTO trial_candidates (candidate_version, incumbent_version, rule_json, status, created_at_ms) "
                    "VALUES (?, ?, ?, 'TRIAL', ?) "
                    "ON CONFLICT(candidate_version) DO UPDATE SET incumbent_version=excluded.incumbent_version, "
                    "rule_json=excluded.rule_json, status=excluded.status, created_at_ms=excluded.created_at_ms",
                    (rule.version_id, incumbent_version, json.dumps(asdict(rule)), ts_ms),
                )
                conn.execute(
                    "INSERT INTO trial_evidence (candidate_version, incumbent_version, batches_seen, rare_witnesses, "
                    "incumbent_risk_sum, shadow_risk_sum, incumbent_false_positives, shadow_false_positives, "
                    "last_batch_id, created_at_ms) "
                    "VALUES (?, ?, 0, 0, 0.0, 0.0, 0, 0, '', ?) "
                    "ON CONFLICT(candidate_version) DO UPDATE SET incumbent_version=excluded.incumbent_version, "
                    "batches_seen=0, rare_witnesses=0, incumbent_risk_sum=0.0, shadow_risk_sum=0.0, "
                    "incumbent_false_positives=0, shadow_false_positives=0, last_batch_id='', "
                    "created_at_ms=excluded.created_at_ms",
                    (rule.version_id, incumbent_version, ts_ms),
                )
                conn.execute(
                    "INSERT INTO audit_journal (event_type, revision, rule_version, batch_id, summary_json, created_at_ms) "
                    "VALUES ('TRIAL_INSTALL', ?, ?, '', ?, ?)",
                    (snap.revision, incumbent_version, json.dumps({"candidate": rule.version_id}), ts_ms),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        return TrialCandidateRecord(rule.version_id, incumbent_version, rule, "TRIAL", ts_ms)

    def active_trial_candidate(self) -> TrialCandidateRecord | None:
        """Return the installed trial candidate, if any."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM trial_candidates WHERE status = 'TRIAL' ORDER BY created_at_ms DESC, rowid DESC LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            return TrialCandidateRecord(
                candidate_version=str(row["candidate_version"]),
                incumbent_version=str(row["incumbent_version"]),
                rule=BathRuleSpec.from_mapping(dict(json.loads(row["rule_json"]))),
                status=str(row["status"]),
                created_at_ms=int(row["created_at_ms"]),
            )

    def record_trial_evidence(
        self,
        candidate_version: str,
        incumbent_rule_version: str,
        incumbent_revision: int,
        incumbent_risk: float,
        shadow_risk: float,
        is_rare: bool,
        batch_id: str,
        official_false_positive: bool,
        shadow_false_positive: bool,
        ts_ms: int = 0,
    ) -> TrialEvidence:
        """Accumulate one shadow trial observation into durable evidence."""
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT * FROM trial_evidence WHERE candidate_version = ?", (candidate_version,)
                ).fetchone()
                if row is None:
                    raise LedgerValidationError(f"candidate {candidate_version!r} has no trial evidence slot")
                if str(row["incumbent_version"]) != incumbent_rule_version:
                    raise LedgerConflictError(
                        f"candidate {candidate_version!r} is bound to incumbent "
                        f"{row['incumbent_version']!r}, not {incumbent_rule_version!r}"
                    )
                batches = int(row["batches_seen"]) + 1
                rare = int(row["rare_witnesses"]) + (1 if is_rare else 0)
                inc_fp = int(row["incumbent_false_positives"]) + (1 if official_false_positive else 0)
                shd_fp = int(row["shadow_false_positives"]) + (1 if shadow_false_positive else 0)
                inc_sum = float(row["incumbent_risk_sum"]) + float(incumbent_risk)
                shd_sum = float(row["shadow_risk_sum"]) + float(shadow_risk)
                conn.execute(
                    "UPDATE trial_evidence SET batches_seen = ?, rare_witnesses = ?, incumbent_risk_sum = ?, "
                    "shadow_risk_sum = ?, incumbent_false_positives = ?, shadow_false_positives = ?, "
                    "last_batch_id = ?, incumbent_version = ?, created_at_ms = ? WHERE candidate_version = ?",
                    (batches, rare, inc_sum, shd_sum, inc_fp, shd_fp, batch_id, incumbent_rule_version, ts_ms, candidate_version),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        return TrialEvidence(
            candidate_rule_version=candidate_version,
            incumbent_rule_version=incumbent_rule_version,
            incumbent_revision=incumbent_revision,
            batches_seen=batches,
            rare_witnesses=rare,
            incumbent_risk_sum=inc_sum,
            shadow_risk_sum=shd_sum,
            incumbent_false_positives=inc_fp,
            shadow_false_positives=shd_fp,
            last_batch_id=batch_id,
            created_at_ms=ts_ms,
        )

    def get_trial_evidence(self, candidate_version: str, incumbent_revision: int = 0) -> TrialEvidence | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM trial_evidence WHERE candidate_version = ?", (candidate_version,)
            ).fetchone()
            if row is None:
                return None
            return TrialEvidence(
                candidate_rule_version=str(row["candidate_version"]),
                incumbent_rule_version=str(row["incumbent_version"]),
                incumbent_revision=incumbent_revision,
                batches_seen=int(row["batches_seen"]),
                rare_witnesses=int(row["rare_witnesses"]),
                incumbent_risk_sum=float(row["incumbent_risk_sum"]),
                shadow_risk_sum=float(row["shadow_risk_sum"]),
                incumbent_false_positives=int(row["incumbent_false_positives"]),
                shadow_false_positives=int(row["shadow_false_positives"]),
                last_batch_id=str(row["last_batch_id"]),
                created_at_ms=int(row["created_at_ms"]),
            )

    def record_trial_outcome(self, outcome_summary: dict[str, object], ts_ms: int = 0) -> int:
        """Persist the latest per-batch shadow outcome for audit / inspection."""
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                cur = conn.execute(
                    "INSERT INTO trial_outcomes (batch_id, candidate_version, incumbent_version, official_action, "
                    "shadow_action, incumbent_risk, shadow_risk, is_rare, official_false_positive, "
                    "shadow_false_positive, valid_count, elapsed_ms, peak_memory_kib, created_at_ms) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        str(outcome_summary.get("batch_id", "")),
                        str(outcome_summary.get("candidate_rule_version", "")),
                        str(outcome_summary.get("incumbent_rule_version", "")),
                        str(outcome_summary.get("official_bath_action", "")),
                        str(outcome_summary.get("shadow_bath_action", "")),
                        float(outcome_summary.get("incumbent_risk_score", 0.0)),
                        float(outcome_summary.get("shadow_risk_score", 0.0)),
                        1 if outcome_summary.get("is_rare_condition") else 0,
                        1 if outcome_summary.get("official_false_positive") else 0,
                        1 if outcome_summary.get("shadow_false_positive") else 0,
                        int(outcome_summary.get("valid_count", 0)),
                        float(outcome_summary.get("elapsed_ms", 0.0)),
                        float(outcome_summary.get("peak_memory_kib", 0.0)),
                        ts_ms,
                    ),
                )
                conn.execute("COMMIT")
                return int(cur.lastrowid)
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def last_trial_outcome(self) -> dict[str, object] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM trial_outcomes ORDER BY seq DESC LIMIT 1"
            ).fetchone()
            return None if row is None else dict(row)

    def promote_trial_candidate(
        self,
        candidate_version: str,
        expected_revision: int | None = None,
        ts_ms: int = 0,
    ) -> LedgerSnapshot:
        """Atomically publish the candidate rule, preserve step state, and rebind evidence.

        Weight vectors and step index are carried over unchanged from the current
        active checkpoint, exactly like :meth:`publish_rule`. This method differs
        in that it also retires the candidate, and it fails closed if the active
        pointer moved since the evidence was gathered.
        """
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                cand = conn.execute(
                    "SELECT * FROM trial_candidates WHERE candidate_version = ?", (candidate_version,)
                ).fetchone()
                if cand is None:
                    raise LedgerValidationError(f"candidate {candidate_version!r} is not installed")
                ptr = conn.execute("SELECT current_revision, active_rule_version FROM active_pointer WHERE id = 1").fetchone()
                cur_rev = int(ptr["current_revision"])
                if expected_revision is not None and expected_revision != cur_rev:
                    raise LedgerConflictError(
                        f"expected revision {expected_revision}, active revision is {cur_rev}"
                    )
                rule = BathRuleSpec.from_mapping(dict(json.loads(cand["rule_json"])))
                rule.validate()
                ckpt = conn.execute(
                    "SELECT step_index, weights_json, quarantined_lanes_json FROM ledger_checkpoints WHERE revision = ?",
                    (cur_rev,),
                ).fetchone()
                self._upsert_rule_row(conn, rule)
                cur = conn.execute(
                    "INSERT INTO ledger_checkpoints (rule_version, step_index, weights_json, "
                    "quarantined_lanes_json, batch_id, idempotency_key, payload_digest, status, "
                    "parent_revision, created_at_ms) VALUES (?, ?, ?, ?, ?, ?, ?, 'ACTIVE', ?, ?)",
                    (
                        rule.version_id, int(ckpt["step_index"]), ckpt["weights_json"], ckpt["quarantined_lanes_json"],
                        f"trial-promote-{rule.version_id}-{cur_rev + 1}",
                        f"trial-promote:{rule.version_id}:{cur_rev}", f"trial-promote:{rule.version_id}",
                        cur_rev, ts_ms,
                    ),
                )
                new_rev = int(cur.lastrowid)
                conn.execute("UPDATE active_pointer SET current_revision = ?, active_rule_version = ? WHERE id = 1", (new_rev, rule.version_id))
                conn.execute(
                    "UPDATE trial_candidates SET status = 'PROMOTED', created_at_ms = ? WHERE candidate_version = ?",
                    (ts_ms, candidate_version),
                )
                conn.execute(
                    "INSERT INTO audit_journal (event_type, revision, rule_version, batch_id, summary_json, created_at_ms) "
                    "VALUES ('TRIAL_TAKEOVER', ?, ?, '', ?, ?)",
                    (new_rev, rule.version_id, json.dumps({"parent_revision": cur_rev, "previous_rule": str(ptr["active_rule_version"])}), ts_ms),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        return self.get_snapshot()

    def list_batches(self, limit: int = 50) -> list[dict[str, object]]:
        with self._connect() as conn:
            return [dict(r) for r in conn.execute("SELECT * FROM batch_registry ORDER BY committed_revision DESC LIMIT ?", (limit,)).fetchall()]

    def list_audit_events(self, limit: int = 50) -> list[AuditEntry]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM audit_journal ORDER BY seq DESC LIMIT ?", (limit,)).fetchall()
            return [
                AuditEntry(
                    seq=int(r["seq"]), event_type=str(r["event_type"]), revision=int(r["revision"]),
                    rule_version=str(r["rule_version"]), batch_id=str(r["batch_id"]),
                    summary=dict(json.loads(r["summary_json"])), created_at_ms=int(r["created_at_ms"]),
                )
                for r in rows
            ]
