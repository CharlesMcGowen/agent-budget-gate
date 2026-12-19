"""Atomic SQLite WAL admission control and token-budget reservations for multi-agent LLM runs."""

from __future__ import annotations

from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import sqlite3
import time
from typing import Any, Iterator
import uuid

BLOCKED_RAW_KINDS = {"raw_transcript", "full_history", "log_da"}
DEFAULT_ALLOWED_HANDOFF_KINDS = ("handoff", "summary", "artifact")


class BudgetGateError(ValueError):
    """Raised on invalid configuration or settlement parameters."""


def canonical_json_bytes(value: Any) -> bytes:
    """Serialize arbitrary JSON-compatible data deterministically (RFC 8785 style key sorting)."""
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise BudgetGateError(f"task_inputs must be finite JSON-serializable data: {exc}") from exc


def compute_task_sha256(run_id: str, task_type: str, task_inputs: Any) -> str:
    """Return a deterministic SHA-256 digest identifying a unit of agent work within a run."""
    payload = {
        "run_id": run_id,
        "task_type": task_type,
        "task_inputs": task_inputs,
    }
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


@dataclass(frozen=True)
class HandoffPolicy:
    """Bounds what context a parent agent is allowed to pass when spawning a child worker."""

    max_handoff_chars: int = 3_200
    allowed_kinds: tuple[str, ...] = DEFAULT_ALLOWED_HANDOFF_KINDS

    def __post_init__(self) -> None:
        if self.max_handoff_chars <= 0:
            raise BudgetGateError("max_handoff_chars must be > 0")

    def validate(self, handoff: str, handoff_kind: str) -> tuple[bool, str]:
        kind = (handoff_kind or "").strip().lower()
        if kind in BLOCKED_RAW_KINDS:
            return False, f"raw_transcript_blocked:{kind}"
        allowed = {k.lower() for k in self.allowed_kinds}
        if kind not in allowed:
            return False, f"handoff_kind_not_allowed:{kind}"
        chars = len(handoff or "")
        if chars > self.max_handoff_chars:
            return False, f"handoff_too_large:{chars}>{self.max_handoff_chars}"
        return True, "ok"


@dataclass(frozen=True)
class AdmissionDecision:
    allowed: bool
    reason: str
    run_id: str
    worker_id: str
    task_sha256: str
    reservation_id: str | None = None
    handoff: str | None = None
    handoff_chars: int = 0
    reserved_tokens: int = 0
    remaining_run_tokens: int = 0
    is_duplicate: bool = False
    existing_reservation_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SettlementResult:
    ok: bool
    reason: str
    reservation_id: str
    status: str
    actual_tokens: int = 0
    remaining_run_tokens: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class GuardTicket:
    """Context-manager handle returned by `BudgetGate.guard(...)`."""

    def __init__(self, gate: BudgetGate, decision: AdmissionDecision) -> None:
        self._gate = gate
        self.decision = decision
        self._recorded_tokens: int | None = None
        self._recorded_outcome: str = "completed"
        self.settlement: SettlementResult | None = None

    @property
    def allowed(self) -> bool:
        return self.decision.allowed

    @property
    def reason(self) -> str:
        return self.decision.reason

    @property
    def reservation_id(self) -> str | None:
        return self.decision.reservation_id

    @property
    def handoff(self) -> str | None:
        return self.decision.handoff

    def record_usage(self, actual_tokens: int, *, outcome: str = "completed") -> None:
        """Record actual token spend to be settled automatically when exiting the `with` block."""
        if not self.decision.allowed:
            raise BudgetGateError("Cannot record token usage on a denied admission ticket")
        if type(actual_tokens) is not int or actual_tokens < 0:
            raise BudgetGateError("actual_tokens must be a non-negative integer")
        self._recorded_tokens = actual_tokens
        self._recorded_outcome = outcome


class BudgetGate:
    """Process-safe SQLite WAL pre-spawn admission gate for multi-agent LLM workflows."""

    def __init__(
        self,
        db_path: Path | str,
        *,
        run_cap_tokens: int = 500_000,
        per_worker_cap_tokens: int = 150_000,
        max_parallel_read_only: int = 1,
        max_handoff_chars: int = 3_200,
        allowed_handoff_kinds: tuple[str, ...] = DEFAULT_ALLOWED_HANDOFF_KINDS,
        lease_ttl_seconds: float = 900.0,
    ) -> None:
        if type(run_cap_tokens) is not int or run_cap_tokens <= 0:
            raise BudgetGateError("run_cap_tokens must be a positive integer")
        if type(per_worker_cap_tokens) is not int or per_worker_cap_tokens <= 0:
            raise BudgetGateError("per_worker_cap_tokens must be a positive integer")
        if type(max_parallel_read_only) is not int or max_parallel_read_only < 0:
            raise BudgetGateError("max_parallel_read_only must be >= 0")
        if lease_ttl_seconds <= 0:
            raise BudgetGateError("lease_ttl_seconds must be > 0")

        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.run_cap_tokens = run_cap_tokens
        self.per_worker_cap_tokens = per_worker_cap_tokens
        self.max_parallel_read_only = max_parallel_read_only
        self.handoff_policy = HandoffPolicy(
            max_handoff_chars=max_handoff_chars,
            allowed_kinds=allowed_handoff_kinds,
        )
        self.lease_ttl_seconds = float(lease_ttl_seconds)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, isolation_level=None)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=30000")
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS budget_reservations (
                        reservation_id TEXT PRIMARY KEY,
                        run_id TEXT NOT NULL,
                        worker_id TEXT NOT NULL,
                        task_type TEXT NOT NULL,
                        task_sha256 TEXT NOT NULL,
                        read_only INTEGER NOT NULL DEFAULT 0,
                        handoff_chars INTEGER NOT NULL,
                        estimated_tokens INTEGER NOT NULL,
                        actual_tokens INTEGER,
                        status TEXT NOT NULL CHECK(status IN ('reserved', 'settled', 'released', 'expired')),
                        outcome TEXT,
                        created_at REAL NOT NULL,
                        expires_at REAL NOT NULL,
                        settled_at REAL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_budget_run_status
                    ON budget_reservations(run_id, status)
                    """
                )
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_budget_run_task
                    ON budget_reservations(run_id, task_sha256, status)
                    """
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def _expire_stale_leases(self, conn: sqlite3.Connection, run_id: str, now: float) -> int:
        cur = conn.execute(
            """
            UPDATE budget_reservations
            SET status = 'expired', actual_tokens = 0, outcome = 'lease_expired', settled_at = ?
            WHERE run_id = ? AND status = 'reserved' AND expires_at <= ?
            """,
            (now, run_id, now),
        )
        return cur.rowcount

    def _run_totals(self, conn: sqlite3.Connection, run_id: str) -> tuple[int, int, int, int]:
        row = conn.execute(
            """
            SELECT
                COALESCE(SUM(CASE WHEN status = 'reserved' THEN estimated_tokens ELSE 0 END), 0) AS in_flight,
                COALESCE(SUM(CASE WHEN status = 'settled' THEN COALESCE(actual_tokens, estimated_tokens) ELSE 0 END), 0) AS spent,
                COALESCE(SUM(CASE WHEN status = 'reserved' AND read_only = 1 THEN 1 ELSE 0 END), 0) AS active_ro
            FROM budget_reservations
            WHERE run_id = ?
            """,
            (run_id,),
        ).fetchone()
        in_flight = int(row["in_flight"]) if row else 0
        spent = int(row["spent"]) if row else 0
        active_ro = int(row["active_ro"]) if row else 0
        return in_flight + spent, in_flight, spent, active_ro

    def admit(
        self,
        *,
        run_id: str,
        worker_id: str,
        task_type: str,
        task_inputs: Any = None,
        handoff: str = "",
        handoff_kind: str = "handoff",
        estimated_tokens: int = 50_000,
        read_only: bool = False,
        ttl_seconds: float | None = None,
        _now: float | None = None,
    ) -> AdmissionDecision:
        """Atomically check handoff bounds, task uniqueness, read-only cap, and token budget."""
        if not run_id or not worker_id or not task_type:
            raise BudgetGateError("run_id, worker_id, and task_type must be non-empty strings")

        handoff_chars = len(handoff or "")
        task_sha = compute_task_sha256(run_id, task_type, task_inputs)

        if type(estimated_tokens) is not int or estimated_tokens <= 0:
            return AdmissionDecision(
                allowed=False,
                reason="invalid_estimated_tokens",
                run_id=run_id,
                worker_id=worker_id,
                task_sha256=task_sha,
                handoff_chars=handoff_chars,
            )

        # 1. Context firewall check
        ok_handoff, handoff_reason = self.handoff_policy.validate(handoff, handoff_kind)
        if not ok_handoff:
            return AdmissionDecision(
                allowed=False,
                reason=handoff_reason,
                run_id=run_id,
                worker_id=worker_id,
                task_sha256=task_sha,
                handoff_chars=handoff_chars,
            )

        # 2. Per-worker token cap check
        if estimated_tokens > self.per_worker_cap_tokens:
            return AdmissionDecision(
                allowed=False,
                reason=f"per_worker_cap_exceeded:{estimated_tokens}>{self.per_worker_cap_tokens}",
                run_id=run_id,
                worker_id=worker_id,
                task_sha256=task_sha,
                handoff_chars=handoff_chars,
            )

        now = float(_now) if _now is not None else time.time()
        lease_ttl = float(ttl_seconds) if ttl_seconds is not None else self.lease_ttl_seconds
        if lease_ttl <= 0:
            raise BudgetGateError("ttl_seconds must be > 0")

        reservation_id = f"res_{uuid.uuid4().hex[:16]}"

        # 3 & 4. Single atomic SQLite WAL transaction for lease expiry, dedup, read-only cap, and budget
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                self._expire_stale_leases(conn, run_id, now)
                committed, _, _, active_ro = self._run_totals(conn, run_id)
                remaining = max(0, self.run_cap_tokens - committed)

                # Canonical task deduplication (active in-flight or already completed)
                dup = conn.execute(
                    """
                    SELECT reservation_id, status
                    FROM budget_reservations
                    WHERE run_id = ? AND task_sha256 = ? AND status IN ('reserved', 'settled')
                    LIMIT 1
                    """,
                    (run_id, task_sha),
                ).fetchone()
                if dup is not None:
                    conn.execute("COMMIT")
                    return AdmissionDecision(
                        allowed=False,
                        reason=f"duplicate_task:{dup['status']}",
                        run_id=run_id,
                        worker_id=worker_id,
                        task_sha256=task_sha,
                        handoff_chars=handoff_chars,
                        remaining_run_tokens=remaining,
                        is_duplicate=True,
                        existing_reservation_id=str(dup["reservation_id"]),
                    )

                # Read-only fanout cap
                if read_only and active_ro >= self.max_parallel_read_only:
                    conn.execute("COMMIT")
                    return AdmissionDecision(
                        allowed=False,
                        reason=f"read_only_fanout_cap_reached:{active_ro}>={self.max_parallel_read_only}",
                        run_id=run_id,
                        worker_id=worker_id,
                        task_sha256=task_sha,
                        handoff_chars=handoff_chars,
                        remaining_run_tokens=remaining,
                    )

                # Total run budget check
                if committed + estimated_tokens > self.run_cap_tokens:
                    conn.execute("COMMIT")
                    return AdmissionDecision(
                        allowed=False,
                        reason=f"run_token_cap_exceeded:{committed + estimated_tokens}>{self.run_cap_tokens}",
                        run_id=run_id,
                        worker_id=worker_id,
                        task_sha256=task_sha,
                        handoff_chars=handoff_chars,
                        remaining_run_tokens=remaining,
                    )

                conn.execute(
                    """
                    INSERT INTO budget_reservations (
                        reservation_id, run_id, worker_id, task_type, task_sha256,
                        read_only, handoff_chars, estimated_tokens, status,
                        created_at, expires_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'reserved', ?, ?)
                    """,
                    (
                        reservation_id,
                        run_id,
                        worker_id,
                        task_type,
                        task_sha,
                        1 if read_only else 0,
                        handoff_chars,
                        estimated_tokens,
                        now,
                        now + lease_ttl,
                    ),
                )
                conn.execute("COMMIT")
                remaining_after = max(0, self.run_cap_tokens - (committed + estimated_tokens))
            except Exception:
                conn.execute("ROLLBACK")
                raise

        return AdmissionDecision(
            allowed=True,
            reason="admitted",
            run_id=run_id,
            worker_id=worker_id,
            task_sha256=task_sha,
            reservation_id=reservation_id,
            handoff=handoff,
            handoff_chars=handoff_chars,
            reserved_tokens=estimated_tokens,
            remaining_run_tokens=remaining_after,
            is_duplicate=False,
        )

    def settle(
        self,
        reservation_id: str,
        *,
        actual_tokens: int,
        outcome: str = "completed",
    ) -> SettlementResult:
        """Reconcile actual token usage for an active reservation and return unused headroom."""
        if type(actual_tokens) is not int or actual_tokens < 0:
            raise BudgetGateError("actual_tokens must be a non-negative integer")

        now = time.time()
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT run_id, status FROM budget_reservations WHERE reservation_id = ?",
                    (reservation_id,),
                ).fetchone()
                if row is None:
                    conn.execute("ROLLBACK")
                    return SettlementResult(
                        ok=False,
                        reason="reservation_not_found",
                        reservation_id=reservation_id,
                        status="unknown",
                    )

                run_id = str(row["run_id"])
                cur_status = str(row["status"])
                if cur_status != "reserved":
                    committed, _, _, _ = self._run_totals(conn, run_id)
                    conn.execute("ROLLBACK")
                    return SettlementResult(
                        ok=False,
                        reason=f"already_{cur_status}",
                        reservation_id=reservation_id,
                        status=cur_status,
                        remaining_run_tokens=max(0, self.run_cap_tokens - committed),
                    )

                new_status = (
                    "released"
                    if (actual_tokens == 0 and outcome in {"cancelled", "failed", "released"})
                    else "settled"
                )
                conn.execute(
                    """
                    UPDATE budget_reservations
                    SET status = ?, actual_tokens = ?, outcome = ?, settled_at = ?
                    WHERE reservation_id = ?
                    """,
                    (new_status, actual_tokens, outcome, now, reservation_id),
                )
                committed, _, _, _ = self._run_totals(conn, run_id)
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

        return SettlementResult(
            ok=True,
            reason=new_status,
            reservation_id=reservation_id,
            status=new_status,
            actual_tokens=actual_tokens,
            remaining_run_tokens=max(0, self.run_cap_tokens - committed),
        )

    def release(self, reservation_id: str, *, reason: str = "cancelled") -> SettlementResult:
        """Release an unused reservation so its tokens and task slot return to the pool."""
        return self.settle(reservation_id, actual_tokens=0, outcome="released" if reason == "released" else "cancelled")

    def status(self, run_id: str, *, _now: float | None = None) -> dict[str, Any]:
        """Return live budget usage, active read-only workers, and reservation counts for `run_id`."""
        now = float(_now) if _now is not None else time.time()
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                self._expire_stale_leases(conn, run_id, now)
                committed, in_flight, spent, active_ro = self._run_totals(conn, run_id)
                rows = conn.execute(
                    """
                    SELECT status, COUNT(*) AS cnt
                    FROM budget_reservations
                    WHERE run_id = ?
                    GROUP BY status
                    """,
                    (run_id,),
                ).fetchall()
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

        counts = {str(r["status"]): int(r["cnt"]) for r in rows}
        return {
            "run_id": run_id,
            "run_cap_tokens": self.run_cap_tokens,
            "per_worker_cap_tokens": self.per_worker_cap_tokens,
            "committed_tokens": committed,
            "reserved_in_flight_tokens": in_flight,
            "settled_spent_tokens": spent,
            "remaining_run_tokens": max(0, self.run_cap_tokens - committed),
            "active_read_only": active_ro,
            "max_parallel_read_only": self.max_parallel_read_only,
            "max_handoff_chars": self.handoff_policy.max_handoff_chars,
            "reservation_counts": counts,
        }

    @contextmanager
    def guard(
        self,
        *,
        run_id: str,
        worker_id: str,
        task_type: str,
        task_inputs: Any = None,
        handoff: str = "",
        handoff_kind: str = "handoff",
        estimated_tokens: int = 50_000,
        read_only: bool = False,
        ttl_seconds: float | None = None,
    ) -> Iterator[GuardTicket]:
        """Context manager that reserves budget on entry and settles or releases automatically on exit."""
        decision = self.admit(
            run_id=run_id,
            worker_id=worker_id,
            task_type=task_type,
            task_inputs=task_inputs,
            handoff=handoff,
            handoff_kind=handoff_kind,
            estimated_tokens=estimated_tokens,
            read_only=read_only,
            ttl_seconds=ttl_seconds,
        )
        ticket = GuardTicket(self, decision)
        try:
            yield ticket
        except Exception:
            if decision.allowed and decision.reservation_id is not None:
                ticket.settlement = self.settle(
                    decision.reservation_id,
                    actual_tokens=ticket._recorded_tokens or 0,
                    outcome="failed",
                )
            raise
        else:
            if decision.allowed and decision.reservation_id is not None:
                if ticket._recorded_tokens is not None:
                    ticket.settlement = self.settle(
                        decision.reservation_id,
                        actual_tokens=ticket._recorded_tokens,
                        outcome=ticket._recorded_outcome,
                    )
                else:
                    ticket.settlement = self.release(decision.reservation_id, reason="cancelled")
