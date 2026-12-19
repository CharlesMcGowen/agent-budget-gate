"""Unit and concurrency tests for agent-budget-gate (zero third-party dependencies)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

PKG_SRC = Path(__file__).resolve().parents[1] / "src"
if str(PKG_SRC) not in sys.path:
    sys.path.insert(0, str(PKG_SRC))

from agent_budget_gate import BudgetGate  # noqa: E402
from agent_budget_gate.cli import main as cli_main  # noqa: E402


class BudgetGateTests(unittest.TestCase):
    def test_context_firewall_blocks_raw_transcripts_and_oversized_handoffs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            gate = BudgetGate(Path(tmp) / "budget.sqlite3", max_handoff_chars=200)

            d_raw = gate.admit(
                run_id="run-1",
                worker_id="w-1",
                task_type="review",
                handoff="full parent history",
                handoff_kind="raw_transcript",
                estimated_tokens=10_000,
            )
            self.assertFalse(d_raw.allowed)
            self.assertIn("raw_transcript_blocked", d_raw.reason)

            d_big = gate.admit(
                run_id="run-1",
                worker_id="w-1",
                task_type="review",
                handoff="x" * 201,
                handoff_kind="handoff",
                estimated_tokens=10_000,
            )
            self.assertFalse(d_big.allowed)
            self.assertIn("handoff_too_large:201>200", d_big.reason)
            self.assertEqual(gate.status("run-1")["committed_tokens"], 0)

    def test_budget_reservation_and_settlement_reclaims_unused_tokens(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            gate = BudgetGate(
                Path(tmp) / "budget.sqlite3",
                run_cap_tokens=100_000,
                per_worker_cap_tokens=60_000,
            )

            # Over per-worker cap
            d_over_worker = gate.admit(
                run_id="run-1",
                worker_id="w-1",
                task_type="patch",
                task_inputs={"file": "a.py"},
                handoff="Fix bug in a.py",
                estimated_tokens=70_000,
            )
            self.assertFalse(d_over_worker.allowed)
            self.assertIn("per_worker_cap_exceeded", d_over_worker.reason)

            # Reserve 60k -> 40k remaining
            d1 = gate.admit(
                run_id="run-1",
                worker_id="w-1",
                task_type="patch",
                task_inputs={"file": "a.py"},
                handoff="Fix bug in a.py",
                estimated_tokens=60_000,
            )
            self.assertTrue(d1.allowed)
            self.assertEqual(d1.remaining_run_tokens, 40_000)

            # Second 50k request fails while 60k is reserved
            d2_blocked = gate.admit(
                run_id="run-1",
                worker_id="w-2",
                task_type="patch",
                task_inputs={"file": "b.py"},
                handoff="Fix bug in b.py",
                estimated_tokens=50_000,
            )
            self.assertFalse(d2_blocked.allowed)
            self.assertIn("run_token_cap_exceeded", d2_blocked.reason)

            # Settle w-1 at 25k actual spend -> frees 35k back to pool (75k remaining)
            settled = gate.settle(d1.reservation_id or "", actual_tokens=25_000)
            self.assertTrue(settled.ok)
            self.assertEqual(settled.remaining_run_tokens, 75_000)

            # Now w-2's 50k reservation succeeds (25k remaining)
            d2_ok = gate.admit(
                run_id="run-1",
                worker_id="w-2",
                task_type="patch",
                task_inputs={"file": "b.py"},
                handoff="Fix bug in b.py",
                estimated_tokens=50_000,
            )
            self.assertTrue(d2_ok.allowed)
            self.assertEqual(d2_ok.remaining_run_tokens, 25_000)

    def test_canonical_dedup_and_retry_after_release(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            gate = BudgetGate(Path(tmp) / "budget.sqlite3")

            d1 = gate.admit(
                run_id="run-1",
                worker_id="w-1",
                task_type="analyze",
                task_inputs={"b": 2, "a": [1, 3]},
                handoff="Analyze module",
                estimated_tokens=20_000,
            )
            self.assertTrue(d1.allowed)

            # Identical logical inputs with different dict key order are deduplicated
            d_dup = gate.admit(
                run_id="run-1",
                worker_id="w-2",
                task_type="analyze",
                task_inputs={"a": [1, 3], "b": 2},
                handoff="Analyze module again",
                estimated_tokens=20_000,
            )
            self.assertFalse(d_dup.allowed)
            self.assertTrue(d_dup.is_duplicate)
            self.assertEqual(d_dup.existing_reservation_id, d1.reservation_id)

            # If w-1 fails/releases with 0 tokens, a retry is allowed
            gate.release(d1.reservation_id or "")
            d_retry = gate.admit(
                run_id="run-1",
                worker_id="w-3",
                task_type="analyze",
                task_inputs={"a": [1, 3], "b": 2},
                handoff="Retry module analysis",
                estimated_tokens=20_000,
            )
            self.assertTrue(d_retry.allowed)

    def test_read_only_concurrency_cap_and_lease_expiration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            gate = BudgetGate(Path(tmp) / "budget.sqlite3", max_parallel_read_only=1)

            d1 = gate.admit(
                run_id="run-ro",
                worker_id="ro-1",
                task_type="status_check",
                task_inputs={"part": 1},
                handoff="Check logs",
                estimated_tokens=15_000,
                read_only=True,
                ttl_seconds=10.0,
                _now=1000.0,
            )
            self.assertTrue(d1.allowed)

            # Second concurrent read-only spawn is blocked at t=1005
            d2 = gate.admit(
                run_id="run-ro",
                worker_id="ro-2",
                task_type="status_check",
                task_inputs={"part": 2},
                handoff="Check metrics",
                estimated_tokens=15_000,
                read_only=True,
                _now=1005.0,
            )
            self.assertFalse(d2.allowed)
            self.assertIn("read_only_fanout_cap_reached", d2.reason)

            # At t=1015, ro-1's lease has expired, freeing both the read-only slot and budget
            d3 = gate.admit(
                run_id="run-ro",
                worker_id="ro-2",
                task_type="status_check",
                task_inputs={"part": 2},
                handoff="Check metrics",
                estimated_tokens=15_000,
                read_only=True,
                _now=1015.0,
            )
            self.assertTrue(d3.allowed)
            st = gate.status("run-ro", _now=1015.0)
            self.assertEqual(st["committed_tokens"], 15_000)
            self.assertEqual(st["reservation_counts"].get("expired"), 1)

    def test_guard_context_manager_settles_and_auto_releases_on_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            gate = BudgetGate(Path(tmp) / "budget.sqlite3", run_cap_tokens=100_000)

            with gate.guard(
                run_id="ctx-run",
                worker_id="w-ok",
                task_type="summarize",
                task_inputs={"doc": 1},
                handoff="Summarize doc 1",
                estimated_tokens=40_000,
            ) as ticket:
                self.assertTrue(ticket.allowed)
                ticket.record_usage(12_500)

            self.assertEqual(gate.status("ctx-run")["settled_spent_tokens"], 12_500)

            # Exception inside guard automatically releases the 40k reservation
            with self.assertRaises(RuntimeError):
                with gate.guard(
                    run_id="ctx-run",
                    worker_id="w-crash",
                    task_type="summarize",
                    task_inputs={"doc": 2},
                    handoff="Summarize doc 2",
                    estimated_tokens=40_000,
                ) as crash_ticket:
                    self.assertTrue(crash_ticket.allowed)
                    raise RuntimeError("API timeout")

            st = gate.status("ctx-run")
            self.assertEqual(st["reserved_in_flight_tokens"], 0)
            self.assertEqual(st["committed_tokens"], 12_500)

    def test_concurrent_threads_never_overspend_run_cap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "race.sqlite3"
            gate = BudgetGate(db, run_cap_tokens=100_000, per_worker_cap_tokens=100_000)

            def _worker(i: int) -> bool:
                local_gate = BudgetGate(db, run_cap_tokens=100_000, per_worker_cap_tokens=100_000)
                dec = local_gate.admit(
                    run_id="race-run",
                    worker_id=f"w-{i}",
                    task_type="chunk",
                    task_inputs={"idx": i},
                    handoff=f"Process chunk {i}",
                    estimated_tokens=25_000,
                )
                return dec.allowed

            with ThreadPoolExecutor(max_workers=10) as pool:
                results = list(pool.map(_worker, range(10)))

            self.assertEqual(sum(1 for ok in results if ok), 4)
            self.assertEqual(gate.status("race-run")["committed_tokens"], 100_000)

    def test_cli_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "cli.sqlite3")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = cli_main(
                    [
                        "--db", db,
                        "--run-cap", "100000",
                        "admit",
                        "--run-id", "cli-1",
                        "--worker-id", "w-1",
                        "--task-type", "audit",
                        "--inputs-json", '{"target":"app.py"}',
                        "--handoff", "Audit app.py",
                        "--estimated-tokens", "30000",
                    ]
                )
            self.assertEqual(code, 0)
            dec = json.loads(out.getvalue())
            self.assertTrue(dec["allowed"])

            out2 = io.StringIO()
            with contextlib.redirect_stdout(out2):
                code2 = cli_main(
                    [
                        "--db", db,
                        "--run-cap", "100000",
                        "settle",
                        "--reservation-id", dec["reservation_id"],
                        "--actual-tokens", "18000",
                    ]
                )
            self.assertEqual(code2, 0)
            settled = json.loads(out2.getvalue())
            self.assertEqual(settled["remaining_run_tokens"], 82_000)


if __name__ == "__main__":
    unittest.main()
