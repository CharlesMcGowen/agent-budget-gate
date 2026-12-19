"""Command-line interface for agent-budget-gate."""

from __future__ import annotations

import argparse
import json
import sys

from .gate import BudgetGate, BudgetGateError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-budget-gate",
        description=(
            "Atomic SQLite WAL token-budget reservation, handoff size firewall, "
            "read-only concurrency cap, and SHA-256 task deduplication for multi-agent runs."
        ),
    )
    parser.add_argument(
        "--db",
        default="agent_budget_gate.sqlite3",
        help="Path to SQLite WAL database (default: agent_budget_gate.sqlite3)",
    )
    parser.add_argument("--run-cap", type=int, default=500_000, help="Total token cap per run_id")
    parser.add_argument("--worker-cap", type=int, default=150_000, help="Token cap per spawned worker")
    parser.add_argument(
        "--max-read-only",
        type=int,
        default=1,
        help="Maximum concurrent read-only workers per run_id",
    )
    parser.add_argument(
        "--max-handoff-chars",
        type=int,
        default=3_200,
        help="Maximum allowed handoff length in characters",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    # admit
    p_adm = sub.add_parser("admit", help="Check policy and atomically reserve tokens before spawning an agent")
    p_adm.add_argument("--run-id", required=True, help="Shared identifier for the multi-agent run")
    p_adm.add_argument("--worker-id", required=True, help="Identifier of the worker being spawned")
    p_adm.add_argument("--task-type", required=True, help="Task category (e.g. 'review_file', 'run_tests')")
    p_adm.add_argument("--inputs-json", default="{}", help="JSON string describing task inputs for deduplication")
    p_adm.add_argument("--handoff", default="", help="Bounded handoff prompt passed to the child worker")
    p_adm.add_argument(
        "--handoff-kind",
        default="handoff",
        help="Handoff payload type: handoff, summary, artifact (blocks raw_transcript)",
    )
    p_adm.add_argument("--estimated-tokens", type=int, default=50_000, help="Tokens to reserve up front")
    p_adm.add_argument("--read-only", action="store_true", help="Mark worker as read-only for fanout capping")

    # settle
    p_set = sub.add_parser("settle", help="Reconcile actual token spend after a worker finishes")
    p_set.add_argument("--reservation-id", required=True, help="Reservation ID returned by admit")
    p_set.add_argument("--actual-tokens", type=int, required=True, help="Actual tokens consumed (>= 0)")
    p_set.add_argument("--outcome", default="completed", help="Outcome label (default: completed)")

    # release
    p_rel = sub.add_parser("release", help="Release an unused reservation when a spawn is cancelled or fails")
    p_rel.add_argument("--reservation-id", required=True, help="Reservation ID returned by admit")

    # status
    p_sta = sub.add_parser("status", help="Inspect committed, in-flight, and remaining token budget for a run")
    p_sta.add_argument("--run-id", required=True, help="Run ID to inspect")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        gate = BudgetGate(
            args.db,
            run_cap_tokens=args.run_cap,
            per_worker_cap_tokens=args.worker_cap,
            max_parallel_read_only=args.max_read_only,
            max_handoff_chars=args.max_handoff_chars,
        )

        if args.command == "admit":
            try:
                task_inputs = json.loads(args.inputs_json)
            except json.JSONDecodeError as exc:
                raise BudgetGateError(f"Invalid --inputs-json: {exc}") from exc

            decision = gate.admit(
                run_id=args.run_id,
                worker_id=args.worker_id,
                task_type=args.task_type,
                task_inputs=task_inputs,
                handoff=args.handoff,
                handoff_kind=args.handoff_kind,
                estimated_tokens=args.estimated_tokens,
                read_only=args.read_only,
            )
            print(json.dumps(decision.to_dict(), indent=2))
            return 0 if decision.allowed else 2

        if args.command == "settle":
            res = gate.settle(
                args.reservation_id,
                actual_tokens=args.actual_tokens,
                outcome=args.outcome,
            )
            print(json.dumps(res.to_dict(), indent=2))
            return 0 if res.ok else 1

        if args.command == "release":
            res = gate.release(args.reservation_id)
            print(json.dumps(res.to_dict(), indent=2))
            return 0 if res.ok else 1

        if args.command == "status":
            print(json.dumps(gate.status(args.run_id), indent=2))
            return 0

    except (BudgetGateError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
