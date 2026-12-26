# agent-budget-gate

Stop multi-agent LLM loops from blowing through your API token budget, re-sending multi-megabyte conversation transcripts, or running duplicate parallel tasks—using a **zero-dependency** Python `sqlite3` WAL admission gate.

## What problem it solves

Multi-agent loops rarely run away because of a single prompt; they compound across three predictable orchestration bugs:

1. **Transcript forking:** Spawning sub-agents with the parent's entire raw chat history (`6–10 MB` re-sent on every tool turn).
2. **Uncoordinated parallel spend:** Multiple sub-agents firing paid API calls concurrently before checking how much total budget is already in flight.
3. **Duplicate work & read-only bursts:** Parallel workers auditing the exact same file or fanning out across several frontier calls for read-only checks.

`agent-budget-gate` puts a single process-safe SQLite WAL (`BEGIN IMMEDIATE`) gate in front of sub-agent spawns with **zero external dependencies** (pure Python 3.10+ standard library):

- **Handoff size firewall:** Blocks raw transcript dumps and rejects handoffs over `max_handoff_chars` (default `3,200` chars).
- **Atomic token reservations:** Reserves `estimated_tokens` against both `per_worker_cap_tokens` and `run_cap_tokens` *before* an LLM call starts and reconciles `actual_tokens` on completion. Reservations have a time limit and can expire even if the worker is still running.
- **Canonical SHA-256 task deduplication:** Hashes `(run_id, task_type, canonical_inputs)` and rejects duplicate in-flight or completed tasks without spending tokens (while allowing retries if an earlier attempt failed and released its reservation).
- **Read-only concurrency cap:** Caps concurrent `read_only=True` workers per run (default `1`).

## Installation

```bash
git clone https://github.com/CharlesMcGowen/agent-budget-gate.git
cd agent-budget-gate
python -m pip install .
```

## Quickstart (Python)

### Context-manager API (recommended)

`gate.guard(...)` reserves budget before the LLM call and settles recorded usage on exit. If an exception escapes without nonzero usage recorded, it releases the reservation as a zero-usage failure. When a call may have incurred an unknown charge, track it separately and reconcile it before reusing that capacity:

```python
from agent_budget_gate import BudgetGate

gate = BudgetGate(
    "budgets.sqlite3",
    run_cap_tokens=500_000,
    per_worker_cap_tokens=150_000,
    max_parallel_read_only=1,
    max_handoff_chars=3_200,
)

with gate.guard(
    run_id="pr-review-42",
    worker_id="reviewer-1",
    task_type="review_diff",
    task_inputs={"file": "src/auth.py"},
    handoff="Review src/auth.py for session-handling bugs and return concise findings.",
    estimated_tokens=40_000,
    read_only=True,
) as ticket:
    if ticket.allowed:
        # Start the sub-agent in a FRESH thread with ONLY ticket.handoff
        response = run_subagent(prompt=ticket.handoff)
        ticket.record_usage(response.usage.total_tokens)
    else:
        print(f"Spawn blocked: {ticket.reason}")
```

### Explicit `admit` / `settle` / `release` API

For asynchronous queues or multi-process workers where admission and settlement happen in different processes:

```python
decision = gate.admit(
    run_id="migration-run-7",
    worker_id="worker-2",
    task_type="update_module",
    task_inputs={"module": "billing/invoices.py"},
    handoff="Migrate billing/invoices.py to the v2 client and run unit tests.",
    estimated_tokens=80_000,
)

if decision.allowed:
    try:
        actual_tokens = execute_worker(decision.handoff)
    except Exception:
        # Reconcile any billable usage before releasing the reservation.
        # A later gate operation can expire it when its lease ends.
        raise
    else:
        gate.settle(decision.reservation_id, actual_tokens=actual_tokens)
```

Use `release()` only when the reservation is known to have incurred no usage. A token estimate is not a provider-enforced limit. Bound requests and reconcile retries, failures, and provider usage separately. SQLite WAL is intended for cooperating processes on the same host.

## Quickstart (CLI)

Works directly from shell scripts, agent pre-tool hooks, or non-Python orchestrators (exits with status `0` when admitted and `2` when denied by policy/budget):

```bash
# 1. Request admission and reserve 40,000 tokens
agent-budget-gate --db budgets.sqlite3 --run-cap 500000 admit \
  --run-id "pr-review-42" \
  --worker-id "worker-1" \
  --task-type "review_diff" \
  --inputs-json '{"file":"src/auth.py"}' \
  --handoff "Review src/auth.py and summarize defects." \
  --estimated-tokens 40000 \
  --read-only

# 2. Settle actual token usage when the worker finishes
agent-budget-gate --db budgets.sqlite3 settle \
  --reservation-id res_0123456789abcdef \
  --actual-tokens 18420

# 3. Check live committed, in-flight, and remaining budget for a run
agent-budget-gate --db budgets.sqlite3 status --run-id "pr-review-42"
```

## Running tests

```bash
python -m unittest discover -s tests -v
```

## Background

Extracted from the admission-control design described in [Stopping a 53M-Token Agent Runaway: Context Firewalls and Pre-Spawn Admission Control](https://charlesmcgowen.github.io/blog/context-firewalls-and-pre-spawn-admission-control/).

For a runnable concurrency experiment and an interactive demonstration, see [How to Share a Token Budget Between Parallel AI Agents in Python](https://charlesmcgowen.github.io/blog/parallel-ai-agent-token-budget-python/).

## License

MIT
