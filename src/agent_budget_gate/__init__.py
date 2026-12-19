"""Zero-dependency SQLite WAL admission gate and token-budget brake for multi-agent LLM loops."""

from .gate import (
    AdmissionDecision,
    BudgetGate,
    BudgetGateError,
    GuardTicket,
    HandoffPolicy,
    SettlementResult,
    compute_task_sha256,
)

__version__ = "0.1.0"

__all__ = [
    "AdmissionDecision",
    "BudgetGate",
    "BudgetGateError",
    "GuardTicket",
    "HandoffPolicy",
    "SettlementResult",
    "__version__",
    "compute_task_sha256",
]
