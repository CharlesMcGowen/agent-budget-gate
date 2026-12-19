"""Allow running as `python -m agent_budget_gate`."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
