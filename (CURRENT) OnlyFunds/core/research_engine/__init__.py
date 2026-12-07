"""Offline research engine (RL0: orchestrator skeleton).

RL0 provides only the machinery that later research jobs will run on:
- a persistent, hash-chained job store with idempotent job ids (``jobs``);
- one runner at a time (an OS instance lock) and atomic claims (a short store lock);
- leases with expiry, restart recovery and bounded retries;
- per-cycle budgets (``budgets``), a pause flag and a fail-closed integrity halt (``orchestrator``);
- an offline command line (``cli``) and a cycle report stub (``report``).

The only job kind is ``NOOP``. Nothing here reads market data, trains a model, evaluates a strategy or promotes
anything. The package imports nothing from the trading, execution, safety, capital or exchange code, and opens no
network connection; ``tests/test_research_orchestrator.py`` enforces both.
"""
