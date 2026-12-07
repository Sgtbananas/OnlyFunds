"""Hard safety ceilings and the global entry hold. No setting, profile, command-line flag or UI value can change them.

``MAX_OPEN_POSITIONS_CEILING`` is the frozen, validated value of ``risk.max_open_positions`` in
``config/config.yaml`` (the risk profiles override only risk per trade, maximum position and maximum exposure, never
this). ``tests/test_s1a_safety.py`` checks that the two stay equal. ``PaperTrader`` enforces it on every entry path,
whatever ``RiskLimits.max_open_positions`` says; the frozen ``RiskManager`` itself has no upper bound.

The global entry hold is a file next to the kill-switch file (``ENTRY_HOLD.json``), so it covers every paper account
that shares that kill switch, including accounts created after the hold was set, in every process. It is written by
``core.safety_halt.clear_kill_switch`` before the kill switch is removed, and removed only by
``core.safety_halt.release_entry_hold`` after every check passes. Fail-closed: if the file exists but cannot be read
or is not a valid record, the hold counts as active.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional

MAX_OPEN_POSITIONS_CEILING = 3

ENTRY_HOLD_FILE = "ENTRY_HOLD.json"


def entry_hold_path(kill_switch_file: str) -> Optional[str]:
    """Path of the global entry hold for accounts sharing ``kill_switch_file`` (None when there is no kill switch)."""
    if not kill_switch_file:
        return None
    return os.path.join(os.path.dirname(os.path.abspath(kill_switch_file)), ENTRY_HOLD_FILE)


def global_entry_hold(kill_switch_file: str) -> Optional[Dict[str, Any]]:
    """The active global entry hold, or None. Any file at the hold path that cannot be read as a JSON object still
    counts as an active hold (fail-closed)."""
    path = entry_hold_path(kill_switch_file)
    if not path or not os.path.lexists(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as exc:
        return {"reason": f"global entry-hold record unreadable ({type(exc).__name__}); treated as active"}
    if not isinstance(data, dict):
        return {"reason": "global entry-hold record is not a valid record; treated as active"}
    return data
