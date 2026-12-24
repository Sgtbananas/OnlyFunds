"""User preferences kept apart from the frozen configuration.

``config/config.yaml`` is frozen: the T50/RS3 shadow refuses to run if it changes. The app never writes it.
Preferences a user may save live in ``<state>/user_settings.json`` (git-ignored), and only these allow-listed keys are
accepted:

- ``pairs``: the selected trading pairs;
- ``ui_mode``: ``"simple"`` or ``"advanced"``.

Risk limits, profiles, strategies, candle intervals and exit rules are not preferences and can never be saved here:
an unknown key is refused when saving and ignored when loading.
"""
from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

FILE_NAME = "user_settings.json"
UI_MODES = ("simple", "advanced")
MAX_PAIRS = 200
_PAIR = re.compile(r"^[A-Z0-9]{2,30}$")
ALLOWED_KEYS = ("pairs", "ui_mode")


def settings_path(state_dir: str) -> str:
    return os.path.join(state_dir, FILE_NAME)


def value_problem(key: str, value: Any) -> Optional[str]:
    """Why ``value`` is not acceptable for ``key``, or None if it is."""
    if key == "pairs":
        if not isinstance(value, list) or not value:
            return "pairs must be a non-empty list"
        if len(value) > MAX_PAIRS:
            return f"at most {MAX_PAIRS} pairs"
        if not all(isinstance(p, str) and _PAIR.match(p) for p in value):
            return "each pair must be an upper-case symbol such as BTCUSDT"
        if len(set(value)) != len(value):
            return "pairs must not repeat"
        return None
    if key == "ui_mode":
        return None if value in UI_MODES else f"ui_mode must be one of {UI_MODES}"
    return f"{key!r} is not a user preference (allowed: {', '.join(ALLOWED_KEYS)})"


def _check_path(path: str) -> None:
    if os.path.basename(path) != FILE_NAME:
        raise ValueError(f"user settings must be saved to a file named {FILE_NAME}, not {path!r}")
    if os.path.basename(os.path.dirname(os.path.abspath(path))).lower() == "config":
        raise ValueError("user settings are never written into the config folder")


def load(path: str) -> Dict[str, Any]:
    """Valid allow-listed preferences from ``path``. Never raises: a missing, unreadable or invalid file gives {}, and
    unknown or invalid keys are ignored with a warning."""
    if not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as exc:
        logger.warning("user settings unreadable (%s); ignored", exc)
        return {}
    if not isinstance(data, dict):
        logger.warning("user settings file is not an object; ignored")
        return {}
    out = {}
    for key, value in data.items():
        problem = value_problem(key, value)
        if problem is None:
            out[key] = value
        else:
            logger.warning("user setting %r ignored: %s", key, problem)
    return out


SAVE_FAILED_NOTE = ("Your pair selection could not be saved. Your pairs still apply for this session; "
                    "details were written to the log.")


def save_failure_note(path: str, exc: BaseException) -> str:
    """Plain-English note for a failed ``save`` of the pair selection, for showing to the user.

    The full diagnostics (settings path, exception type and message) are logged at WARNING; the note itself never
    contains a file path or exception class. A ``ValueError`` from validation shows its reason, because that is
    about what the user chose; anything else (a disk or permission problem, a read-back mismatch) gets
    ``SAVE_FAILED_NOTE``."""
    if not isinstance(exc, BaseException):
        raise TypeError(f"user_settings.save_failure_note: exc must be an exception, got {type(exc).__name__} "
                        f"({exc!r}) for path {path!r}")
    logger.warning("user_settings.save failed for '%s': %s: %s", path, type(exc).__name__, exc)
    reason = str(exc).strip().rstrip(".")
    if isinstance(exc, ValueError) and reason and not _mentions_path(reason, path):
        return f"Your pair selection could not be saved: {reason}."
    return SAVE_FAILED_NOTE


def _mentions_path(text: str, path: str) -> bool:
    if not isinstance(path, str) or not path:
        return False
    names = {path, os.path.abspath(path), os.path.dirname(os.path.abspath(path))}
    return any(n and n in text for n in names) or "\\" in text or "/" in text


def save(path: str, updates: Dict[str, Any]) -> Dict[str, Any]:
    """Merge ``updates`` into the saved preferences and write them atomically. Returns what was written.

    Raises ValueError for any key that is not allow-listed or any invalid value; nothing is written in that case."""
    _check_path(path)
    if not isinstance(updates, dict) or not updates:
        raise ValueError("nothing to save")
    for key, value in updates.items():
        problem = value_problem(key, value)
        if problem is not None:
            raise ValueError(problem)
    data = load(path)
    data.update(updates)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return data
