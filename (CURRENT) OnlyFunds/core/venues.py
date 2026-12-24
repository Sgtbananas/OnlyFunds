"""Active trading / paper market-data venues, and the venues that are retired.

This is the single list of venues that new paper-trading, tuning or data-collection runs may use.

- **Selectable paper venues: NonKYC and Binance**, both read-only public market data (owner instructions, 2026-11-21 and
  2026-11-22). NonKYC stays the default. Exactly one is active in a process, and each has its own client, candle cache and
  paper ledger because the two markets trade at different prices. Neither has a key, account or order path. Research and
  tuning scripts stay refused through ``CORE_DATA_VENUE``, so they cannot silently move onto a live feed.
- **Retired: CoinEx.** Its spot trading ceased on 2026-09-29, and a CoinEx selection is always refused.
- **Fail-closed.** ``require_active`` either returns the venue that was asked for or raises
  ``VenueUnavailable`` with the reason. It never returns, suggests or switches to a different venue. A retired
  venue, an unknown name, an empty selection and an unreadable value are all refused.
- **Not affected:**
  - historical datasets (``data/historical/``), paper ledgers and frozen evidence, which stay readable;
  - the ``INTERVAL_SECONDS`` and ``MarketInfo`` definitions that frozen modules import from ``core.coinex_client``;
  - the frozen research data sources of the T50/RS3 shadow and the forward engine (Binance public data), which
    are research inputs, not trading venues (CF-15).

CoinEx was removed from every working path on 2026-11-21: ``core.core_data`` never creates its client. The pinned files
``core/coinex_client.py`` and ``config/config.yaml`` keep their bytes because frozen evidence fingerprints them.
"""
from __future__ import annotations

import json
import os
import tempfile
from typing import Any, Dict, Optional, Tuple

PAPER_VENUES: Tuple[str, ...] = ("nonkyc", "binance")
DEFAULT_PAPER_VENUE = "nonkyc"
VENUE_LABELS = {"nonkyc": "NonKYC", "binance": "Binance"}
_APP_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def selection_path(state_dir: Optional[str] = None) -> str:
    return os.path.join(state_dir or os.environ.get("OF2_STATE_DIR") or os.path.join(_APP_ROOT, "state"), "market_venue.json")


def saved_venue(state_dir: Optional[str] = None) -> str:
    """The saved selection, the default if none was saved, or ``unreadable`` (refused) if the file is damaged."""
    try:
        with open(selection_path(state_dir), encoding="utf-8") as f:
            value = normalise(json.load(f).get("venue"))
    except FileNotFoundError:
        return DEFAULT_PAPER_VENUE
    except (OSError, ValueError, AttributeError):
        return "unreadable"
    return value if value in PAPER_VENUES else "unreadable"


def venue_label(venue: Any) -> str:
    return VENUE_LABELS.get(venue, str(venue))


def _resolve() -> str:
    # The test suite sets OF2_PAPER_DATA_VENUE=coinex so that its fail-closed checks can never reach a network.
    return os.environ["OF2_PAPER_DATA_VENUE"] if "OF2_PAPER_DATA_VENUE" in os.environ else saved_venue()

RETIRED_VENUES: Dict[str, Dict[str, str]] = {
    "coinex": {
        "retired_on": "2026-11-07",
        "reason": ("CoinEx is retired from active venue options: CoinEx spot trading ceased on 2026-09-29 and "
                   "CoinEx is legacy only (design update 2026-11-05). Decision D-14 closed with NonKYC as read-only "
                   "paper data, but a CoinEx selection is never redirected: nothing switches to another exchange."),
    },
}

# Bulk research and tuning entry points stay tied to the retired venue, so they keep refusing.
CORE_DATA_VENUE = "coinex"

# Exit code used by command-line entry points that refuse because their venue is not active.
EXIT_VENUE_UNAVAILABLE = 4


class VenueUnavailable(RuntimeError):
    """The selected venue may not be used for new activity. ``status`` is RETIRED, UNKNOWN or NONE_SELECTED."""

    def __init__(self, venue: Optional[str], status: str, reason: str):
        self.venue, self.status, self.reason = venue, status, reason
        super().__init__(reason)


class VenueRetired(VenueUnavailable):
    pass


class VenueMismatch(VenueUnavailable):
    """A paper ledger belongs to the other venue, whose prices are different."""


def normalise(selection: Any) -> Optional[str]:
    """Lower-case, trimmed venue name; None for an empty or non-text selection."""
    if not isinstance(selection, str):
        return None
    name = selection.strip().lower()
    return name or None


PAPER_DATA_VENUE = _resolve()
ACTIVE_VENUES: Tuple[str, ...] = tuple(v for v in PAPER_VENUES if v == PAPER_DATA_VENUE)


def active_venues() -> Tuple[str, ...]:
    return tuple(ACTIVE_VENUES)


def _apply(venue: str) -> None:
    global PAPER_DATA_VENUE, ACTIVE_VENUES
    PAPER_DATA_VENUE = venue
    ACTIVE_VENUES = tuple(v for v in PAPER_VENUES if v == venue)


def _write_json(path: str, doc: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary = tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", dir=os.path.dirname(path), suffix=".tmp",
                                            delete=False)
    try:
        with temporary as f:
            json.dump(doc, f, indent=1)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary.name, path)
    finally:
        if os.path.exists(temporary.name):
            os.unlink(temporary.name)


def select_venue(selection: Any, state_dir: Optional[str] = None) -> str:
    """Save and apply a paper venue. It never substitutes another venue for a refused one."""
    name = normalise(selection)
    if name in RETIRED_VENUES:
        raise VenueRetired(name, "RETIRED", f"Refused: venue '{name}' is retired. {RETIRED_VENUES[name]['reason']}")
    if name not in PAPER_VENUES:
        raise VenueUnavailable(name, "UNKNOWN" if name else "NONE_SELECTED", f"Refused: choose one of {', '.join(PAPER_VENUES)}.")
    if "OF2_PAPER_DATA_VENUE" in os.environ:
        raise VenueUnavailable(name, "FIXED", "Refused: this process has its venue fixed by its environment.")
    _write_json(selection_path(state_dir), {"schema": 1, "venue": name, "mode": "paper"})
    _apply(name)
    return name


def sync_saved(state_dir: Optional[str] = None) -> bool:
    """Apply a selection saved by another window. True if it changed this process's venue."""
    if "OF2_PAPER_DATA_VENUE" in os.environ:
        return False
    name = saved_venue(state_dir)
    if name == PAPER_DATA_VENUE:
        return False
    _apply(name)
    return True


def paper_root(state_dir: str, venue: Optional[str] = None) -> str:
    """The state folder for this venue's paper ledgers. NonKYC keeps the original location."""
    selected = PAPER_DATA_VENUE if venue is None else venue
    return os.path.join(state_dir, "venues", "binance") if selected == "binance" else state_dir


def claim_ledger(folder: str, venue: Optional[str] = None) -> None:
    """Tie a paper ledger folder to the active venue, and refuse one that belongs to the other venue."""
    selected = PAPER_DATA_VENUE if venue is None else venue
    if selected not in PAPER_VENUES:
        return
    path = os.path.join(folder, "market_venue.json")
    try:
        with open(path, encoding="utf-8") as f:
            owner = normalise(json.load(f).get("venue"))
    except FileNotFoundError:
        _write_json(path, {"schema": 1, "venue": selected})
        return
    except (OSError, ValueError, AttributeError) as exc:
        raise VenueMismatch(selected, "MISMATCH", f"Refused: the venue record in {folder} is unreadable.") from exc
    if owner != selected:
        raise VenueMismatch(selected, "MISMATCH", f"Refused: the paper ledger in {folder} belongs to {venue_label(owner)}, "
                                                f"not {venue_label(selected)}.")


def venue_status(selection: Any) -> str:
    name = normalise(selection)
    if name is None:
        return "NONE_SELECTED"
    if name in RETIRED_VENUES:
        return "RETIRED"
    if name in ACTIVE_VENUES:
        return "ACTIVE"
    return "UNKNOWN"


def _no_active() -> str:
    return ("there is no active venue: CoinEx is retired and no substitute has been selected (decision D-14)"
            if not ACTIVE_VENUES else f"active venues: {', '.join(ACTIVE_VENUES)}")


def require_active(selection: Any, purpose: str = "") -> str:
    """Return the selected venue if it is active; otherwise raise ``VenueUnavailable`` with the reason."""
    name = normalise(selection)
    what = f" for {purpose}" if purpose else ""
    status = venue_status(selection)
    if status == "ACTIVE":
        return name
    if status == "RETIRED":
        raise VenueRetired(name, status, f"Refused{what}: venue '{name}' is retired. "
                                         f"{RETIRED_VENUES[name]['reason']}")
    if status == "NONE_SELECTED":
        raise VenueUnavailable(None, status, f"Refused{what}: no venue selected; {_no_active()}.")
    raise VenueUnavailable(name, status, f"Refused{what}: '{name}' is not an active venue; {_no_active()}.")


def refusal_line(exc: VenueUnavailable) -> str:
    return f"VENUE UNAVAILABLE ({exc.status}): {exc.reason}"
