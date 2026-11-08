"""Active trading / paper market-data venues, and the venues that are retired.

This is the single list of venues that new paper-trading, tuning or data-collection runs may use.

- **Active venues: none.** CoinEx was the only venue wired in (``core.core_data`` and ``core.coinex_client``).
  CoinEx spot trading ceased on 2026-09-29, and the 2026-11-05 design update made CoinEx legacy only. No
  replacement has been chosen (decision D-14), and this module deliberately adds none.
- **Fail-closed.** ``require_active`` either returns the venue that was asked for or raises
  ``VenueUnavailable`` with the reason. It never returns, suggests or switches to a different venue. A retired
  venue, an unknown name, an empty selection and an unreadable value are all refused.
- **Not affected:**
  - historical datasets (``data/historical/``), paper ledgers and frozen evidence, which stay readable;
  - the ``INTERVAL_SECONDS`` and ``MarketInfo`` definitions that frozen modules import from ``core.coinex_client``;
  - the frozen research data sources of the T50/RS3 shadow and the forward engine (Binance public data), which
    are research inputs, not trading venues (CF-15).

Paths that still use CoinEx because changing them needs a separate approval are listed in the CoinEx retirement
report (``main.py``, ``core/paper_trader.py``, ``tests/test_app.py``, ``core/core_data.py``, ``config/config.yaml``,
``core/coinex_client.py``).
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

ACTIVE_VENUES: Tuple[str, ...] = ()

RETIRED_VENUES: Dict[str, Dict[str, str]] = {
    "coinex": {
        "retired_on": "2026-11-07",
        "reason": ("CoinEx is retired from active venue options: CoinEx spot trading ceased on 2026-09-29 and "
                   "CoinEx is legacy only (design update 2026-11-05). No substitute venue has been selected "
                   "(decision D-14), so nothing switches to another exchange."),
    },
}

# The venue behind core.core_data's live candles, tickers and market list (CoinExClient).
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


def normalise(selection: Any) -> Optional[str]:
    """Lower-case, trimmed venue name; None for an empty or non-text selection."""
    if not isinstance(selection, str):
        return None
    name = selection.strip().lower()
    return name or None


def active_venues() -> Tuple[str, ...]:
    return tuple(ACTIVE_VENUES)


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
