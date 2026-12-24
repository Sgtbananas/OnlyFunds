"""Test-wide isolation.

The Streamlit app writes its log to ``OF2_LOG_DIR`` (default ``logs/``). Tests point it at a temporary
folder before anything imports the app, so test fixtures (forced reconciliation failures, drill kill
switches) never reach the real application log, ``logs/onlyfunds.log``.
"""
import os
import tempfile

# Tests run with no active venue, so nothing can reach NonKYC. tests/test_nonkyc_client.py checks the real setting.
os.environ["OF2_PAPER_DATA_VENUE"] = "coinex"

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _hand_set_sync_counts_as_verified(monkeypatch):
    """Older tests say "treat the fake clock as synced" by assigning ``client._synced_at``. The client itself never accepts
    that as evidence; only here, and only for a client that recorded neither a success nor a failure, is it taken at its word."""
    from core import live_data as L
    cls = L.BinancePublicClient
    real = cls._clock_status_at

    def status(self, local_ms, monotonic_s, now_ms):
        out = real(self, local_ms, monotonic_s, now_ms)
        if out["reasons"] == ["sync_time_set_without_a_sync"] and not getattr(self, "strict_clock", False):
            out.update(state="verified", verified=True, reasons=[])
        return out
    monkeypatch.setattr(cls, "_clock_status_at", status)


# Forcing every small file to the disk only matters in a power cut, which no test simulates; it was about a quarter of
# the paper-access setup (8,457 calls, 93 s; 23 Dec 2026). Subprocesses the tests start still do it.
def _no_fsync(fd):
    os.fstat(fd if isinstance(fd, int) else fd.fileno())         # a closed or invalid file still raises


os.fsync = _no_fsync

if not os.environ.get("OF2_LOG_DIR"):
    os.environ["OF2_LOG_DIR"] = tempfile.mkdtemp(prefix="of2_test_logs_")
