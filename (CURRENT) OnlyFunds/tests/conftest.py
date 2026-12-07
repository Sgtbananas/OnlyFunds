"""Test-wide isolation.

The Streamlit app writes its log to ``OF2_LOG_DIR`` (default ``logs/``). Tests point it at a temporary
folder before anything imports the app, so test fixtures (forced reconciliation failures, drill kill
switches) never reach the real application log, ``logs/onlyfunds.log``.
"""
import os
import tempfile

# Tests run with no active venue, so nothing can reach NonKYC. tests/test_nonkyc_client.py checks the real setting.
os.environ["OF2_PAPER_DATA_VENUE"] = "coinex"

if not os.environ.get("OF2_LOG_DIR"):
    os.environ["OF2_LOG_DIR"] = tempfile.mkdtemp(prefix="of2_test_logs_")
