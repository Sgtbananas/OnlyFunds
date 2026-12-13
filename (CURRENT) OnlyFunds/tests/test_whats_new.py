"""core.whats_new: git log reading for the app's What's new panel."""
import os
import subprocess
from datetime import datetime, timezone

import pytest

from core import whats_new as wn

APP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
US = wn.FIELD_SEP


def _fake_run(stdout=b"", stderr=b"", returncode=0, exc=None, calls=None):
    def run(cmd, **kw):
        if calls is not None:
            calls.append((cmd, kw))
        if exc is not None:
            raise exc
        return subprocess.CompletedProcess(cmd, returncode, stdout, stderr)
    return run


def test_normal_output_newest_first_in_local_time(monkeypatch):
    out = (f"2026-12-13T14:55:25+11:00{US}Newest change\n"
           f"2026-12-07T12:17:39+00:00{US}Older change\n").encode()
    calls = []
    monkeypatch.setattr(wn.subprocess, "run", _fake_run(stdout=out, calls=calls))
    commits = wn.recent_commits("/repo", limit=10, timeout=3)
    assert [c.subject for c in commits] == ["Newest change", "Older change"]
    expected = datetime(2026, 12, 13, 3, 55, 25, tzinfo=timezone.utc).astimezone()
    assert commits[0].when == expected
    assert commits[0].when.utcoffset() == expected.utcoffset()
    assert commits[0].label() == f"{expected:%Y-%m-%d %H:%M}  Newest change"
    cmd, kw = calls[0]
    assert cmd[:3] == ["git", "log", "-10"] and kw["timeout"] == 3 and kw["cwd"] == "/repo"


@pytest.mark.parametrize("line, cause", [
    ("no separator here", "expected 2 fields"),
    (f"2026-12-13T14:55:25+11:00{US}a{US}b", "expected 2 fields, got 3"),
    (f"yesterday{US}subject", "bad timestamp"),
    (f"2026-12-13T14:55:25{US}subject", "no timezone"),
    (f"2026-12-13T14:55:25+11:00{US}   ", "empty subject"),
])
def test_malformed_output_raises_naming_cause(monkeypatch, line, cause):
    monkeypatch.setattr(wn.subprocess, "run", _fake_run(stdout=(line + "\n").encode()))
    with pytest.raises(wn.WhatsNewError) as ei:
        wn.recent_commits("/repo")
    msg = str(ei.value)
    assert cause in msg and "recent_commits" in msg and "/repo" in msg and "line 1" in msg


def test_non_utf8_output_raises(monkeypatch):
    monkeypatch.setattr(wn.subprocess, "run", _fake_run(stdout=b"\xff\xfe bad"))
    with pytest.raises(wn.WhatsNewError, match="non-UTF-8"):
        wn.recent_commits("/repo")


def test_git_timeout_raises(monkeypatch):
    monkeypatch.setattr(wn.subprocess, "run",
                        _fake_run(exc=subprocess.TimeoutExpired(["git"], 2.5)))
    with pytest.raises(wn.WhatsNewError, match=r"timed out after 2.5s"):
        wn.recent_commits("/repo", timeout=2.5)


def test_git_missing_raises(monkeypatch):
    monkeypatch.setattr(wn.subprocess, "run",
                        _fake_run(exc=FileNotFoundError(2, "No such file", "git")))
    with pytest.raises(wn.WhatsNewError, match="git is not installed or not on PATH"):
        wn.recent_commits("/repo")


def test_other_os_error_raises(monkeypatch):
    monkeypatch.setattr(wn.subprocess, "run", _fake_run(exc=PermissionError("denied")))
    with pytest.raises(wn.WhatsNewError, match="could not run git: denied"):
        wn.recent_commits("/repo")


def test_non_zero_exit_raises_with_git_message(monkeypatch):
    monkeypatch.setattr(wn.subprocess, "run", _fake_run(
        returncode=128, stderr=b"fatal: not a git repository (or any of the parent directories): .git\n"))
    with pytest.raises(wn.WhatsNewError, match="git log exited 128: fatal: not a git repository"):
        wn.recent_commits("/repo")


def test_empty_history_raises(monkeypatch):
    monkeypatch.setattr(wn.subprocess, "run", _fake_run(
        returncode=128, stderr=b"fatal: your current branch 'main' does not have any commits yet\n"))
    with pytest.raises(wn.WhatsNewError, match="no commits yet"):
        wn.recent_commits("/repo")
    monkeypatch.setattr(wn.subprocess, "run", _fake_run(stdout=b"\n"))
    with pytest.raises(wn.WhatsNewError, match="returned no commits"):
        wn.recent_commits("/repo")


@pytest.mark.parametrize("limit", [0, -1, "10", 2.5])
def test_bad_limit_rejected(limit):
    with pytest.raises(wn.WhatsNewError, match="limit must be a positive integer"):
        wn.recent_commits("/repo", limit=limit)


def test_real_repository_reads_commits():
    """The app folder sits in a git repository (owner repo or PM worktree)."""
    try:
        commits = wn.recent_commits(APP_ROOT, limit=3, timeout=15)
    except wn.WhatsNewError as exc:
        if "not installed" in str(exc) or "not a git repository" in str(exc):
            pytest.skip(f"no git checkout available here: {exc}")
        raise
    assert 1 <= len(commits) <= 3
    assert all(c.subject and c.when.tzinfo is not None for c in commits)


# ------------------------------------------------------------- app panel (headless Streamlit)
from tests.test_app import app_env, run_app  # noqa: E402,F401  (fixture reused from the UI test)


def _panel(at):
    exps = [e for e in at.expander if e.label == "What's new"]
    assert len(exps) == 1, [e.label for e in at.expander]
    return exps[0]


def test_app_panel_lists_commits_newest_first(app_env, monkeypatch):
    import streamlit as st
    st.cache_data.clear()
    fake = [wn.Commit(datetime(2026, 12, 13, 14, 0, tzinfo=timezone.utc).astimezone(), "Newest *change*"),
            wn.Commit(datetime(2026, 12, 1, 9, 30, tzinfo=timezone.utc).astimezone(), "Older change")]
    monkeypatch.setattr(wn, "recent_commits", lambda *a, **k: fake)
    at = run_app()
    text = " ".join(m.value for m in _panel(at).markdown)
    assert text.index("Newest \\*change\\*") < text.index("Older change")
    assert f"{fake[0].when:%Y-%m-%d %H:%M}" in text
    assert not any("What's new could not be shown" in w.value for w in at.warning)


def test_app_panel_warns_when_git_fails(app_env, monkeypatch):
    import streamlit as st
    st.cache_data.clear()

    def boom(*a, **k):
        raise wn.WhatsNewError("whats_new.recent_commits(repo_dir='x'): git log timed out after 5s")
    monkeypatch.setattr(wn, "recent_commits", boom)
    at = run_app()
    warnings = [w.value for w in _panel(at).warning]
    assert any("What's new could not be shown" in w and "timed out after 5s" in w for w in warnings)
