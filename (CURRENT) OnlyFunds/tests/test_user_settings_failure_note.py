"""The pair-selection save failure note is plain English for the user; path and exception go to the log."""
import logging
import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from utils import user_settings  # noqa: E402


def _path(tmp_path):
    return user_settings.settings_path(str(tmp_path / "state"))


def test_permission_error_note_hides_path_and_is_logged(tmp_path, caplog):
    p = _path(tmp_path)
    exc = PermissionError(13, "Permission denied", p + ".tmp")
    with caplog.at_level(logging.WARNING, logger=user_settings.__name__):
        note = user_settings.save_failure_note(p, exc)
    assert note == user_settings.SAVE_FAILED_NOTE
    assert "this session" in note
    for leaked in (p, str(tmp_path), "PermissionError", "Permission denied", "Errno"):
        assert leaked not in note
    logged = caplog.text
    assert p in logged and "PermissionError" in logged and "Permission denied" in logged


def test_value_error_note_shows_validation_reason(tmp_path, caplog):
    p = _path(tmp_path)
    with pytest.raises(ValueError) as info:
        user_settings.save(p, {"pairs": ["btcusdt"]})
    with caplog.at_level(logging.WARNING, logger=user_settings.__name__):
        note = user_settings.save_failure_note(p, info.value)
    assert "upper-case symbol such as BTCUSDT" in note
    assert p not in note and "ValueError" not in note
    assert "ValueError" in caplog.text and p in caplog.text


def test_value_error_reason_ending_in_a_full_stop_is_not_doubled(tmp_path):
    note = user_settings.save_failure_note(_path(tmp_path), ValueError("choose at least one pair."))
    assert note == "Your pair selection could not be saved: choose at least one pair."


def test_value_error_mentioning_a_path_gets_the_plain_note(tmp_path, caplog):
    bad = str(tmp_path / "other.json")
    with pytest.raises(ValueError) as info:
        user_settings.save(bad, {"pairs": ["BTCUSDT"]})
    with caplog.at_level(logging.WARNING, logger=user_settings.__name__):
        note = user_settings.save_failure_note(bad, info.value)
    assert note == user_settings.SAVE_FAILED_NOTE
    assert bad in caplog.text


def test_unexpected_exception_gets_plain_note_and_is_logged(tmp_path, caplog):
    p = _path(tmp_path)
    with caplog.at_level(logging.WARNING, logger=user_settings.__name__):
        note = user_settings.save_failure_note(p, RuntimeError("read-back did not match the 2 pair(s) just saved"))
    assert note == user_settings.SAVE_FAILED_NOTE
    assert "RuntimeError" not in note and "read-back" not in note
    assert "RuntimeError" in caplog.text and "read-back did not match" in caplog.text and p in caplog.text


def test_real_disk_failure_note_is_plain(tmp_path, caplog):
    p = _path(tmp_path)
    os.makedirs(p)   # a directory where the file should be: os.replace fails with an OSError
    with pytest.raises(OSError) as info:
        user_settings.save(p, {"pairs": ["BTCUSDT"]})
    with caplog.at_level(logging.WARNING, logger=user_settings.__name__):
        note = user_settings.save_failure_note(p, info.value)
    assert note == user_settings.SAVE_FAILED_NOTE
    assert p in caplog.text


@pytest.mark.parametrize("bad", [None, "disk full", 13])
def test_non_exception_input_raises_type_error_naming_function(tmp_path, bad):
    with pytest.raises(TypeError, match="save_failure_note"):
        user_settings.save_failure_note(_path(tmp_path), bad)


def test_main_uses_the_plain_note_not_raw_exception_text():
    here = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "main.py"))
    with open(here, encoding="utf-8") as f:
        src = f.read()
    assert 'f"Pair selection not saved: {exc}"' not in src
    assert src.count("user_settings.save_failure_note(USER_SETTINGS_PATH") == 2
