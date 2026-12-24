"""Installed with the model-loader batch (14 Dec backlog install, Antigravity BL14-MODEL minors).
1. core.ml_filter.load_bundle accepts only the int MODEL_VERSION: a bool, float, text, array, other number or a missing
   version is a different version (warned naming it, returns None), never a crash and never a load.
2. core.model_integrity.load_snapshot opens the model file once; a file swapped in after that read is never loaded.
Offline; synthetic bundles only (no fitted model)."""
import builtins
import logging
import os

import joblib
import numpy as np
import pytest

from core import ml_filter, model_integrity


def saved(tmp_path, version, name="model.joblib", absent=False):
    path = str(tmp_path / name)
    report = {} if absent else {"version": version}
    joblib.dump({"report": report, "model": None, "features": []}, path)
    model_integrity.record(path)
    return path


def test_the_current_version_loads(tmp_path):
    bundle = ml_filter.load_bundle(saved(tmp_path, ml_filter.MODEL_VERSION))
    assert bundle["report"]["version"] == ml_filter.MODEL_VERSION and type(bundle["report"]["version"]) is int


@pytest.mark.parametrize("version,absent", [(True, False), (float(ml_filter.MODEL_VERSION), False),
                                            (str(ml_filter.MODEL_VERSION), False),
                                            (np.array([ml_filter.MODEL_VERSION] * 2), False),
                                            (ml_filter.MODEL_VERSION + 1, False), (None, True)],
                         ids=["bool", "float", "text", "array", "newer", "missing"])
def test_any_other_version_is_ignored_and_named(tmp_path, caplog, version, absent):
    path = saved(tmp_path, version, absent=absent)
    with caplog.at_level(logging.WARNING, logger=ml_filter.__name__):
        assert ml_filter.load_bundle(path) is None
    warned = [r.getMessage() for r in caplog.records if "incompatible version" in r.getMessage()]
    assert len(warned) == 1 and path in warned[0]
    assert ("'<absent>'" in warned[0]) if absent else (f"expected {ml_filter.MODEL_VERSION!r}" in warned[0])


@pytest.mark.parametrize("new_fingerprint", [True, False], ids=["file_and_fingerprint_swapped", "file_only_swapped"])
def test_the_model_file_is_opened_once_and_a_later_swap_is_never_loaded(tmp_path, monkeypatch, new_fingerprint):
    good = saved(tmp_path, ml_filter.MODEL_VERSION)
    other = saved(tmp_path, ml_filter.MODEL_VERSION + 1, name="other.joblib")
    opened, swapping = [], []
    real_open = builtins.open

    def counting_open(file, mode="r", *a, **k):
        f = real_open(file, mode, *a, **k)
        if not swapping and os.path.normcase(os.path.abspath(str(file))) == os.path.normcase(os.path.abspath(good)) \
                and "b" in mode:
            opened.append(mode)
            if len(opened) == 1:        # after the one read: swap in another fingerprinted model at the same path
                data = f.read()
                f.close()
                swapping.append(True)       # the test's own writes and fingerprinting are not the loader's opens
                with real_open(other, "rb") as src, real_open(good + ".swap", "wb") as dst:
                    dst.write(src.read())
                os.replace(good + ".swap", good)
                if new_fingerprint:
                    model_integrity.record(good)
                swapping.clear()
                import io
                return io.BytesIO(data)
        return f

    import hashlib
    with real_open(good, "rb") as f:
        checked = hashlib.sha256(f.read()).hexdigest()
    monkeypatch.setattr(builtins, "open", counting_open)
    if new_fingerprint:     # the recorded fingerprint now names the other file: the checked bytes no longer match it
        with pytest.raises(model_integrity.ModelRefused, match="fingerprint mismatch"):
            model_integrity.load_snapshot(good)
    else:                   # the bytes that were checked are the bytes loaded, never the file now at the path
        snap = model_integrity.load_snapshot(good)
        assert snap.status == "loaded" and snap.sha256 == checked
        assert snap.model["report"]["version"] == ml_filter.MODEL_VERSION
    assert opened == ["rb"]
