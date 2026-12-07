"""research/model_card_load.py and the saved-model loop of research/review_reproduce.py. Synthetic models only.

The loop is cut out of review_reproduce.py with ast and executed with stand-ins, because that script runs its whole
study when it is imported. In a private pack, OF2_APP points at the app (for ml_lab); installed, it is not needed.
"""
import ast
import hashlib
import json
import os
import sys
import types

import joblib
import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
RESEARCH = os.path.join(os.path.dirname(HERE), "research")
APP = os.environ.get("OF2_APP") or os.path.dirname(HERE)
for p in (APP, os.path.join(APP, "research"), RESEARCH):
    sys.path.insert(0, p)
import ml_lab as L  # noqa: E402
import model_card_load as MC  # noqa: E402

YEARS = (2021, 2022, 2023, 2024)
KIND, TARGET = L.MODEL_SPECS["M2"]


class Evil:
    """Unpickling this creates the folder ``marker`` (a harmless stand-in for running code)."""
    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return os.mkdir, (self.marker,)


def write_card(app, card, year, name="M2"):
    card = {k: v for k, v in card.items() if k != "card_sha256"}
    card["card_sha256"] = hashlib.sha256(json.dumps(card, sort_keys=True).encode()).hexdigest()
    d = os.path.join(app, "docs", "research", "ml_models")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, f"{name}_{year}.json"), "w", encoding="utf-8") as f:
        json.dump(card, f, indent=1)


def read_card(app, year):
    with open(os.path.join(app, "docs", "research", "ml_models", f"M2_{year}.json"), encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def fitted():
    rng = np.random.default_rng(3)
    X = pd.DataFrame(rng.normal(size=(600, len(L.FEATURES))), columns=L.FEATURES)
    y = pd.Series((X[L.FEATURES[0]] > 0).astype(float))
    model, n = L.fit(KIND, X, y)
    return model, n, X


@pytest.fixture
def app(tmp_path, fitted, monkeypatch):
    """A small app folder with four models and the cards that the real ``ml_lab.model_card`` writes for them."""
    root = str(tmp_path / "app")
    monkeypatch.setattr(L, "ROOT", root)
    os.makedirs(os.path.join(root, "state", "ml", "models"))
    for y in YEARS:
        path = model_path(root, y)
        joblib.dump(fitted[0], path)
        write_card(root, L.model_card("M2", y, KIND, TARGET, L.FEATURES, ("2019-07-19", f"{y}-01-01 minus 5d"),
                                      fitted[1], {"BTCUSDT": "0" * 64}, path), y)
    return root


def model_path(root, year):
    return os.path.join(root, "state", "ml", "models", f"M2_{year}.pkl")


def load(root, year=2021, **kw):
    a = {"name": "M2", "kind": KIND, "target": TARGET, "features": L.FEATURES, **kw}
    return MC.load_carded_model(root, a["name"], year, a["kind"], a["target"], a["features"])


def refuses(root, match, year=2021, **kw):
    with pytest.raises(MC.ModelCardError, match=match):
        load(root, year, **kw)


# ---------------------------------------------------------------- loader
def test_normal_model_loads_and_predicts_the_same(app, fitted):
    model, _, X = fitted
    for y in YEARS:
        np.testing.assert_array_equal(load(app, y).predict_proba(X.to_numpy(float)),
                                      model.predict_proba(X.to_numpy(float)))


def test_compressed_model_loads(app, fitted):
    joblib.dump(fitted[0], model_path(app, 2021), compress=3)
    card = read_card(app, 2021)
    with open(model_path(app, 2021), "rb") as f:
        card["model_sha256"] = hashlib.sha256(f.read()).hexdigest()
    write_card(app, card, 2021)
    assert load(app).predict_proba(fitted[2].to_numpy(float)).shape == (600, 2)


def test_replaced_model_is_refused_before_it_can_run_code(app, tmp_path):
    marker = str(tmp_path / "ran")
    joblib.dump(Evil(marker), model_path(app, 2021))
    refuses(app, "has sha256 .* not loaded")
    assert not os.path.exists(marker)


def test_one_extra_byte_or_truncation_is_refused(app):
    with open(model_path(app, 2021), "ab") as f:
        f.write(b"x")
    refuses(app, "has sha256")
    with open(model_path(app, 2022), "r+b") as f:
        f.truncate(10)
    refuses(app, "has sha256", 2022)


def test_another_years_model_is_refused(app, fitted):
    other, _ = L.fit(KIND, fitted[2], pd.Series((fitted[2][L.FEATURES[1]] > 0).astype(float)))
    joblib.dump(other, model_path(app, 2021))
    refuses(app, "has sha256")


def test_missing_model_or_card_is_refused(app):
    os.remove(model_path(app, 2021))
    refuses(app, "cannot read model file .*M2_2021.pkl: FileNotFoundError")
    os.remove(os.path.join(app, "docs", "research", "ml_models", "M2_2022.json"))
    refuses(app, "cannot read model card .*M2_2022.json", 2022)


@pytest.mark.parametrize("text, match", [
    (b"", "not valid JSON"), (b"{", "not valid JSON"), (b"\xff\xfe", "not valid JSON"), (b"[]", "is a list"),
    (b"null", "is a NoneType"), (b"{}", "card_sha256")])
def test_malformed_card_is_refused(app, text, match):
    with open(os.path.join(app, "docs", "research", "ml_models", "M2_2021.json"), "wb") as f:
        f.write(text)
    refuses(app, match)


def test_card_edited_without_its_own_hash_is_refused(app):
    card = read_card(app, 2021)
    card["n_train_rows"] += 1
    with open(os.path.join(app, "docs", "research", "ml_models", "M2_2021.json"), "w", encoding="utf-8") as f:
        json.dump(card, f)
    refuses(app, "card_sha256")


@pytest.mark.parametrize("key, value", [
    ("model", "M1"), ("fold_test_year", 2022), ("fold_test_year", "2021"), ("fold_test_year", 2021.0),
    ("kind", "logit"), ("target", "y_stress"), ("features", list(reversed(L.FEATURES))), ("features", None),
    ("model_file", "../evil.pkl"), ("model_file", "C:/evil.pkl"), ("model_file", "state/ml/models/M2_2022.pkl")])
def test_card_for_something_else_is_refused(app, key, value):
    write_card(app, {**read_card(app, 2021), key: value}, 2021)
    refuses(app, f"{key} is ")


@pytest.mark.parametrize("value", [None, "", "0" * 64, 5])
def test_missing_or_wrong_model_hash_is_refused(app, value):
    write_card(app, {**read_card(app, 2021), "model_sha256": value}, 2021)
    refuses(app, "has sha256")


def test_file_over_the_size_limit_is_refused(app, monkeypatch):
    monkeypatch.setattr(MC, "MAX_MODEL_BYTES", 100)
    refuses(app, "larger than 100 bytes")


def test_file_swapped_after_the_check_is_never_read(app, tmp_path, monkeypatch, fitted):
    """The checked bytes are the loaded bytes: replacing the file between the two has no effect."""
    marker, real = str(tmp_path / "ran"), MC.carded_model_bytes

    def check_then_swap(*a):
        data = real(*a)
        joblib.dump(Evil(marker), model_path(app, 2021))
        return data
    monkeypatch.setattr(MC, "carded_model_bytes", check_then_swap)
    assert load(app).predict_proba(fitted[2].to_numpy(float)).shape == (600, 2)
    assert not os.path.exists(marker)


# ---------------------------------------------------------------- the real loop of review_reproduce.py
def model_loop(path, app, panel):
    """Execute the ``for year in L.TEST_YEARS`` loop from the script, with the real predict and stand-in folds."""
    with open(path, encoding="utf-8") as f:
        tree = ast.parse(f.read())
    loops = [n for n in tree.body if isinstance(n, ast.For) and ast.unparse(n.iter) == "L.TEST_YEARS"]
    assert len(loops) == 1, f"{path}: expected one model loop, found {len(loops)}"
    fake = types.SimpleNamespace(TEST_YEARS=YEARS, FEATURES=L.FEATURES, MODEL_SPECS=L.MODEL_SPECS, predict=L.predict,
                                 fold_masks=lambda day, end, year: (None, np.ones(len(panel), bool)))
    ns = {"L": fake, "MC": MC, "joblib": joblib, "os": os, "APP": app, "panel": panel, "kind": KIND, "preds": []}
    exec(compile(ast.Module(body=loops, type_ignores=[]), path, "exec"), ns)
    return ns["preds"]


@pytest.fixture
def panel(fitted):
    return fitted[2].head(20).assign(pair="X", day=pd.Timestamp("2021-01-01", tz="UTC"), label_end=0)


SCRIPT = os.path.join(RESEARCH, "review_reproduce.py")


def test_script_loop_uses_every_checked_model(app, panel, fitted):
    preds = model_loop(SCRIPT, app, panel)
    assert len(preds) == 4
    for p in preds:
        np.testing.assert_array_equal(p["p_M2"], fitted[0].predict_proba(panel[L.FEATURES].to_numpy(float))[:, 1])


def test_script_loop_refuses_a_replaced_model(app, panel, tmp_path):
    marker = str(tmp_path / "ran")
    joblib.dump(Evil(marker), model_path(app, 2023))
    with pytest.raises(MC.ModelCardError, match="M2_2023.pkl has sha256"):
        model_loop(SCRIPT, app, panel)
    assert not os.path.exists(marker)


def test_script_has_no_other_unpickling():
    with open(SCRIPT, encoding="utf-8") as f:
        tree = ast.parse(f.read())
    names = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert not names & {"joblib", "pickle", "cloudpickle", "dill"}
    assert "model_card_load" in names


@pytest.mark.skipif(not os.environ.get("OF2_BASELINE"), reason="baseline contrast runs in the private pack only")
def test_baseline_contrast_the_old_loop_ran_the_replaced_model(app, panel, tmp_path):
    """Shows the tests above can tell the difference: the unchanged script does execute the replaced file."""
    marker = str(tmp_path / "ran")
    joblib.dump(Evil(marker), model_path(app, 2021))
    with pytest.raises(AttributeError):                    # predict_proba on what the replaced file returned
        model_loop(os.environ["OF2_BASELINE"], app, panel)
    assert os.path.isdir(marker)
