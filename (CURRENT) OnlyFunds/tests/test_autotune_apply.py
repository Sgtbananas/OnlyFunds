"""Tests for core.autotune._apply key validation (improvement request #6)."""
import logging

import pytest

from core.autotune import DEFAULT_GRID, _apply
from core.backtester import BacktestConfig


def test_valid_default_grid_keys_apply_without_mutating_input():
    base = BacktestConfig()
    params = {k: v[-1] for k, v in DEFAULT_GRID.items()}
    c = _apply(base, params)
    assert c.threshold == DEFAULT_GRID["threshold"][-1]
    assert c.exit_rules.stop_atr_mult == DEFAULT_GRID["exit_rules.stop_atr_mult"][-1]
    assert c.exit_rules.tp_atr_mult == DEFAULT_GRID["exit_rules.tp_atr_mult"][-1]
    assert c.strategy == DEFAULT_GRID["strategy"][-1]
    fresh = BacktestConfig()
    assert base.threshold == fresh.threshold
    assert base.exit_rules.stop_atr_mult == fresh.exit_rules.stop_atr_mult


def test_dict_param_keys_apply_without_mutating_input():
    base = BacktestConfig()
    c = _apply(base, {"indicator_params.x": 7, "signal_params.y": "z"})
    assert c.indicator_params["x"] == 7 and c.signal_params["y"] == "z"
    assert "x" not in base.indicator_params and "y" not in base.signal_params


def test_caller_grids_still_apply():
    """Keys used by real callers (validation.GRID, evaluation.EVAL_GRID, Optuna_tune.params_of) stay valid."""
    from core.evaluation import EVAL_GRID
    from core.validation import GRID, config_for
    optuna_keys = {"threshold": 0.3, "strategy": "stacked", "exit_rules.stop_atr_mult": 1.2,
                   "exit_rules.tp_atr_mult": 2.5, "exit_rules.trail_atr_mult": 1.7}
    for grid in (GRID, EVAL_GRID):
        params = {k: v[0] for k, v in grid.items()}
        c = _apply(BacktestConfig(), params)
        for k, v in params.items():
            obj = c
            for p in k.split(".")[:-1]:
                obj = getattr(obj, p)
            assert getattr(obj, k.split(".")[-1]) == v
    c = _apply(BacktestConfig(), optuna_keys)
    assert c.exit_rules.trail_atr_mult == 1.7 and c.strategy == "stacked"
    cfg = config_for(BacktestConfig(), "auto", {"threshold": 0.4}, "2024-01-01")
    assert cfg.threshold == 0.4 and cfg.trade_from == "2024-01-01"
    with pytest.raises(ValueError, match="exit_rules.typo"):
        config_for(BacktestConfig(), "auto", {"exit_rules.typo": 1.0}, "2024-01-01")


def test_empty_params_returns_equal_copy():
    base = BacktestConfig()
    c = _apply(base, {})
    assert c is not base and c.threshold == base.threshold


@pytest.mark.parametrize("key", [
    "nonexistent_attr",
    "thresh",
    "exit_rules.stop_mult",
    "nope.stop_atr_mult",
    "indicator_params",
    "signal_params",
    "indicator_params.a.b",
    "",
    "exit_rules.",
    ".threshold",
])
def test_bad_keys_raise_value_error_naming_key(key, caplog):
    base = BacktestConfig()
    with caplog.at_level(logging.ERROR, logger="core.autotune"):
        with pytest.raises(ValueError) as exc:
            _apply(base, {key: 1.0})
    assert "_apply" in str(exc.value) and repr(key) in str(exc.value)
    assert any(repr(key) in r.getMessage() for r in caplog.records)
    assert not hasattr(base, "nonexistent_attr") and not hasattr(base, "thresh")


def test_non_string_key_rejected():
    with pytest.raises(ValueError, match="non-empty string"):
        _apply(BacktestConfig(), {3: 1.0})


def test_dict_param_target_none_rejected():
    base = BacktestConfig()
    base.indicator_params = None
    with pytest.raises(ValueError, match="not a dict"):
        _apply(base, {"indicator_params.ema_fast": 5})


def test_bad_key_after_good_key_leaves_input_untouched():
    base = BacktestConfig()
    with pytest.raises(ValueError):
        _apply(base, {"threshold": 0.9, "exit_rules.typo": 1.0})
    assert base.threshold == BacktestConfig().threshold
