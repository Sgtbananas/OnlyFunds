"""RL2 shared research statistics: reference values (the 2026-11-04 DSR audit, existing research code, exact
t-test power), the population rule, invalid and degenerate inputs, determinism, known Holm examples, power checks
and isolation. Offline; subprocesses load the network guard first."""
import json
import math
import os
import re
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from core.stats import DegenerateInput, StatsInputError
from core.stats import bootstrap as B
from core.stats import dsr as D
from core.stats import multiple as M
from core.stats import power as P

APP = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(APP, "research"))
import ml_lab  # noqa: E402  (existing research implementation, used as a reference)

sys.path.pop(0)

PRELUDE = textwrap.dedent(f"""
    import os, sys
    sys.path.insert(0, {APP!r})
    try:
        import of2_net_guard  # records and blocks external network, as in the parent test run
    except ImportError:
        import socket
        def _blocked(*a, **k):
            raise OSError("network blocked in stats test subprocess")
        socket.socket.connect = _blocked
        socket.getaddrinfo = _blocked
""")

# ---------------------------------------------------------------------------- reference: 2026-11-04 DSR audit
# OF2_FINAL_EVIDENCE_AUDIT_2026-11-04/outputs/dsr/dsr_audit.json (R5 trials, daily signal-book returns, T = 2,191)
SR_DAY = {"E1": 0.023876614874546002, "E2": -0.026286863545313285, "A1": -0.024885736143111563,
          "A2": -0.021824775646349194, "B1": 0.04814188675832481, "B2": 0.042954468077421315,
          "C1": 0.050133413634496075, "C2": 0.005691359662949743, "A1_4h": -0.0661339158897591,
          "B1_4h": 0.03214219235096234}
DAILY = ["E1", "E2", "A1", "A2", "B1", "B2", "C1", "C2"]
MOMENTS = {"E1": (2191, 0.023876614874546002, -6.309744735307262, 161.52321427552963),
           "B1": (2191, 0.04814188675832481, 0.747875054781606, 25.254543417485735),
           "B2": (2191, 0.042954468077421315, -0.21336579184550872, 23.326230873515506),
           "C1": (2191, 0.050133413634496075, 4.449266065440044, 87.91046785894164)}
REF = {  # variant -> trial -> (SR0 per day, z, DSR)
    "V1": {"E1": (0.0527954446797274, -1.2492662401948815, 0.10578385569272736),
           "B1": (0.0527954446797274, -0.22020482284082243, 0.41285582036521107),
           "B2": (0.0527954446797274, -0.4561150709394028, 0.32415361662335607),
           "C1": (0.0527954446797274, -0.13661247527615786, 0.4456685575574263)},
    "V2": {"E1": (0.06224666774645262, -1.6575501847857328, 0.04870414576835091),
           "B1": (0.06224666774645262, -0.6674335747309547, 0.2522476129362671),
           "B2": (0.06224666774645262, -0.8941656276832639, 0.1856166399458234),
           "C1": (0.06224666774645262, -0.6216387411588878, 0.26708972035659123)},
    "V3": {"E1": (0.04891996704600057, -1.081849252541466, 0.13965975866568658),
           "B1": (0.04891996704600057, -0.0368185020574401, 0.48531486077075625),
           "B2": (0.04891996704600057, -0.27649227258652836, 0.39108499699914384),
           "C1": (0.04891996704600057, 0.062272730577931514, 0.5248271779177468)},
    "V4": {"E1": (0.047392259011723316, -1.015853702757667, 0.15484952916691308),
           "B1": (0.047392259011723316, 0.0354721372173645, 0.5141483681661969),
           "B2": (0.047392259011723316, -0.20568520875652396, 0.4185184066122723),
           "C1": (0.047392259011723316, 0.1406730093559551, 0.5559358657784229)},
    "V5": {"E1": (0.05660779939584095, -1.4139563771946528, 0.07868735557151568),
           "B1": (0.05660779939584095, -0.4006041880248557, 0.34435578087926144),
           "B2": (0.05660779939584095, -0.6328122131090954, 0.2634281401499138),
           "C1": (0.05660779939584095, -0.3322582831385329, 0.3698471187170944)},
    "V6": {"E1": (0.09169027913536262, -2.929486495673125, 0.00169761282863597),
           "B1": (0.09169027913536262, -2.0606955345465887, 0.019666047962677544),
           "B2": (0.09169027913536262, -2.2588345462352954, 0.011946839364061414),
           "C1": (0.09169027913536262, -2.132652160823469, 0.01647663550827032)},
}
EFF_N = {"participation_ratio_10": 5.051842162231195, "participation_ratio_8": 3.900151471516452,
         "rho_bar_formula_10": 7.6056740790969055}
NAMES = ["E1", "E2", "A1", "A2", "B1", "B2", "C1", "C2", "A1_4h", "B1_4h"]
CORR = np.array([  # trial_return_correlations.csv (rounded to 4 decimals there)
    [1.0, 0.2561, 0.2671, 0.1552, 0.3395, 0.3466, 0.2714, 0.4354, 0.1372, 0.2816],
    [0.2561, 1.0, 0.1378, 0.1309, 0.1122, 0.1229, 0.2313, 0.2619, 0.0925, 0.0356],
    [0.2671, 0.1378, 1.0, 0.7919, 0.1094, 0.1125, 0.3195, 0.3017, 0.0664, 0.0473],
    [0.1552, 0.1309, 0.7919, 1.0, 0.1143, 0.1259, 0.4098, 0.364, 0.0537, 0.0601],
    [0.3395, 0.1122, 0.1094, 0.1143, 1.0, 0.9675, 0.3438, 0.4636, 0.1769, 0.3147],
    [0.3466, 0.1229, 0.1125, 0.1259, 0.9675, 1.0, 0.3656, 0.5029, 0.2007, 0.355],
    [0.2714, 0.2313, 0.3195, 0.4098, 0.3438, 0.3656, 1.0, 0.7276, 0.1306, 0.311],
    [0.4354, 0.2619, 0.3017, 0.364, 0.4636, 0.5029, 0.7276, 1.0, 0.1962, 0.3398],
    [0.1372, 0.0925, 0.0664, 0.0537, 0.1769, 0.2007, 0.1306, 0.1962, 1.0, 0.0839],
    [0.2816, 0.0356, 0.0473, 0.0601, 0.3147, 0.355, 0.311, 0.3398, 0.0839, 1.0]])


def pop10():
    return D.TrialPopulation("R5 registered (10)", dict(SR_DAY), 10, 365, "R5_PREREGISTRATION.md section 3")


def pop8():
    return D.TrialPopulation("R5 daily only (8)", {k: SR_DAY[k] for k in DAILY}, 8, 365, "R5 daily trials")


def mom(t):
    return D.SharpeMoments(*MOMENTS[t])


def close(a, b, tol=1e-12):
    return math.isclose(a, b, rel_tol=tol, abs_tol=tol)


# ============================================================================ DSR: reference values
@pytest.mark.parametrize("trial", list(MOMENTS))
def test_registered_population_reproduces_the_audit_v2(trial):
    r = D.deflated_sharpe(pop10(), trial, mom(trial))
    sr0, z, dsr = REF["V2"][trial]
    assert close(r.sr0, sr0) and close(r.z, z) and close(r.dsr, dsr)
    assert r.n_trials == 10 and close(r.variance, 0.001562761334184153)
    assert close(r.sharpe_annual, MOMENTS[trial][1] * math.sqrt(365))


@pytest.mark.parametrize("trial", list(MOMENTS))
def test_consistent_daily_only_population_reproduces_the_audit_v3(trial):
    r = D.deflated_sharpe(pop8(), trial, mom(trial))
    assert close(r.sr0, REF["V3"][trial][0]) and close(r.z, REF["V3"][trial][1]) and close(r.dsr, REF["V3"][trial][2])


@pytest.mark.parametrize("trial", list(MOMENTS))
def test_effective_and_programme_wide_counts_are_reported_side_by_side(trial):
    sens = {"V4": EFF_N["participation_ratio_10"], "V5": EFF_N["rho_bar_formula_10"], "V6": 56}
    r = D.deflated_sharpe(pop10(), trial, mom(trial), sensitivity_n=sens)
    for v in sens:
        sr0, z, dsr = REF[v][trial]
        assert close(r.sensitivity[v]["sr0"], sr0) and close(r.sensitivity[v]["z"], z, 1e-11)
        assert close(r.sensitivity[v]["dsr"], dsr, 1e-11)
    assert close(r.dsr, REF["V2"][trial][2])  # the primary result is unchanged by sensitivities


@pytest.mark.parametrize("trial", list(MOMENTS))
def test_the_original_formula_is_unchanged_v1_through_the_explicit_benchmark(trial):
    """V1's mixed population is refused by the population API, but the formula itself reproduces its stored
    values when its benchmark is passed explicitly, so the maths is the same as R5's."""
    sr0, z, dsr = REF["V1"][trial]
    assert close(D.psr_z(mom(trial), sr0), z) and close(D.probabilistic_sharpe(mom(trial), sr0), dsr)
    assert close(D.expected_max_sharpe(10, 0.0011242252806600852), sr0)


def test_effective_number_of_trials_matches_the_audit():
    assert math.isclose(D.effective_trials_participation_ratio(CORR), EFF_N["participation_ratio_10"], abs_tol=2e-3)
    assert math.isclose(D.effective_trials_participation_ratio(CORR[:8, :8]), EFF_N["participation_ratio_8"],
                        abs_tol=2e-3)
    assert math.isclose(D.effective_trials_mean_correlation(CORR), EFF_N["rho_bar_formula_10"], abs_tol=2e-3)
    eye = np.eye(5)
    assert close(D.effective_trials_participation_ratio(eye), 5.0) and close(D.effective_trials_mean_correlation(eye), 5)
    ones = np.ones((4, 4))
    assert close(D.effective_trials_participation_ratio(ones), 1.0) and close(D.effective_trials_mean_correlation(ones), 1)


def test_no_r5_strategy_passes_in_any_audit_variant():
    """The audit's conclusion: the highest DSR in any variant (V2-V6) is 0.556, far below 0.95."""
    sens = {"V4": EFF_N["participation_ratio_10"], "V5": EFF_N["rho_bar_formula_10"], "V6": 56}
    for t in MOMENTS:
        r10 = D.deflated_sharpe(pop10(), t, mom(t), sensitivity_n=sens)
        r8 = D.deflated_sharpe(pop8(), t, mom(t))
        assert not r10.passes(0.95) and not r8.passes(0.95)
        assert max([r10.dsr, r8.dsr] + [s["dsr"] for s in r10.sensitivity.values()]) < 0.56


def test_passes_uses_only_the_primary_result():
    r = D.deflated_sharpe(pop10(), "C1", mom("C1"), sensitivity_n={"lenient": 1.01})
    assert r.sensitivity["lenient"]["dsr"] > 0.95 and not r.passes(0.95)


def test_moments_match_scipy_definitions():
    st = pytest.importorskip("scipy.stats")
    x = np.random.default_rng(1).standard_t(4, size=800) * 0.01 + 0.0005
    m = D.sharpe_moments(x)
    assert close(m.skew, float(st.skew(x)), 1e-10) and close(m.kurtosis, float(st.kurtosis(x, fisher=False)), 1e-10)
    assert close(m.sharpe, float(x.mean() / x.std(ddof=1))) and m.n_obs == 800
    for p in (1e-6, 0.1, 0.5, 0.9, 1 - 1 / (56 * math.e), 0.999999):
        assert close(D._N.inv_cdf(p), float(st.norm.ppf(p)), 1e-9)


def test_psr_behaves_as_expected():
    m = D.SharpeMoments(500, 0.05, 0.0, 3.0)
    assert D.probabilistic_sharpe(m, 0.0) > 0.5 and close(D.probabilistic_sharpe(m, 0.05), 0.5)
    longer = D.SharpeMoments(2000, 0.05, 0.0, 3.0)
    assert D.probabilistic_sharpe(longer, 0.0) > D.probabilistic_sharpe(m, 0.0)
    fat = D.SharpeMoments(500, 0.05, -2.0, 30.0)
    assert D.probabilistic_sharpe(fat, 0.0) < D.probabilistic_sharpe(m, 0.0)
    assert D.expected_max_sharpe(10, 0.0) == 0.0
    assert D.expected_max_sharpe(100, 1e-3) > D.expected_max_sharpe(10, 1e-3) > D.expected_max_sharpe(2, 1e-3)


# ============================================================================ DSR: the population rule
@pytest.mark.parametrize("declared,trials", [(10, DAILY), (8, NAMES), (9, NAMES), (11, NAMES)])
def test_a_trial_count_that_differs_from_the_variance_population_is_refused(declared, trials):
    with pytest.raises(D.PopulationMismatch) as e:
        D.TrialPopulation("mixed", {k: SR_DAY[k] for k in trials}, declared, 365, "test")
    assert "same trials" in str(e.value)


@pytest.mark.parametrize("declared", [10.0, 5.05, True, "10", None])
def test_declared_n_must_be_an_integer(declared):
    with pytest.raises(StatsInputError):
        D.TrialPopulation("x", dict(SR_DAY), declared, 365, "test")


def test_the_candidate_must_be_a_member_of_the_population():
    with pytest.raises(D.PopulationMismatch):
        D.deflated_sharpe(pop8(), "B1_4h", D.SharpeMoments(1000, SR_DAY["B1_4h"], 0, 3))
    with pytest.raises(D.PopulationMismatch):
        D.deflated_sharpe(pop10(), "Z9", mom("B1"))


@pytest.mark.parametrize("delta", [1e-6, -1e-6, 0.001])
def test_the_candidate_sharpe_must_match_the_population_entry(delta):
    t, sr, sk, ku = MOMENTS["B1"]
    with pytest.raises(D.PopulationMismatch):
        D.deflated_sharpe(pop10(), "B1", D.SharpeMoments(t, sr + delta, sk, ku))


def test_population_must_be_declared_explicitly():
    with pytest.raises(StatsInputError):
        D.deflated_sharpe(dict(SR_DAY), "B1", mom("B1"))


def test_population_fingerprint_identifies_the_declaration():
    a, b = pop10(), pop10()
    assert a.fingerprint == b.fingerprint and len(a.fingerprint) == 64
    changed = dict(SR_DAY, B1=0.05)
    others = [D.TrialPopulation("R5 registered (10)", changed, 10, 365, "R5_PREREGISTRATION.md section 3"),
              D.TrialPopulation("other name", dict(SR_DAY), 10, 365, "R5_PREREGISTRATION.md section 3"),
              D.TrialPopulation("R5 registered (10)", dict(SR_DAY), 10, 252, "R5_PREREGISTRATION.md section 3"),
              D.TrialPopulation("R5 registered (10)", dict(SR_DAY), 10, 365, "other source"), pop8()]
    assert len({a.fingerprint} | {o.fingerprint for o in others}) == 6
    assert D.deflated_sharpe(a, "B1", mom("B1")).population_fingerprint == a.fingerprint


# ============================================================================ DSR: invalid and degenerate inputs
@pytest.mark.parametrize("returns", [[0.1, 0.2], [], [[0.1, 0.2, 0.3]], [0.1, float("nan"), 0.2, 0.3],
                                     [0.1, float("inf"), 0.2, 0.3]])
def test_invalid_returns_are_refused(returns):
    with pytest.raises(StatsInputError):
        D.sharpe_moments(returns)


def test_constant_returns_are_degenerate():
    with pytest.raises(DegenerateInput):
        D.sharpe_moments([0.01] * 50)


@pytest.mark.parametrize("kw", [dict(n_obs=2), dict(n_obs=True), dict(n_obs=100.0), dict(sharpe=float("nan")),
                                dict(skew=float("inf")), dict(kurtosis=0.5), dict(kurtosis="3")])
def test_invalid_moments_are_refused(kw):
    args = dict(n_obs=100, sharpe=0.05, skew=0.0, kurtosis=3.0)
    args.update(kw)
    with pytest.raises(StatsInputError):
        D.SharpeMoments(**args)


@pytest.mark.parametrize("kw", [dict(sharpe_by_trial={"a": 0.1}), dict(sharpe_by_trial={"a": 0.1, "b": float("nan")}),
                                dict(sharpe_by_trial={"a": 0.1, "": 0.2}), dict(name=" "), dict(source=""),
                                dict(periods_per_year=0), dict(periods_per_year=float("inf"))])
def test_invalid_populations_are_refused(kw):
    args = dict(name="p", sharpe_by_trial={"a": 0.1, "b": 0.2}, declared_n=2, periods_per_year=365, source="s")
    args.update(kw)
    if "sharpe_by_trial" in kw:
        args["declared_n"] = len(kw["sharpe_by_trial"])
    with pytest.raises(StatsInputError):
        D.TrialPopulation(**args)


def test_a_population_with_identical_sharpe_ratios_is_degenerate():
    p = D.TrialPopulation("flat", {"a": 0.03, "b": 0.03, "c": 0.03}, 3, 365, "s")
    with pytest.raises(DegenerateInput):
        D.deflated_sharpe(p, "a", D.SharpeMoments(500, 0.03, 0.0, 3.0))


@pytest.mark.parametrize("n,v", [(1, 1e-3), (0.5, 1e-3), (float("nan"), 1e-3), (10, -1e-3), (10, float("inf"))])
def test_expected_max_sharpe_rejects_invalid_inputs(n, v):
    with pytest.raises(StatsInputError):
        D.expected_max_sharpe(n, v)


def test_non_positive_psr_variance_term_is_degenerate():
    with pytest.raises(DegenerateInput):
        D.probabilistic_sharpe(D.SharpeMoments(100, 2.0, 10.0, 1.0), 0.0)


@pytest.mark.parametrize("bad", [np.ones((3, 2)), np.array([[1.0]]), np.array([[1, 0.5], [0.4, 1]]),
                                 np.array([[1, 2.0], [2.0, 1]]), np.array([[0.9, 0.1], [0.1, 1]]),
                                 np.array([[1, np.nan], [np.nan, 1]])])
def test_invalid_correlation_matrices_are_refused(bad):
    with pytest.raises(StatsInputError):
        D.effective_trials_participation_ratio(bad)
    with pytest.raises(StatsInputError):
        D.effective_trials_mean_correlation(bad)


@pytest.mark.parametrize("n_alt", [1, 0, -3, float("nan")])
def test_invalid_sensitivity_counts_are_refused(n_alt):
    with pytest.raises(StatsInputError):
        D.deflated_sharpe(pop10(), "B1", mom("B1"), sensitivity_n={"bad": n_alt})


# ============================================================================ bootstrap
@pytest.mark.parametrize("seed,block,n", [(11, 20, 300), (5, 7, 200), (20261106, 30, 900), (0, 2, 50)])
def test_grouped_block_bootstrap_reproduces_ml_lab(seed, block, n):
    vals = np.random.default_rng(seed + 1).normal(0.05, 1.0, n)
    blocks = np.arange(n) // block
    ref = ml_lab.block_bootstrap_mean(vals, blocks, 3000, seed)
    got = B.grouped_block_bootstrap_mean(vals, blocks, 3000, seed)
    assert close(got.estimate, ref[0]) and close(got.ci_low, ref[1], 1e-10) and close(got.ci_high, ref[2], 1e-10)
    assert got.share_le_0 == ref[3]


@pytest.mark.parametrize("fn,kw", [(B.grouped_block_bootstrap_mean, {"block_ids": np.arange(240) // 12}),
                                   (B.circular_block_bootstrap_mean, {"block_len": 12})])
def test_bootstraps_are_deterministic_and_ignore_global_random_state(fn, kw):
    vals = np.random.default_rng(3).normal(0.02, 1.0, 240)
    np.random.seed(1)
    a = fn(vals, n_boot=2000, seed=42, **kw)
    np.random.seed(999)
    np.random.random(1000)
    b = fn(vals, n_boot=2000, seed=42, **kw)
    c = fn(vals, n_boot=2000, seed=43, **kw)
    assert a == b and a != c and a.research_only


def test_bootstrap_p_value_and_interval_properties():
    up = np.random.default_rng(4).normal(0.5, 1.0, 400)
    r = B.grouped_block_bootstrap_mean(up, np.arange(400) // 20, 5000, 7)
    assert r.ci_low < r.estimate < r.ci_high and r.ci_low > 0
    k = round(r.share_le_0 * r.n_boot)
    assert r.p_one_sided_le_0 == (1 + k) / (r.n_boot + 1) and r.p_one_sided_le_0 > 0
    down = B.grouped_block_bootstrap_mean(-up, np.arange(400) // 20, 5000, 7)
    assert down.p_one_sided_le_0 > 0.99 and down.ci_high < 0
    narrow = B.grouped_block_bootstrap_mean(up, np.arange(400) // 20, 5000, 7, confidence=0.5)
    assert narrow.ci_high - narrow.ci_low < r.ci_high - r.ci_low


def test_longer_blocks_widen_the_interval_for_dependent_data():
    rng = np.random.default_rng(9)
    e = rng.normal(0, 1, 2000)
    x = np.empty(2000)
    x[0] = e[0]
    for i in range(1, 2000):
        x[i] = 0.9 * x[i - 1] + e[i]  # strongly autocorrelated
    iid = B.circular_block_bootstrap_mean(x, 1, 2000, 1)
    blocked = B.circular_block_bootstrap_mean(x, 100, 2000, 1)
    assert (blocked.ci_high - blocked.ci_low) > 2 * (iid.ci_high - iid.ci_low)
    assert blocked.n_blocks == 20 and iid.n_blocks == 2000


@pytest.mark.parametrize("kw", [dict(n_boot=99), dict(n_boot=True), dict(n_boot=500.0), dict(seed=None),
                                dict(seed=-1), dict(seed=1.0), dict(seed=False), dict(confidence=0.0),
                                dict(confidence=1.0), dict(confidence=1), dict(confidence=0.95j)])
def test_bootstrap_parameters_are_validated(kw):
    args = dict(n_boot=500, seed=1)
    args.update(kw)
    vals = np.arange(40, dtype=float)
    with pytest.raises(StatsInputError):
        B.grouped_block_bootstrap_mean(vals, np.arange(40) // 4, **args)
    with pytest.raises(StatsInputError):
        B.circular_block_bootstrap_mean(vals, 4, **args)


@pytest.mark.parametrize("values,blocks", [([1.0], [0]), ([1.0, float("nan"), 2.0], [0, 1, 2]),
                                           ([1.0, 2.0, 3.0], [0, 1]), ([[1.0, 2.0]], [0, 1])])
def test_bootstrap_values_are_validated(values, blocks):
    with pytest.raises(StatsInputError):
        B.grouped_block_bootstrap_mean(values, blocks, 500, 1)


def test_single_blocks_are_degenerate():
    with pytest.raises(DegenerateInput):
        B.grouped_block_bootstrap_mean([1.0, 2.0, 3.0], [5, 5, 5], 500, 1)
    with pytest.raises(DegenerateInput):
        B.circular_block_bootstrap_mean([1.0, 2.0, 3.0], 3, 500, 1)
    with pytest.raises(StatsInputError):
        B.circular_block_bootstrap_mean([1.0, 2.0, 3.0], 0, 500, 1)


# ============================================================================ Holm
def test_holm_known_example_four_hypotheses():
    p = {"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.005}
    adj = M.holm_adjust(p)
    assert adj == pytest.approx({"a": 0.03, "b": 0.06, "c": 0.06, "d": 0.02}, abs=1e-15)
    assert list(adj) == list(p)  # input order kept
    d = M.holm_decisions("example", p, 0.05)
    assert d.rejected == {"a": True, "b": False, "c": False, "d": True} and d.family_size == 4 and d.research_only


def test_holm_known_example_eight_hypotheses_step_down_stops():
    p = dict(zip("abcdefgh", [0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205]))
    adj = M.holm_adjust(p)
    assert adj == pytest.approx(dict(zip("abcdefgh", [0.008, 0.056] + [0.234] * 6)), abs=1e-12)
    assert [k for k, v in M.holm_decisions("f", p, 0.05).rejected.items() if v] == ["a"]
    assert [k for k, v in M.holm_decisions("f", p, 0.06).rejected.items() if v] == ["a", "b"]


def test_holm_matches_existing_research_code_and_its_bounds():
    rng = np.random.default_rng(12)
    for m in (1, 2, 5, 13, 40):
        for _ in range(20):
            p = {f"h{i}": float(x) for i, x in enumerate(rng.uniform(0, 0.2, m))}
            adj = M.holm_adjust(p)
            assert adj == ml_lab.holm(p)
            for k, v in adj.items():
                assert p[k] <= v <= min(1.0, m * p[k]) + 1e-15
            order = sorted(p, key=p.get)
            assert all(adj[order[i]] <= adj[order[i + 1]] for i in range(m - 1))


def test_holm_single_hypothesis_and_ties():
    assert M.holm_adjust({"only": 0.03}) == {"only": 0.03}
    assert M.holm_adjust({"a": 0.02, "b": 0.02}) == {"a": 0.04, "b": 0.04}
    assert M.holm_adjust({"a": 0.9, "b": 0.8}) == {"a": 1.0, "b": 1.0}


@pytest.mark.parametrize("p", [{}, {"a": 1.2}, {"a": -0.1}, {"a": float("nan")}, {"a": True}, {"a": "0.1"},
                               {1: 0.1}, {"": 0.1}, [("a", 0.1)]])
def test_holm_inputs_are_validated(p):
    with pytest.raises(StatsInputError):
        M.holm_adjust(p)


@pytest.mark.parametrize("family,alpha", [("", 0.05), ("f", 0.0), ("f", 1.0), ("f", 1), ("f", True)])
def test_holm_decision_parameters_are_validated(family, alpha):
    with pytest.raises(StatsInputError):
        M.holm_decisions(family, {"a": 0.01}, alpha)


# ============================================================================ power
@pytest.mark.parametrize("effect,two_sided,z_only,corrected", [(0.5, True, 32, 34), (0.5, False, 25, 27),
                                                               (0.2, True, 197, 199), (0.8, True, 13, 15)])
def test_minimum_sample_size_known_values(effect, two_sided, z_only, corrected):
    assert P.min_sample_size(effect, 1.0, 0.05, 0.8, two_sided, t_correction=False) == z_only
    assert P.min_sample_size(effect, 1.0, 0.05, 0.8, two_sided) == corrected


@pytest.mark.parametrize("effect,two_sided", [(0.5, True), (0.5, False), (0.2, True), (0.3, False)])
def test_corrected_sample_size_is_the_smallest_n_with_exact_t_test_power(effect, two_sided):
    st = pytest.importorskip("scipy.stats")

    def power(n):
        df, nc = n - 1, effect * math.sqrt(n)
        crit = st.t.ppf(1 - 0.05 / 2 if two_sided else 0.95, df)
        return 1 - st.nct.cdf(crit, df, nc)
    n = P.min_sample_size(effect, 1.0, 0.05, 0.8, two_sided)
    assert power(n) >= 0.8 > power(n - 1)


def test_power_of_mean_test():
    n = P.min_sample_size(0.5, 1.0, 0.05, 0.8, False, t_correction=False)
    assert 0.8 <= P.power_of_mean_test(n, 0.5, 1.0, 0.05) < 0.82
    assert P.power_of_mean_test(100, 0.5, 1.0) > P.power_of_mean_test(20, 0.5, 1.0)
    assert P.power_of_mean_test(25, 0.5, 2.0) < P.power_of_mean_test(25, 0.5, 1.0)
    assert P.power_of_mean_test(25, 0.5, 1.0, two_sided=True) < P.power_of_mean_test(25, 0.5, 1.0)


@pytest.mark.parametrize("sr,bench,sk,ku,conf", [(0.05, 0.0, 0.0, 3.0, 0.95), (0.048, 0.0, 0.75, 25.25, 0.95),
                                                 (0.1, 0.02, -1.0, 8.0, 0.9)])
def test_min_track_record_length_is_where_the_psr_reaches_the_confidence(sr, bench, sk, ku, conf):
    L = P.min_track_record_length(sr, bench, sk, ku, conf)
    q = 1 - sk * sr + (ku - 1) / 4 * sr ** 2
    assert close((sr - bench) * math.sqrt(L - 1) / math.sqrt(q), D._N.inv_cdf(conf), 1e-10)
    n = math.ceil(L)
    assert D.probabilistic_sharpe(D.SharpeMoments(n, sr, sk, ku), bench) >= conf
    assert D.probabilistic_sharpe(D.SharpeMoments(n - 1, sr, sk, ku), bench) < conf


def test_min_track_record_length_degenerate_cases():
    with pytest.raises(DegenerateInput):
        P.min_track_record_length(0.02, 0.02, 0.0, 3.0)
    with pytest.raises(DegenerateInput):
        P.min_track_record_length(0.01, 0.05, 0.0, 3.0)
    with pytest.raises(DegenerateInput):
        P.min_track_record_length(2.0, 0.0, 10.0, 1.0)


@pytest.mark.parametrize("call", [
    lambda: P.min_sample_size(0, 1), lambda: P.min_sample_size(-0.5, 1), lambda: P.min_sample_size(0.5, 0),
    lambda: P.min_sample_size(0.5, 1, alpha=0), lambda: P.min_sample_size(0.5, 1, power=1),
    lambda: P.min_sample_size(0.5, 1, alpha=0.5, power=0.4), lambda: P.min_sample_size(float("nan"), 1),
    lambda: P.min_sample_size(True, 1), lambda: P.power_of_mean_test(1, 0.5, 1), lambda: P.power_of_mean_test(10.0, 0.5, 1),
    lambda: P.min_track_record_length(0.05, 0.0, 0.0, 0.5), lambda: P.min_track_record_length(0.05, 0.0, 0.0, 3.0, 1.0),
    lambda: P.min_track_record_length(float("nan"), 0.0, 0.0, 3.0)])
def test_power_inputs_are_validated(call):
    with pytest.raises(StatsInputError):
        call()


# ============================================================================ research-only and isolation
def test_every_result_is_marked_research_only():
    import core.stats as S
    assert S.RESEARCH_ONLY is True
    assert D.deflated_sharpe(pop10(), "B1", mom("B1")).research_only
    assert B.grouped_block_bootstrap_mean(np.arange(20.0), np.arange(20) // 5, 200, 1).research_only
    assert M.holm_decisions("f", {"a": 0.01}).research_only


def test_the_library_imports_only_the_standard_library_and_numpy():
    p = subprocess.run([sys.executable, "-c", PRELUDE + textwrap.dedent("""
        import json
        before = set(sys.modules)
        from core.stats import dsr, bootstrap, multiple, power
        print(json.dumps(sorted(set(sys.modules) - before)))
    """)], cwd=APP, capture_output=True, text=True, timeout=120, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    assert p.returncode == 0, p.stderr
    loaded = set(json.loads(p.stdout))
    bad = [m for m in loaded if m.split(".")[0] in ("pandas", "scipy", "sklearn", "requests", "urllib3", "ccxt",
                                                    "websockets", "streamlit", "main", "run_paper")
           or (m.startswith("core.") and not m.startswith("core.stats"))]
    assert bad == []


def test_no_trading_or_live_path_imports_the_library():
    users, importers_of_users = [], []
    for d, dirs, files in os.walk(APP):
        rel = os.path.relpath(d, APP).replace("\\", "/")
        dirs[:] = [x for x in dirs if x not in ("tests", "state", "logs", "docs", "__pycache__", ".git")]
        if rel == "core/stats":
            continue
        for fn in files:
            if fn.endswith(".py"):
                src = open(os.path.join(d, fn), encoding="utf-8", errors="replace").read()
                if re.search(r"^\s*(from|import)\s+core\.stats\b|from core import stats", src, re.M):
                    users.append(f"{rel}/{fn}")
                if re.search(r"^\s*(from|import)\s+core\.research_training\b|from core import research_training",
                             src, re.M):
                    importers_of_users.append(f"{rel}/{fn}")
                if re.search(r"^\s*(from|import)\s+core\.universe_comparison\b|from core import universe_comparison",
                             src, re.M):
                    importers_of_users.append(f"{rel}/{fn}")
    # RL4a (approved): the synthetic research training module is the only allowed user. Every other module,
    # including all trading and live paths, still may not import the library, and nothing outside the tests may
    # import the RL4a module itself (so the library cannot reach a live path through it).
    # Offline comparison harness (additive): the synthetic universe-comparison module is the second allowed user,
    # under the same rule: nothing outside the tests may import it.
    # X1 exploration research (owner-approved 2026-11-10; offline research on pre-2025 data): research/auto_explore.py
    # is the third allowed user, under the same rule: nothing outside the tests may import it
    # (tests/test_auto_explore.py checks that).
    assert users in ([], ["core/research_training.py"], ["core/research_training.py", "core/universe_comparison.py"],
                     ["core/research_training.py", "core/universe_comparison.py", "research/auto_explore.py"])
    # approved (PAPER-WIRE): the offline paper-test evaluator is the one module allowed to import the harness; the
    # live and trading paths still may not, and nothing outside the tests imports the evaluator
    # approved (P3 DEV-ESTIMATE): the offline DEV estimate may import the harness too; nothing outside the tests
    # imports it (tests/test_dev_estimate.py), so the library still cannot reach a live path
    # approved (P4 ACCESS-PREP): the two-phase paper plan may import the harness too (for the DSR gate); nothing
    # outside the tests imports it (tests/test_paper_access.py)
    assert importers_of_users in ([], ["core/paper_wire.py"], ["core/dev_estimate.py", "core/paper_wire.py"],
                                  ["core/dev_estimate.py", "core/paper_access.py", "core/paper_wire.py"])


def test_the_library_source_imports_nothing_outside_its_allow_list():
    import ast
    allowed = {"__future__", "math", "statistics", "dataclasses", "typing", "hashlib", "json", "numpy", "core.stats"}
    d = os.path.join(APP, "core", "stats")
    for fn in sorted(os.listdir(d)):
        if not fn.endswith(".py"):
            continue
        for node in ast.walk(ast.parse(open(os.path.join(d, fn), encoding="utf-8").read())):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            for n in names:
                assert n in allowed, f"{fn} imports {n}"


def test_live_trading_is_still_locked():
    from core.trade_execution import LIVE_TRADING_LOCKED
    assert LIVE_TRADING_LOCKED is True
