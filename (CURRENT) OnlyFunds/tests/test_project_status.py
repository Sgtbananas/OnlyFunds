"""core.project_status: read-only summaries of research outputs for the app's Research tab."""
import json
import os

import pytest

from core import project_status as ps

HEALTH = """# OF2 shadow health: OK

Checked 2026-12-07T00:30:10+00:00; run started 2026-12-07T00:30:01; tracker exit 0; status: ok

## Open issues

- none

## Info

- past gap: no tracker run on UTC day 2026-11-26
"""
REPORT = """# OF2 forward shadow tracking: T50 and RS3 (research only)

- Run: `20261207T003005Z`; evaluated through UTC day **2026-12-06**
"""
CYCLE = """# Automated exploration research: cycle 2026-12-07

- Trials counted so far: 537 (registered this cycle: 25)
- Passed the DEV gate: 0
- Survivors (also pass VAL and the holdout coins): 0
"""
LEDGER = {"initial_capital": 1000.0, "cash": 990.5, "positions": {"BTCUSDT": {}}, "trades": [{}, {}], "decisions": [{}] * 3,
          "failed_orders": [], "last_bar": "2026-11-01T09:00:00"}


def write(root, rel, text):
    path = os.path.join(root, *rel.split("/"))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    return path


def test_reads_every_section(tmp_path):
    root = str(tmp_path)
    write(root, "shadow/HEALTH_LATEST.md", HEALTH)
    write(root, "shadow/SHADOW_REPORT_LATEST.md", REPORT)
    write(root, "research_auto/reports/cycle_2026-12-06.md", CYCLE.replace("537", "512"))
    write(root, "research_auto/reports/cycle_2026-12-07.md", CYCLE)
    write(root, "forward_deployments/binance-1h/paper/paper_ledger.json", json.dumps(LEDGER))

    health = ps.shadow_health(root)
    assert (health["status"], health["checked"], health["open_issues"]) == ("OK", "2026-12-07T00:30:10+00:00", [])
    report = ps.shadow_report(root)
    assert (report["run"], report["evaluated_through"]) == ("20261207T003005Z", "2026-12-06")
    cycle = ps.latest_research_cycle(root)
    assert (cycle["cycle"], cycle["trials"], cycle["passed_dev"], cycle["survivors"]) == ("2026-12-07", 537, 0, 0)
    row, = ps.forward_deployments(root)
    assert (row["deployment"], row["cash"], row["open positions"], row["closed trades"], row["decisions"]) == \
        ("binance-1h", 990.5, 1, 2, 3)


def test_open_issues_are_listed(tmp_path):
    write(str(tmp_path), "shadow/HEALTH_LATEST.md",
          HEALTH.replace("# OF2 shadow health: OK", "# OF2 shadow health: ALERT").replace("- none", "- missed run on 2026-12-01"))
    health = ps.shadow_health(str(tmp_path))
    assert (health["status"], health["open_issues"]) == ("ALERT", ["missed run on 2026-12-01"])


def test_missing_outputs_are_none_not_errors(tmp_path):
    root = str(tmp_path)
    assert ps.shadow_health(root) is None
    assert ps.shadow_report(root) is None
    assert ps.latest_research_cycle(root) is None
    assert ps.forward_deployments(root) == []


@pytest.mark.parametrize("rel, text, reader, message", [
    ("shadow/HEALTH_LATEST.md", "# something else\n", ps.shadow_health, "shadow health:' title"),
    ("shadow/SHADOW_REPORT_LATEST.md", "# report\n- Run: unknown\n", ps.shadow_report, "evaluated through"),
    ("research_auto/reports/cycle_2026-12-07.md", "- Trials counted so far: 5\n", ps.latest_research_cycle, "DEV gate"),
    ("forward_deployments/x/paper/paper_ledger.json", "{not json", ps.forward_deployments, "malformed ledger"),
    ("forward_deployments/x/paper/paper_ledger.json", json.dumps({"cash": 1}), ps.forward_deployments, "initial_capital"),
])
def test_malformed_outputs_raise_with_file_and_problem(tmp_path, rel, text, reader, message):
    path = write(str(tmp_path), rel, text)
    with pytest.raises(ps.ProjectStatusError) as err:
        reader(str(tmp_path))
    assert message in str(err.value) and path in str(err.value)


def test_unreadable_file_raises(tmp_path):
    write(str(tmp_path), "shadow/HEALTH_LATEST.md", "")
    with open(os.path.join(tmp_path, "shadow", "HEALTH_LATEST.md"), "wb") as fh:
        fh.write(b"\xff\xfe\x00bad")
    with pytest.raises(ps.ProjectStatusError, match="unreadable"):
        ps.shadow_health(str(tmp_path))


def cycle_json(root, name, trials, dsrs, survivors=0, gates=True):
    data = {"cycle": name, "trials_total": trials, "passed_dev_gate": [], "survivors": [{}] * survivors,
            "table": [{"trial_id": f"EXP-{i:06d}", "dsr": d} for i, d in enumerate(list(dsrs) + [None])]}
    if gates:
        data["gates_in_force"] = {"dev_deflated_sharpe_min": 0.8}
    write(root, f"research_auto/reports/cycle_{name}.json", json.dumps(data))


def test_progress_flat_names_the_gap_and_the_leader(tmp_path):
    root = str(tmp_path)
    cycle_json(root, "2026-11-01", 100, [0.2], gates=False)          # oldest format: no gate fields
    for n in range(10):
        cycle_json(root, f"2026-11-{n + 2:02d}", 125 + 25 * n, [0.30, 0.33 if n else 0.38])
    p = ps.research_progress(root, recent=3)
    assert p["direction"] == "flat"
    assert p["rows"][0]["DSR bar"] is None and p["rows"][-1]["trials"] == 350
    assert "0.33 against a bar of 0.80" in p["verdict"] and "41% of the way" in p["verdict"]
    assert "best ever was 0.38" in p["verdict"]
    assert p["rows"][-1]["trials without a DSR"] == 1


def test_progress_improving_and_survivor(tmp_path):
    root = str(tmp_path)
    for n, d in enumerate([0.3, 0.3, 0.3, 0.5]):
        cycle_json(root, f"2026-11-{n + 1:02d}", 100 + n, [d])
    assert ps.research_progress(root, recent=1)["direction"] == "improving"
    cycle_json(root, "2026-11-09", 200, [0.9], survivors=1)
    assert ps.research_progress(root, recent=1)["direction"] == "survivor"


def test_progress_missing_or_malformed(tmp_path):
    assert ps.research_progress(str(tmp_path)) is None
    path = write(str(tmp_path), "research_auto/reports/cycle_2026-11-01.json", json.dumps({"cycle": "x"}))
    with pytest.raises(ps.ProjectStatusError, match="malformed cycle report") as err:
        ps.research_progress(str(tmp_path))
    assert path in str(err.value)


def test_shortlist_benchmark_reads_report_and_rejects_malformed(tmp_path):
    root = str(tmp_path)
    assert ps.shortlist_benchmark(root) is None
    stats = {"roi_pct": 12.0, "max_dd_pct": 5.0}
    result = {"trial_id": "EXP-000235", "spec": {"family": "rs_exits"}, "avg_exposure_pct": 4.4,
              "holdout_return_pct": 15.2, "beats_usdt": True, "verdict": "step 1 passed; does not beat BTC",
              "windows": {"DEV": {"strategy": stats}, "VAL": {"strategy": stats, "btc": {"roi_pct": 466, "max_dd_pct": 26},
                                                              "btc_same_exposure": {"roi_pct": 9.0}}}}
    write(root, "research_shortlist/SHORTLIST_LATEST.json", json.dumps(
        {"generated": "2026-12-07T10:00:00+00:00", "usdt_apy": 0.0, "results": [result], "passed_usdt": 1,
         "passed_both": 0}))
    s = ps.shortlist_benchmark(root)
    assert (s["passed_usdt"], s["passed_both"], s["rows"][0]["beats USDT"], s["rows"][0]["BTC VAL ROI %"]) == \
        (1, 0, True, 466.0)
    path = write(root, "research_shortlist/SHORTLIST_LATEST.json", json.dumps({"results": [{}]}))
    with pytest.raises(ps.ProjectStatusError, match="malformed report") as err:
        ps.shortlist_benchmark(root)
    assert path in str(err.value)


def chart_result(trial="EXP-000235"):
    def w(roi, usdt, btc):
        return {"strategy": {"roi_pct": roi, "max_dd_pct": 5.0}, "usdt": {"roi_pct": usdt, "max_dd_pct": 0.0},
                "btc": {"roi_pct": btc, "max_dd_pct": 26.0}, "btc_same_exposure": {"roi_pct": 1.0}}
    return {"trial_id": trial, "spec": {"family": "rs_exits"}, "avg_exposure_pct": 4.4, "holdout_return_pct": 15.24,
            "usdt_full_period_pct": 0.0, "beats_usdt": True, "verdict": "step 1 passed; does not beat BTC",
            "windows": {"DEV": w(8.0, 0.0, 120.5), "VAL": w(12.04, 0.0, 466.0)}}


def test_shortlist_chart_rows_one_group_per_trial_with_usdt_and_btc():
    rows = ps.shortlist_chart_rows([chart_result("A"), chart_result("B")], "x.json")
    assert len(rows) == 16                                    # per trial: 3 bars in DEV, 3 in VAL, 2 on holdout
    a = {(r["window"], r["series"]): r["ROI %"] for r in rows if r["trial"] == "A"}
    assert a == {("DEV", "trial"): 8.0, ("DEV", "USDT"): 0.0, ("DEV", "BTC buy-and-hold"): 120.5,
                 ("VAL", "trial"): 12.0, ("VAL", "USDT"): 0.0, ("VAL", "BTC buy-and-hold"): 466.0,
                 ("holdout", "trial"): 15.2, ("holdout", "USDT"): 0.0}


@pytest.mark.parametrize("break_it, message", [
    (lambda r: r["windows"]["VAL"].pop("btc"), "EXP-000235: missing windows.VAL.btc.roi_pct"),
    (lambda r: r.pop("usdt_full_period_pct"), "EXP-000235: missing usdt_full_period_pct"),
    (lambda r: r.update(holdout_return_pct=None), "holdout_return_pct is not a number: None"),
    (lambda r: r["windows"]["DEV"]["usdt"].update(roi_pct="0.0"), "windows.DEV.usdt.roi_pct is not a number"),
    (lambda r: r["windows"]["DEV"]["strategy"].update(roi_pct=float("nan")), "is not a number: nan"),
    (lambda r: r["windows"]["DEV"]["strategy"].update(roi_pct=True), "is not a number: True"),
    (lambda r: r.pop("trial_id"), "result #0: missing trial_id"),
])
def test_shortlist_chart_rows_rejects_missing_and_non_numeric(break_it, message):
    r = chart_result()
    break_it(r)
    with pytest.raises(ps.ProjectStatusError, match="shortlist_chart_rows") as err:
        ps.shortlist_chart_rows([r], "some/SHORTLIST_LATEST.json")
    assert message in str(err.value) and "some/SHORTLIST_LATEST.json" in str(err.value)


def test_shortlist_chart_rows_rejects_empty_or_non_list():
    for bad in ([], None, {"a": 1}):
        with pytest.raises(ps.ProjectStatusError, match="non-empty list"):
            ps.shortlist_chart_rows(bad, "x.json")
    with pytest.raises(ps.ProjectStatusError, match="result #0"):
        ps.shortlist_chart_rows(["not a dict"], "x.json")


def test_shortlist_benchmark_returns_chart_or_visible_chart_error(tmp_path):
    root = str(tmp_path)
    doc = {"generated": "2026-12-07T10:00:00+00:00", "usdt_apy": 0.0, "results": [chart_result()],
           "passed_usdt": 1, "passed_both": 0}
    write(root, "research_shortlist/SHORTLIST_LATEST.json", json.dumps(doc))
    s = ps.shortlist_benchmark(root)
    assert s["chart_error"] is None and len(s["chart"]) == 8
    del doc["results"][0]["windows"]["DEV"]["btc"]
    doc["results"][0]["windows"]["DEV"]["btc_same_exposure"] = {"roi_pct": 1.0}
    path = write(root, "research_shortlist/SHORTLIST_LATEST.json", json.dumps(doc))
    s = ps.shortlist_benchmark(root)                       # the table still reads; the chart says what is wrong
    assert len(s["rows"]) == 1 and s["chart"] == []
    assert "missing windows.DEV.btc.roi_pct" in s["chart_error"] and path in s["chart_error"]
