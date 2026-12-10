"""K1: corporate-action return exclusions on the standard loader path (synthetic fixtures, no network).
Expected results are written out by hand below; they are not computed by the code under test."""
import json, os, sys
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from research import config as C
from research import loader as L
from research import lockfile as LF
from research import pit
from tests.test_loader_failclosed import seal

S = ["2005-01-03", "2005-01-04", "2005-01-05", "2005-01-06", "2005-01-07", "2005-01-10", "2005-01-11", "2005-01-12"]


def _rows(symbol, series, dates, closes):
    return [{"date": d, "symbol": symbol, "series": series, "isin": "", "open": c, "high": c, "low": c, "close": c, "last": c,
             "prev_close": c, "volume": 100, "value_rs": 1.0, "trades": 1, "source": "t"} for d, c in zip(dates, closes)]


def build(root):
    rows = []
    rows += _rows("AAA", "EQ", S, [100, 101, 50, 51, 52, 53, 54, 55])          # boundary-rejected event on 2005-01-05
    rows += _rows("AAA", "BE", [S[1], S[3]], [99, 49])                        # BE series straddles the same event
    rows += _rows("BBB", "EQ", S, [10, 11, 12, 13, 14, 15, 16, 17])            # unrelated symbol, same dates
    rows += _rows("CCC", "EQ", [S[0], S[1], S[5], S[6]], [20, 21, 10, 11])     # unparsed event ex_date 2005-01-06 (no CCC row that day)
    rows += _rows("OLD", "EQ", S[:6], [300, 301, 302, 151, 152, 153])          # held event 2005-01-06 under predecessor OLD (apply OLD|NEW)
    rows += _rows("NEW", "EQ", S[6:], [154, 155])
    rows += _rows("DDD", "EQ", S, [40, 41, 20, 21, 22, 23, 24, 25])            # candidate on DDD EQ 2005-01-05
    rows += _rows("DDD", "BE", S[1:4], [41, 20, 21])                           # DDD BE: not registered, must not be excluded
    rows += _rows("AMB", "EQ", S, [5, 5, 5, 5, 5, 5, 5, 5])                    # listed in apply_symbols but only ambiguously related
    cm = pd.DataFrame(rows)
    os.makedirs(f"{root}/cm_unified", exist_ok=True)
    os.makedirs(f"{root}/repair/06c/cm_adjusted", exist_ok=True)
    cm.to_parquet(f"{root}/cm_unified/cm_2005.parquet", index=False)
    a = cm.copy()
    a["adj_factor"] = 1.0
    for c in ("open", "high", "low", "close", "last", "prev_close"):
        a[f"adj_{c}"] = a[c]
    a["adj_volume"] = a.volume.astype(float)
    a["adjustment_version"] = C.ADJUSTMENT_VERSION
    a.to_parquet(f"{root}/repair/06c/cm_adjusted/cm_adjusted_2005.parquet", index=False)
    fac = pd.DataFrame([
        {"symbol": "AAA", "ex_date": "2005-01-05", "ex_session": "2005-01-05", "apply_symbols": "AAA", "nse_subject": "Bonus 1:1",
         "status": "not_applied:boundary_inconsistent"},
        {"symbol": "CCC", "ex_date": "2005-01-06", "ex_session": "", "apply_symbols": "CCC", "nse_subject": "Bonus Shares",
         "status": "not_applied:unparsed:no_stage1_ratio_in_text"},
        {"symbol": "NEW", "ex_date": "2005-01-06", "ex_session": "2005-01-06", "apply_symbols": "OLD|NEW|AMB", "nse_subject": "Fv Spl/Bon",
         "status": "not_applied:held_pending_review:reviewer_decision"},
        {"symbol": "BBB", "ex_date": "2005-01-07", "ex_session": "2005-01-07", "apply_symbols": "BBB", "nse_subject": "Bonus 1:2",
         "status": "applied"},
    ])
    fac["applied"] = np.where(fac.status == "applied", "True", "False")
    fac["version"], fac["parser_version"] = C.ADJUSTMENT_VERSION, C.PARSER_VERSION
    fac.to_csv(f"{root}/{C.REFERENCE_FILES['adjustment_factors']}", index=False)
    json.dump({"built_from_cm_unified": {"2005": {"cm_unified_sha256": L.sha256(f"{root}/cm_unified/cm_2005.parquet")}},
               "version": C.ADJUSTMENT_VERSION, "parser_version": C.PARSER_VERSION,
               "factors_sha256": L.sha256(f"{root}/{C.REFERENCE_FILES['adjustment_factors']}")},
              open(f"{root}/repair/06c/cm_adjusted/summary.json", "w"))
    tables = {
        "cm_spike_quarantine": pd.DataFrame(columns=["date", "symbol", "series", "label"]),
        "register_records": pd.DataFrame(columns=["issue_id", "date", "contract_or_key"]),
        "cm_extreme_move_labels": pd.DataFrame(columns=["date", "symbol", "series", "label"]),
        "prev_close_2001_07_02": pd.DataFrame(columns=["date", "symbol", "series", "label"]),
        "candidate_unrecorded_ca": pd.DataFrame({"date": ["2005-01-05"], "symbol": ["DDD"], "series": ["EQ"], "prev_close": ["41"],
                                                 "close": ["20"], "ratio": ["0.49"], "pattern": ["1:1 bonus or 2:1 split"], "outcome": ["sustained_move"]}),
        "ca_coverage_by_symbol": pd.DataFrame({"symbol": ["ZZZ"], "no_ca_records": ["True"]}),
        "symbol_continuity": pd.DataFrame({"old_symbol": ["OLD", "NEW"], "new_symbol": ["NEW", "AMB"], "effective_date": ["2005-01-11", "2005-01-12"],
                                           "status": ["linked:nse_record_and_timing", "ambiguous:overlapping_trading"]}),
    }
    files = {}
    for n, df in tables.items():
        p = f"{root}/{C.REFERENCE_FILES[n]}"
        os.makedirs(os.path.dirname(p), exist_ok=True)
        df.to_csv(p, index=False)
    for ds in ("cm", "cm_adjusted"):
        p = C.DATASETS[ds]["pattern"].format(year=2005)
        files[p] = dict(LF.describe_parquet(f"{root}/{p}", C.DATASETS[ds]["key"]), dataset=ds, year=2005)
    files[C.DATASETS["cm_adjusted"]["meta"]] = LF.describe_json(f"{root}/{C.DATASETS['cm_adjusted']['meta']}")
    for n in ["adjustment_factors"] + list(tables):
        files[C.REFERENCE_FILES[n]] = LF.describe_csv(f"{root}/{C.REFERENCE_FILES[n]}")
    return seal({"research_version": C.RESEARCH_VERSION, "hf_revision": "fixture", "cutoff_date": "2005-01-12", "files": files, "problems": []})


@pytest.fixture
def ld(tmp_path):
    root = str(tmp_path / "ds")
    lock = build(root)
    return L.ResearchLoader(lock, lambda p, r: os.path.join(root, p))


def _st(r, sym, ser, d):
    return r[(r.symbol == sym) & (r.series == ser) & (r.date == d)].return_status.iloc[0]


def test_rejected_event_excludes_affected_symbol_all_series(ld):
    r = ld.returns("2005-01-03", "2005-01-12")
    assert _st(r, "AAA", "EQ", "2005-01-05") == "excluded:OI-CA-003"
    be = r[(r.symbol == "AAA") & (r.series == "BE") & (r.date == "2005-01-06")].iloc[0]
    assert "OI-CA-003" in be.return_exclusions and be.return_status == "gap_missing_sessions"   # (01-04, 01-06] contains 01-05
    assert _st(r, "AAA", "EQ", "2005-01-04") == "ok" and _st(r, "AAA", "EQ", "2005-01-06") == "ok"


def test_unrelated_symbol_same_date_not_excluded(ld):
    r = ld.returns("2005-01-03", "2005-01-12")
    b = r[r.symbol == "BBB"]
    assert set(b.return_status) == {"first_observation", "ok"}
    assert (b.return_exclusions == "").all()


def test_unparsed_event_excludes_interval_containing_ex_date(ld):
    r = ld.returns("2005-01-03", "2005-01-12")
    # CCC rows 01-03, 01-04, 01-10, 01-11; ex_date 01-06 lies in (01-04, 01-10]; that return is also a gap return
    row = r[(r.symbol == "CCC") & (r.date == "2005-01-10")].iloc[0]
    assert row.return_status == "gap_missing_sessions" and "OI-CA-004" in row.return_exclusions
    assert _st(r, "CCC", "EQ", "2005-01-11") == "ok"


def test_held_event_applies_to_linked_predecessor_not_ambiguous(ld):
    r = ld.returns("2005-01-03", "2005-01-12")
    assert _st(r, "OLD", "EQ", "2005-01-06") == "excluded:OI-CA-002"
    assert _st(r, "AMB", "EQ", "2005-01-06") == "ok"                   # ambiguous mapping: never applied
    m = ld.manifest()
    na = [x for x in m["return_exclusion_log"] if x["symbol"] == "AMB"]
    assert na and na[0]["status"] == "not_applied" and na[0]["reason"] == "mapping_unestablished"


def test_candidate_uses_registered_symbol_series_only(ld):
    r = ld.returns("2005-01-03", "2005-01-12")
    assert _st(r, "DDD", "EQ", "2005-01-05") == "excluded:OI-CA-009"
    assert _st(r, "DDD", "BE", "2005-01-05") == "ok"                   # same drop in BE, but BE is not registered
    ev = ld.return_exclusion_events()
    c = ev[ev.issue_id == "OI-CA-009"].iloc[0]
    assert c.classification == "candidate_unresolved_not_a_confirmed_corporate_action"


def test_multi_session_excluded_if_any_component_excluded(ld):
    r = ld.returns("2005-01-03", "2005-01-12")
    v, why = ld.multi_session_return(r, "AAA", "EQ", "2005-01-03", "2005-01-07")
    assert v is None and "excluded:OI-CA-003" in why
    v2, why2 = ld.multi_session_return(r, "AAA", "EQ", "2005-01-05", "2005-01-07")
    assert why2 == "ok" and abs(v2 - (52 / 50 - 1)) < 1e-12
    v3, _ = ld.multi_session_return(r, "BBB", "EQ", "2005-01-03", "2005-01-07")
    assert abs(v3 - (14 / 10 - 1)) < 1e-12                                  # unaffected window across another symbol's event date
    ops = {e["operation"] for e in ld.manifest()["exclusions"]}
    assert "multi_session_return_exclusion" in ops


def test_prices_kept_and_unchanged(ld):
    px = ld.cm("2005-01-03", "2005-01-12")
    r = ld.returns("2005-01-03", "2005-01-12")
    assert len(r) == len(px)
    k = ["symbol", "series", "date"]
    m = px.merge(r, on=k, suffixes=("", "_r"))
    for c in ("raw_close", "adjusted_close", "raw_open", "adjusted_open"):
        assert (m[c] == m[c + "_r"]).all()
    assert r[r.return_status.str.startswith("excluded")].adjusted_close.notna().all()


def test_standard_path_applies_without_optional_call(ld):
    # returns() has no parameter to switch exclusions off
    import inspect
    params = set(inspect.signature(L.ResearchLoader.returns).parameters)
    assert not {p for p in params if "exclu" in p}
    r = ld.returns("2005-01-03", "2005-01-12")
    # ok -> excluded: AAA EQ 01-05, OLD EQ 01-06, DDD EQ 01-05. AAA BE and CCC are already gap returns (exclusion recorded).
    assert sorted(r[r.return_status.str.startswith("excluded:")][["symbol", "series", "date"]].astype(str).agg("|".join, axis=1)) == \
        ["AAA|EQ|2005-01-05", "DDD|EQ|2005-01-05", "OLD|EQ|2005-01-06"]
    assert (r.return_exclusions != "").sum() == 5


def test_exclusions_in_run_manifest_by_operation(ld):
    ld.returns("2005-01-03", "2005-01-12")
    m = ld.manifest()
    rx = [e for e in m["exclusions"] if e["operation"] == "return_exclusion"]
    assert {e["issue_id"] for e in rx} == {"OI-CA-002", "OI-CA-003", "OI-CA-004", "OI-CA-009"}
    assert sum(e["rows"] for e in rx) == 5 and m["exclusions_by_operation"]["return_exclusion"] == 5
    applied = [x for x in m["return_exclusion_log"] if x["status"] == "applied"]
    assert len(applied) == 5 and all(x["previous_observation_date"] < x["event_date"] <= x["return_end_date"] for x in applied)


def test_engine_and_data_agree():
    from research import restrictions as R
    items = [dict(issue_id=i, current_status="OPEN", materiality="HIGH", affected_research_types="cross_sectional_equity",
                  required_loader_action="FLAG_ROWS;EXCLUDE_RETURNS", exclusion_policy="returns excluded",
                  affected_date_start="2005-01-01", affected_date_end="2005-12-31") for i in ("OI-CA-002", "OI-CA-003", "OI-CA-004", "OI-CA-009")]
    res = R.evaluate(dict(research_types=["cross_sectional_equity"], datasets=["cm_adjusted"], start="2005-01-03", end="2005-01-12"), items)
    promised = {x["issue_id"] for x in res["reasons"] if "EXCLUDE_RETURNS" in str(x["action"])}
    assert promised == {"OI-CA-002", "OI-CA-003", "OI-CA-004", "OI-CA-009"}


def test_full_table_matches_loader(ld):
    r = ld.returns("2005-01-03", "2005-01-12")
    ev = ld.return_exclusion_events()
    t = pit.return_exclusion_table(ev, r[["date", "symbol", "series"]], S)
    tab = set(t[t.applies].apply(lambda x: (x.symbol, x.series, x.previous_observation_date, x.return_end_date), axis=1))
    got = {(x["symbol"], x["series"], x["previous_observation_date"], x["return_end_date"]) for x in ld.manifest()["return_exclusion_log"] if x["status"] == "applied"}
    assert tab == got
    na = t[~t.applies]
    assert set(na.symbol) == {"AMB", "NEW"}   # AMB: mapping not established; NEW: no return spans the event under NEW
    assert t.exclusion_id.is_unique
