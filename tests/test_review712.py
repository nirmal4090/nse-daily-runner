"""Phase 7-1.2 fixes (synthetic fixtures, no network). Expected results are written out by hand.

Fixture additions to the K1 fixture:
  EEE  event symbol with no CM rows; boundary-rejected 2005-01-07, ISIN INE0EEE; apply_symbols EEE|FFF (FFF shares the
       ISIN in CM, continuity ambiguous) -- the GATECH/STAMPEDE pattern.
  GGG  applied factor 0.5 on 2005-01-07, apply_symbols GGG|HHH (HHH ISIN-shared, ambiguous) -- the OI-CA-014 pattern.
  SME1 candidate on series SM 2005-01-05 (OI-CA-009); SME1 also has an ST series with the same drop, not registered.
  AMB  ambiguous symbol listed in a factor row WITHOUT an ISIN (held NEW event): never excluded, never adjusted.
"""
import os, sys
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from research import config as C
from research import loader as L
from research import lockfile as LF
from research import pit
from tests import test_k1 as K
from tests.test_loader_failclosed import seal

S = K.S


def build(root):
    lock = K.build(root)
    cm = pd.read_parquet(f"{root}/cm_unified/cm_2005.parquet")
    add = []
    add += K._rows("FFF", "EQ", S, [80, 81, 82, 83, 64, 65, 66, 67])        # ISIN-shared successor/predecessor of EEE
    add += K._rows("GGG", "EQ", S[4:], [50, 51, 52, 53])                     # applied event 2005-01-07 (first row on it)
    add += K._rows("HHH", "EQ", S[:6], [100, 101, 102, 103, 52, 53])        # ISIN-shared, trades across 2005-01-07
    add += K._rows("SME1", "SM", S, [60, 61, 30, 31, 32, 33, 34, 35])
    add += K._rows("SME1", "ST", S[1:4], [61, 30, 31])
    cm = pd.concat([cm, pd.DataFrame(add)], ignore_index=True)
    cm.to_parquet(f"{root}/cm_unified/cm_2005.parquet", index=False)
    fac = pd.read_csv(f"{root}/{C.REFERENCE_FILES['adjustment_factors']}", dtype=str, keep_default_na=False)
    fac["isin"] = ""
    fac["factor"] = np.where(fac.applied == "True", "1.0", "")      # K1 fixture's applied BBB row has no factor: keep it neutral
    extra = pd.DataFrame([
        {"symbol": "EEE", "ex_date": "2005-01-07", "ex_session": "2005-01-07", "apply_symbols": "EEE|FFF", "nse_subject": "Bonus 1:4",
         "status": "not_applied:boundary_inconsistent", "applied": "False", "isin": "INE0EEE", "factor": "0.8"},
        {"symbol": "GGG", "ex_date": "2005-01-07", "ex_session": "2005-01-07", "apply_symbols": "GGG|HHH", "nse_subject": "Bonus 1:1",
         "status": "applied:boundary_consistent", "applied": "True", "isin": "INE0GGG", "factor": "0.5"},
    ])
    extra["version"], extra["parser_version"] = C.ADJUSTMENT_VERSION, C.PARSER_VERSION
    fac = pd.concat([fac, extra], ignore_index=True)
    fac.to_csv(f"{root}/{C.REFERENCE_FILES['adjustment_factors']}", index=False)
    # cm_adjusted built the way 6C-2 builds it: factor over apply_symbols for applied events, prices before ex_session
    a = cm.copy()
    a["adj_factor"] = pit.factor_product(fac, a[["symbol", "date"]].astype(str))
    for c in ("open", "high", "low", "close", "last", "prev_close"):
        a[f"adj_{c}"] = a[c] * a.adj_factor
    a["adj_volume"] = a.volume / a.adj_factor
    a["adjustment_version"] = C.ADJUSTMENT_VERSION
    a.to_parquet(f"{root}/repair/06c/cm_adjusted/cm_adjusted_2005.parquet", index=False)
    import json
    json.dump({"built_from_cm_unified": {"2005": {"cm_unified_sha256": L.sha256(f"{root}/cm_unified/cm_2005.parquet")}},
               "version": C.ADJUSTMENT_VERSION, "parser_version": C.PARSER_VERSION,
               "factors_sha256": L.sha256(f"{root}/{C.REFERENCE_FILES['adjustment_factors']}")},
              open(f"{root}/repair/06c/cm_adjusted/summary.json", "w"))
    cand = pd.read_csv(f"{root}/{C.REFERENCE_FILES['candidate_unrecorded_ca']}", dtype=str, keep_default_na=False)
    cand = pd.concat([cand, pd.DataFrame([{"date": "2005-01-05", "symbol": "SME1", "series": "SM", "prev_close": "61", "close": "30",
                                           "ratio": "0.49", "pattern": "1:1 bonus or 2:1 split", "outcome": "sustained_move"}])])
    cand.to_csv(f"{root}/{C.REFERENCE_FILES['candidate_unrecorded_ca']}", index=False)
    cont = pd.read_csv(f"{root}/{C.REFERENCE_FILES['symbol_continuity']}", dtype=str, keep_default_na=False)
    cont = pd.concat([cont, pd.DataFrame([
        {"old_symbol": "FFF", "new_symbol": "EEE", "effective_date": "2005-01-12", "status": "ambiguous:isin_agrees_timing_differs"},
        {"old_symbol": "HHH", "new_symbol": "GGG", "effective_date": "2005-01-07", "status": "ambiguous:isin_only_no_nse_record"}])])
    cont.to_csv(f"{root}/{C.REFERENCE_FILES['symbol_continuity']}", index=False)
    files = dict(lock["files"])
    for ds in ("cm", "cm_adjusted"):
        p = C.DATASETS[ds]["pattern"].format(year=2005)
        files[p] = dict(LF.describe_parquet(f"{root}/{p}", C.DATASETS[ds]["key"]), dataset=ds, year=2005)
    files[C.DATASETS["cm_adjusted"]["meta"]] = LF.describe_json(f"{root}/{C.DATASETS['cm_adjusted']['meta']}")
    for n in ("adjustment_factors", "candidate_unrecorded_ca", "symbol_continuity"):
        files[C.REFERENCE_FILES[n]] = LF.describe_csv(f"{root}/{C.REFERENCE_FILES[n]}")
    return seal({**lock, "files": files})


@pytest.fixture
def ld(tmp_path):
    root = str(tmp_path / "ds")
    lock = build(root)
    return L.ResearchLoader(lock, lambda p, r: os.path.join(root, p))


def _row(r, sym, ser, d):
    return r[(r.symbol == sym) & (r.series == ser) & (r.date == d)].iloc[0]


# ---------------------------------------------------------------- P1: mapping, factor propagation, K1 consistency
def test_ambiguous_symbol_without_isin_gets_no_factor_and_no_exclusion(ld):
    px = ld.cm("2005-01-03", "2005-01-12")
    assert (px[px.symbol == "AMB"].adjustment_factor == 1.0).all()           # AMB is in a held row's apply_symbols, no ISIN
    r = ld.returns("2005-01-03", "2005-01-12")
    assert _row(r, "AMB", "EQ", "2005-01-06").return_status == "ok"
    ev = ld.return_exclusion_events()
    assert ev[ev.symbol == "AMB"].mapping_status.tolist() == ["mapping_unestablished"]


def test_isin_shared_symbol_return_excluded_but_histories_not_joined(ld):
    r = ld.returns("2005-01-03", "2005-01-12")
    f = _row(r, "FFF", "EQ", "2005-01-07")                                  # (01-06, 01-07] contains the EEE event
    assert f.return_status == "excluded:OI-CA-003"
    ev = ld.return_exclusion_events()
    assert ev[ev.symbol == "FFF"].mapping_status.tolist() == ["isin_shared_in_cm_continuity_not_approved"]
    assert set(r.symbol) >= {"FFF"} and "EEE" not in set(r.symbol)        # no join: EEE gets no FFF history
    px = ld.cm("2005-01-03", "2005-01-12")
    assert (px[px.symbol == "FFF"].adjustment_factor == 1.0).all()           # the rejected factor is never applied
    assert (px[px.symbol == "FFF"].raw_close.values == [80, 81, 82, 83, 64, 65, 66, 67]).all()


def test_approved_link_still_excluded(ld):
    r = ld.returns("2005-01-03", "2005-01-12")
    assert _row(r, "OLD", "EQ", "2005-01-06").return_status == "excluded:OI-CA-002"
    ev = ld.return_exclusion_events()
    assert ev[ev.symbol == "OLD"].mapping_status.tolist() == ["linked_by_approved_continuity"]


def test_unapproved_factor_links_listed_and_warned(ld):
    links = ld.unapproved_factor_links()
    got = set(zip(links.event_symbol, links.extra_symbol, links.applied))
    assert got == {("EEE", "FFF", "False"), ("GGG", "HHH", "True"), ("NEW", "AMB", "False")}
    ld.cm("2005-01-03", "2005-01-12")
    w = [x for x in ld.manifest()["warnings"] if x["issue_id"] == "OI-CA-014"]
    assert w and set(w[0]["symbols"]) == {"AMB", "FFF", "HHH"}


def test_existing_applied_factor_unchanged_and_raw_prices_unchanged(ld):
    px = ld.cm("2005-01-03", "2005-01-12")
    h = px[px.symbol == "HHH"].set_index("date")
    # 6C-2 behaviour kept: HHH rows before 2005-01-07 carry GGG's factor 0.5; raw prices untouched
    assert h.loc["2005-01-06"].adjustment_factor == 0.5 and h.loc["2005-01-07"].adjustment_factor == 1.0
    assert (h.raw_close.values == [100, 101, 102, 103, 52, 53]).all()
    assert (px.raw_close.values > 0).all()
    raw = pd.read_parquet(ld.file(C.DATASETS["cm"]["pattern"].format(year=2005)))
    m = px.merge(raw, on=["date", "symbol", "series"])
    assert (m.raw_close == m.close).all()


def test_k1_symbols_equal_factor_apply_symbols_for_unapplied_events(ld):
    fa = ld.table("adjustment_factors")
    ev = ld.return_exclusion_events()
    for r in fa[fa.applied != "True"].to_dict("records"):
        want = set(r["apply_symbols"].split("|")) | {r["symbol"]}
        got = set(ev[(ev.event_symbol == r["symbol"]) & (ev.event_date == (r["ex_session"] or r["ex_date"]))].symbol)
        assert got == want
        applied_to = set(ev[(ev.event_symbol == r["symbol"]) & (ev.mapping_status != "mapping_unestablished")].symbol)
        isin = str(r.get("isin") or "")
        assert applied_to == (want if isin else {s for s in want if s == r["symbol"] or pit.linked_root(ld.table("symbol_continuity"))(s) == pit.linked_root(ld.table("symbol_continuity"))(r["symbol"])})


def test_k1_rule_version_and_text():
    assert pit.K1_RULE_VERSION == "K1-2"
    assert "shared CM ISIN" in pit.K1_RULE and "histories are never joined" in pit.K1_RULE


# ---------------------------------------------------------------- P4: SME series
def test_sme_candidate_applied_only_when_series_requested(ld):
    r_sm = ld.returns("2005-01-03", "2005-01-12", series=["SM"])
    assert _row(r_sm, "SME1", "SM", "2005-01-05").return_status == "excluded:OI-CA-009"
    r_st = ld.returns("2005-01-03", "2005-01-12", series=["ST"])
    assert _row(r_st, "SME1", "ST", "2005-01-05").return_status == "ok"        # ST has the same drop but is not registered
    r_eq = ld.returns("2005-01-03", "2005-01-12")
    assert "SME1" not in set(r_eq.symbol)
    log = [x for x in ld.manifest()["return_exclusion_log"] if x["symbol"] == "SME1"]
    assert any(x["status"] == "applied" and x["series"] == "SM" for x in log)


def test_sme_multiple_series_and_unrelated(ld):
    r = ld.returns("2005-01-03", "2005-01-12", series=["EQ", "BE", "BZ", "SM", "ST"])
    sm = r[(r.symbol == "SME1") & (r.series == "SM")]
    assert (sm.return_exclusions != "").sum() == 1
    others = r[r.symbol != "SME1"]
    assert not others.return_exclusions.str.contains("SME1").any()
    v, why = ld.multi_session_return(r, "SME1", "SM", "2005-01-03", "2005-01-07")
    assert v is None and "excluded:OI-CA-009" in why
    ev = ld.return_exclusion_events()
    assert ev[ev.symbol == "SME1"].classification.tolist() == ["candidate_unresolved_not_a_confirmed_corporate_action"]


def test_sme_event_on_first_observation_not_claimed():
    sessions = S
    px = pd.DataFrame({"date": S[2:5], "symbol": "Z", "series": "SM", "adjusted_close": [10.0, 11.0, 12.0], "raw_close": [10.0, 11.0, 12.0]})
    ev = pd.DataFrame([{"event_id": "K1:OI-CA-009:Z:2005-01-05:Z:SM", "issue_id": "OI-CA-009", "event_symbol": "Z", "symbol": "Z", "series": "SM",
                        "event_date": "2005-01-05", "mapping_status": "event_symbol"}])
    r = pit.returns(px, sessions, exclusion_events=ev)
    assert (r.return_exclusions == "").all()                                 # first row has no interval: nothing to exclude
    t = pit.return_exclusion_table(ev.assign(event_date_basis="", exclusion_reason="", classification="", source_evidence="", source_file="",
                                             source_hash="", exclusion_rule_version="K1-2"), px[["date", "symbol", "series"]], sessions)
    assert not t.applies.any() and t.not_applied_reason.iloc[0].startswith("no return interval")


# ---------------------------------------------------------------- P3: lot discrepancies
def _lots_inputs():
    lots = pd.DataFrame([
        dict(symbol="AAA", instrument="FUT", expiry="2015-12-31", from_date="2015-01-01", to_date="2015-12-31", lot_size="75", verification_status="derived_unverified"),
        dict(symbol="BBB", instrument="FUT", expiry="2015-03-26", from_date="2015-01-01", to_date="2015-03-26", lot_size="1001", verification_status="derived_unverified"),
        dict(symbol="CCC", instrument="FUT", expiry="2015-07-30", from_date="2015-05-01", to_date="2015-05-10", lot_size="250", verification_status="derived_unverified"),
        dict(symbol="CCC", instrument="FUT", expiry="2015-07-30", from_date="2015-05-11", to_date="2015-05-20", lot_size="500", verification_status="derived_unverified"),
        dict(symbol="CCC", instrument="FUT", expiry="2015-07-30", from_date="2015-05-21", to_date="2015-07-30", lot_size="250", verification_status="derived_unverified"),
        dict(symbol="VIX", instrument="FUT", expiry="2015-01-06", from_date="2014-12-23", to_date="2015-01-06", lot_size="750", verification_status="derived_unverified"),
        dict(symbol="VIX", instrument="FUT", expiry="2015-01-13", from_date="2014-12-30", to_date="2015-01-13", lot_size="750", verification_status="derived_unverified"),
        dict(symbol="DDD", instrument="FUT", expiry="2011-11-24", from_date="2011-08-26", to_date="2011-11-24", lot_size="700", verification_status="derived_unverified"),
    ])
    cmp_ = pd.DataFrame([
        dict(snapshot="s1", snapshot_date="2015-01-02", symbol="AAA", month="DEC-15", nse_lot="50", table_lot="75.0", table_status="derived_unverified", result="discrepancy"),
        dict(snapshot="s3", snapshot_date="2015-10-22", symbol="AAA", month="DEC-15", nse_lot="75", table_lot="75.0", table_status="derived_unverified", result="match"),
        dict(snapshot="s1", snapshot_date="2015-01-02", symbol="BBB", month="MAR-15", nse_lot="1000", table_lot="1001.0", table_status="derived_unverified", result="discrepancy"),
        dict(snapshot="s2", snapshot_date="2015-05-26", symbol="CCC", month="JUL-15", nse_lot="250", table_lot="500.0", table_status="derived_unverified", result="discrepancy"),
        dict(snapshot="s1", snapshot_date="2015-01-02", symbol="VIX", month="JAN-15", nse_lot="800", table_lot="750.0", table_status="derived_unverified", result="discrepancy"),
        dict(snapshot="s0", snapshot_date="2011-09-07", symbol="DDD", month="NOV-11", nse_lot="500", table_lot="700.0", table_status="derived_unverified", result="discrepancy"),
    ])
    snaps = pd.DataFrame([dict(source="s0", snapshot_date="2011-09-07", sha256="h0"), dict(source="s1", snapshot_date="2015-01-02", sha256="h1"),
                          dict(source="s1b", snapshot_date="2015-01-09", sha256="h1"), dict(source="s2", snapshot_date="2015-05-26", sha256="h2"),
                          dict(source="s3", snapshot_date="2015-10-22", sha256="h3")])
    return cmp_, snaps, lots


def test_lot_discrepancy_causes_from_evidence_not_ratios():
    cmp_, snaps, lots = _lots_inputs()
    before = lots.copy()
    d = pit.lot_discrepancies(cmp_, snaps, lots).set_index("symbol")
    assert d.loc["AAA", "cause"] == "effective_date_mismatch"            # 75 appears in a later NSE file for the same contract
    assert d.loc["BBB", "cause"] == "incorrect_historical_derivation"    # 1001 vs 1000: rounding, never published
    assert d.loc["CCC", "cause"] == "incorrect_historical_derivation"    # stored lot flips twice
    assert d.loc["VIX", "cause"] == "contract_identity_mismatch"         # two expiries in January, NSE keys by month
    assert d.loc["DDD", "cause"] == "unresolved"                         # 700 vs 500 with no explaining evidence (ratio ignored)
    assert bool(d.loc["AAA", "archive_content_date_uncertain"]) and not bool(d.loc["DDD", "archive_content_date_uncertain"])
    assert d.loc["DDD", "stored_lot"] == "700.0" and d.loc["DDD", "nse_lot"] == "500"
    pd.testing.assert_frame_equal(lots, before)                          # stored values never replaced
    assert set(d.cause) <= set(pit.LOT_DISCREPANCY_CAUSES)


# ---------------------------------------------------------------- universe evidence
def test_absence_evidence_never_changes_status():
    unk = pd.DataFrame({"date": ["2010-01-04", "2010-01-05", "2012-08-01", "2003-02-03"], "symbol": ["A", "A", "S", "D"], "series": "EQ"})
    sus = pd.DataFrame({"symbol": ["S"], "suspension_date": ["2012-07-16"]})
    dp = pd.DataFrame({"date": ["2003-02-03"], "symbol": ["D"], "series": ["EQ"]})
    sp = pd.DataFrame({"symbol": ["S", "A"], "series": "EQ", "last_observed": ["2012-07-13", "2010-03-01"], "end_reason": "ended_reason_unknown"})
    ev, se = pit.absence_evidence(unk, sus, dp, sp)
    assert set(ev.classification) == {"absent_unknown_reason"}
    assert dict(zip(ev.symbol, ev.evidence_class.str.split(" ").str[0])) == {"S": "after_nse_listed_suspension_date", "D": "other_nse_file_records_trading"}
    assert "A" not in set(ev.symbol)
    assert se.set_index("symbol").loc["S", "end_evidence"].startswith("nse_suspension_list") and se.set_index("symbol").loc["A", "end_evidence"] == ""
    assert (se.end_reason == "ended_reason_unknown").all()


# ---------------------------------------------------------------- register
def test_register_items_complete_and_status_changes_documented():
    from research import open_items_spec as SP
    ids = [i["issue_id"] for i in SP.ITEMS]
    assert len(ids) == len(set(ids))
    for i in SP.ITEMS:
        for k in ("description", "root_cause", "materiality", "current_status", "exclusion_policy", "resolution_criteria", "materiality_reason"):
            assert i.get(k), (i["issue_id"], k)
    for iid, (old, new, why) in SP.STATUS_CHANGES.items():
        it = [x for x in SP.ITEMS if x["issue_id"] == iid][0]
        assert it["current_status"] == new and old != new and why
    for iid in ("OI-CA-014", "OI-CA-015", "OI-PL-006", "OI-PL-007", "OI-UN-001"):
        assert iid in ids
    assert [x for x in SP.ITEMS if x["issue_id"] == "OI-PL-002"][0]["current_status"] == "OPEN"


def test_cutoff_not_advanced():
    from research import config as C2
    assert C2.RESEARCH_VERSION == "7-1.2" and C2.BASE_RESEARCH_VERSION == "7-1.1"
