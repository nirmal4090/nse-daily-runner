"""Offline tests of the point-in-time builders (synthetic data)."""
import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from research import pit

S = [f"2020-01-{d:02d}" for d in range(1, 11)]


def cont():
    return pd.DataFrame({"old_symbol": ["OLD", "AMB1"], "new_symbol": ["NEW", "AMB2"], "effective_date": ["2020-01-05", "2020-01-06"],
                         "status": ["linked:nse_record_and_isin_agree", "ambiguous:timing_inconsistent"]})


def cms():
    return pd.DataFrame({"symbol": ["OLD", "NEW", "AMB1", "AMB2", "SOLO"], "first_date": ["2020-01-01", "2020-01-05", "2020-01-01", "2020-01-07", "2020-01-01"],
                         "last_date": ["2020-01-04", "2020-01-10", "2020-01-05", "2020-01-10", "2020-01-10"]})


def test_security_master_links_and_never_joins_ambiguous():
    sm = pit.security_master(cont(), cms())
    sid = dict(zip(sm.symbol, sm.security_id))
    assert sid["OLD"] == sid["NEW"]
    assert sid["AMB1"] != sid["AMB2"]
    st = dict(zip(sm.symbol, sm.mapping_status))
    assert st["AMB1"] == st["AMB2"] == "ambiguous_unresolved_not_joined" and st["OLD"] == "linked"


def test_resolver_is_as_of():
    sm = pit.security_master(cont(), cms())
    sp = pit.symbol_spells(cont(), sm)
    sid = pit.resolve(sp, "OLD", "2020-01-03")
    assert sid is not None and pit.resolve(sp, "NEW", "2020-01-03") is None      # no future symbol name
    assert pit.resolve(sp, "NEW", "2020-01-06") == sid
    assert pit.symbol_on(sp, sid, "2020-01-03") == "OLD" and pit.symbol_on(sp, sid, "2020-01-08") == "NEW"
    assert pit.resolve(sp, "OLD", "2020-01-06") is None


def test_universe_statuses_and_no_invented_dates():
    obs = pd.DataFrame({"date": ["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-04"], "symbol": ["X", "X", "X", "X"],
                        "series": ["EQ", "EQ", "EQ", "BE"]})
    spells, daily = pit.cm_universe(obs, S, {("2020-01-03", "X", "EQ")}, {}, set())
    eq = spells[spells.series == "EQ"].iloc[0]
    assert eq.first_observed == "2020-01-02" and eq.last_observed == "2020-01-06" and eq.listing_date is None
    d = dict(zip(zip(daily.date, daily.series), daily.status))
    assert d[("2020-01-03", "EQ")] == "quarantined_row"
    assert d[("2020-01-04", "EQ")] == "absent_traded_other_series"
    assert d[("2020-01-05", "EQ")] == "absent_unknown_reason"
    assert eq.end_reason == "ended_reason_unknown"       # not called delisted without evidence


def test_membership_effective_vs_known():
    mem = pd.DataFrame({"index": ["N"] * 2, "symbol": ["A", "B"], "isin": ["", ""], "effective_start": ["2020-01-01", "2020-01-06"],
                        "effective_end_exclusive": ["2020-01-06", ""], "start_event": ["coverage_start", "inclusion"],
                        "start_announcement_date": ["", "2020-01-02"], "available_for_backtest_from": ["", "2020-01-03"],
                        "end_announcement_date": ["2020-01-02", ""], "end_information_available_session": ["2020-01-03", ""],
                        "start_release_pdf": ["", "p"], "start_release_sha256": ["", "h"], "end_release_pdf": ["p", ""],
                        "end_release_sha256": ["h", ""], "start_revision_pdf": ["", ""], "end_revision_pdf": ["", ""],
                        "validation_status": ["ok", "ok"], "renamed_from_or_to": ["", ""]})
    mem.loc[0, "isin"] = "INE000A01011"
    t = pit.membership_table(mem, S)
    assert t.isin_.iloc[0] == "INE000A01011" if "isin_" in t else t["isin"].iloc[0] == "INE000A01011"
    assert pit.members_on(t, "2020-01-05") == {"A"} and pit.members_on(t, "2020-01-06") == {"B"}
    assert t.loc[t.symbol == "A", "effective_date"].iloc[0] is None     # coverage start is not an inclusion date
    try:
        pit.known_members(t, "2019-12-31")
        assert False
    except ValueError:
        pass


def test_returns_never_across_gaps_or_missing():
    px = pd.DataFrame({"date": ["2020-01-01", "2020-01-02", "2020-01-04", "2020-01-05"], "symbol": ["X"] * 4, "series": ["EQ"] * 4,
                       "adjusted_close": [10.0, 11.0, 12.0, np.nan]})
    r = pit.returns(px, S)
    st = list(r.return_status)
    assert st == ["first_observation", "ok", "gap_missing_sessions", "missing_price"]
    assert r.ret.notna().sum() == 1 and abs(r.ret.iloc[1] - 0.1) < 1e-12
    assert pit.multi_session_return(r, "X", "EQ", "2020-01-01", "2020-01-04") is None
    assert abs(pit.multi_session_return(r, "X", "EQ", "2020-01-01", "2020-01-02") - 0.1) < 1e-12


def test_returns_excluded_event_dates():
    px = pd.DataFrame({"date": S[:3], "symbol": ["X"] * 3, "series": ["EQ"] * 3, "adjusted_close": [10.0, 5.0, 5.5]})
    ex = pd.DataFrame({"symbol": ["X"], "date": ["2020-01-02"], "reason": ["OI-CA-003"]})
    r = pit.returns(px, S, excluded_event_dates=ex)
    assert r.return_status.iloc[1] == "excluded:OI-CA-003" and np.isnan(r.ret.iloc[1])


def test_lot_on_uses_range_not_current():
    lots = pd.DataFrame({"symbol": ["X", "X"], "expiry": ["2020-02-27"] * 2, "instrument": ["FUT"] * 2,
                         "from_date": ["2020-01-01", "2020-01-06"], "to_date": ["2020-01-05", "2020-02-27"], "lot_size": ["100", "50"],
                         "verification_status": ["derived_unverified", "verified_published"]})
    assert pit.lot_on(lots, "X", "2020-02-27", "FUT", "2020-01-03") == (100, "derived_unverified")
    assert pit.lot_on(lots, "X", "2020-02-27", "FUT", "2020-01-07") == (50, "verified_published")
    assert pit.lot_on(lots, "X", "2020-03-26", "FUT", "2020-01-07") == (None, "unavailable")


def test_ca_events_as_of_and_no_invented_dates():
    cls = pd.DataFrame({"nse_row": [2, 3], "symbol": ["X", "Y"], "isin": ["", ""], "exDate": ["03-Jan-2020", "08-Jan-2020"],
                        "subject": ["Bonus 1:1", "Dividend"], "v2_in_scope": ["True", "False"], "v2_components": ["{}", "{}"], "v2_reason": ["", ""]})
    fa = pd.DataFrame({"symbol": ["X"], "ex_date": ["2020-01-03"], "isin": [""], "record_date": [""], "factor": ["0.5"],
                       "status": ["applied:boundary_consistent"], "applied": ["True"], "apply_symbols": ["X"], "ex_session": ["2020-01-03"],
                       "version": ["6C-2"], "parser_version": ["stage1-parser-v2"]})
    ev = pit.ca_events(cls, fa, "2026-12-09")
    assert ev.announcement_date.isna().all() and ev.available_timestamp.isna().all()
    assert list(pit.events_known_as_of(ev, "2020-01-05").symbol) == ["X"]
    assert ev.set_index("symbol").loc["X", "stage1_status"] == "applied"


def test_factor_product_matches_convention():
    fa = pd.DataFrame({"applied": ["True", "True", "False"], "apply_symbols": ["X|Y", "X", "X"], "ex_session": ["2020-01-05", "2020-01-08", "2020-01-02"],
                       "factor": ["0.5", "0.1", "0.2"]})
    sd = pd.DataFrame({"symbol": ["X", "X", "X", "Y"], "date": ["2020-01-04", "2020-01-05", "2020-01-08", "2020-01-04"]})
    assert np.allclose(pit.factor_product(fa, sd), [0.05, 0.1, 1.0, 0.5])


def test_eligibility_spells_break_on_absence():
    fd = pd.DataFrame({"symbol": ["X"] * 4, "date": ["2020-01-01", "2020-01-02", "2020-01-05", "2020-01-06"]})
    sp = pit.eligibility_spells(fd, S)
    assert list(zip(sp.first_session, sp.last_session)) == [("2020-01-01", "2020-01-02"), ("2020-01-05", "2020-01-06")]
    assert sp.announcement_date.isna().all()
