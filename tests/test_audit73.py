"""Phase 7-1.3 OI-CA-014 audit: synthetic cases for every decision path, factor application checks, no joining, no
change to inputs, determinism. The audit reader (tools/audit73.py) is independent of repair_6c; the fixture's adjusted
prices are built here by a third, minimal implementation of the 6C convention."""
import copy, hashlib, io, math, os, sys
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import audit73 as A

S = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2012-01-02", periods=80)]
OLD = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2010-01-04", periods=60)]   # pre-ISIN period


def nse_date(d):
    return pd.Timestamp(d).strftime("%d-%b-%Y")


def build():
    cm, sc, ca, fa, cont = [], [], [], [], []

    def trade(sym, days, isin, close=100.0, series="EQ"):
        for i, d in enumerate(days):
            cm.append({"date": d, "symbol": sym, "series": series, "isin": isin(i, d) if callable(isin) else isin,
                       "close": close(i, d) if callable(close) else close, "volume": 1000.0})

    def event(sym, ex, isin, subject, factor, extras, pre, applied=True):
        ca.append({"symbol": sym, "series": "EQ", "subject": subject, "exDate": nse_date(ex), "recDate": "", "comp": f"{sym} LTD",
                   "isin": isin, "faceVal": "", "caBroadcastDate": ""})
        fa.append({"symbol": sym, "ex_date": ex, "isin": isin, "factor": factor, "applied": str(applied),
                   "status": "applied:boundary_consistent" if applied else "not_applied:boundary_inconsistent",
                   "apply_symbols": "|".join(sorted({sym} | set(extras))), "ex_session": ex, "pre_session": pre,
                   "pre_close": "", "ex_close": "", "residual_move_after_factor": "", "derivation": ""})

    def rec(o, n, eff, line):
        sc.append({"nse_line": line, "company": f"{n} LTD", "old": o, "new": n, "eff_raw": nse_date(eff), "effective": eff})

    split = "Face Value Split (Sub-Division) - From Rs 10/- Per Share To Rs 5/- Per Share"
    # 1 exact ISIN, NSE record agrees with trading -> APPROVE (extra ends before the event: level-only)
    trade("OLDA", S[0:20], "INE00AAA0011"); trade("NEWA", S[20:80], "INE00AAA0011", lambda i, d: 100.0 if d < S[40] else 50.0)
    rec("OLDA", "NEWA", S[20], 2); event("NEWA", S[40], "INE00AAA0011", split, 0.5, ["OLDA"], S[39])
    # 2 ISIN mismatch: OLDB carried the event ISIN early (so 6C-2 picked it up) but a different issuer's ISIN at the handover -> REJECT
    trade("OLDB", S[0:20], lambda i, d: "INE00CCC0011" if i < 5 else "INE00BBB0011"); trade("NEWB", S[20:80], "INE00CCC0011")
    event("NEWB", S[40], "INE00CCC0011", split, 0.5, ["OLDB"], S[39])
    # 3 missing historical ISIN (pre-2011, CM has no ISIN) -> HOLD
    trade("OLDC", OLD[0:20], ""); trade("NEWC", OLD[20:60], "")
    rec("OLDC", "NEWC", OLD[20], 3); event("NEWC", OLD[40], "INE00DDC0011", split, 0.5, ["OLDC"], OLD[39])
    # 4 ISIN change around the event, extra symbol trades across the ex-session -> APPROVE, HIGH materiality
    trade("OLDD", S[0:50], lambda i, d: "INE00DDD0019" if d < S[40] else "INE00DDD0027", lambda i, d: 100.0 if d < S[40] else 20.0)
    trade("NEWD", S[50:80], "INE00DDD0027", 20.0)
    rec("OLDD", "NEWD", S[50], 4); event("NEWD", S[40], "INE00DDD0027", "Bonus 4:1", 0.2, ["OLDD"], S[39])
    # 5 ambiguous continuity: both symbols trade on the same dates with the same ISIN -> HOLD
    trade("OLDE", S[0:30], "INE00EEE0011"); trade("NEWE", S[10:80], "INE00EEE0011")
    rec("OLDE", "NEWE", S[10], 5); event("NEWE", S[40], "INE00EEE0011", split, 0.5, ["OLDE"], S[39])
    # 6 NSE effective date inconsistent with trading -> HOLD
    trade("OLDF", S[0:20], "INE00FFF0011"); trade("NEWF", S[20:80], "INE00FFF0011")
    rec("OLDF", "NEWF", S[45], 6); event("NEWF", S[60], "INE00FFF0011", split, 0.5, ["OLDF"], S[59])
    # 7 ISIN handover clean, no NSE record -> REQUIRES_ADDITIONAL_SOURCE
    trade("OLDG", S[0:20], "INE00GGG0011"); trade("NEWG", S[20:80], "INE00GGG0011")
    event("NEWG", S[40], "INE00GGG0011", split, 0.5, ["OLDG"], S[39])
    # 8 multiple symbols sharing the event ISIN, chained by NSE records -> both APPROVE
    trade("H1", S[0:10], "INE00HHH0011"); trade("H2", S[10:20], "INE00HHH0011"); trade("NEWH", S[20:80], "INE00HHH0011")
    rec("H1", "H2", S[10], 7); rec("H2", "NEWH", S[20], 8); event("NEWH", S[40], "INE00HHH0011", split, 0.5, ["H1", "H2"], S[39])
    # 9 factor text disagrees with the table -> HOLD (R2)
    trade("OLDJ", S[0:20], "INE00JJJ0011"); trade("NEWJ", S[20:80], "INE00JJJ0011")
    rec("OLDJ", "NEWJ", S[20], 9); event("NEWJ", S[40], "INE00JJJ0011", "Bonus 1:1", 0.2, ["OLDJ"], S[39])
    # 10 wrong factor application in the adjusted table (one row corrupted below) -> HOLD (R2)
    trade("OLDK", S[0:20], "INE00KKK0011"); trade("NEWK", S[20:80], "INE00KKK0011")
    rec("OLDK", "NEWK", S[20], 10); event("NEWK", S[40], "INE00KKK0011", split, 0.5, ["OLDK"], S[39])
    # 11 extra symbol starts after the event: no row scaled -> materiality NONE
    trade("NEWL", S[0:30], "INE00LLL0011"); trade("LATEL", S[30:80], "INE00LLL0011")
    rec("NEWL", "LATEL", S[30], 11); event("NEWL", S[10], "INE00LLL0011", split, 0.5, ["LATEL"], S[9])
    # 12 not applied event: listed in the population but not audited
    trade("OLDM", S[0:20], "INE00MMM0011"); trade("NEWM", S[20:80], "INE00MMM0011")
    event("NEWM", S[40], "INE00MMM0011", split, 0.5, ["OLDM"], S[39], applied=False)
    # 13 crossing pair where the event symbol also trades on the ex-session with a different ISIN -> REJECT
    trade("OLDN", S[0:60], "INE00NNN0011"); trade("NEWN", S[30:80], lambda i, d: "INE00NNN0011" if i == 0 else "INE00NNP0011")
    event("NEWN", S[40], "INE00NNN0011", split, 0.5, ["OLDN"], S[39])

    cm = pd.DataFrame(cm)
    fa = pd.DataFrame(fa)
    ca = pd.DataFrame(ca)
    ca["nse_row"] = range(2, len(ca) + 2)
    cont = pd.DataFrame([{"old_symbol": r["old"], "new_symbol": r["new"], "status": "ambiguous:nse_record_no_isin_continuity",
                          "join_histories": "False"} for r in sc], columns=["old_symbol", "new_symbol", "status", "join_histories"])
    adj = make_adjusted(cm, fa)
    k = adj.index[(adj.symbol == "OLDK")][3]
    adj.loc[k, "adj_factor"] = 0.25
    sessions = sorted(set(S) | set(OLD))
    holders = A.isin_holders_from_cm(cm)
    sc = pd.DataFrame(sc)
    return {"factors": fa.astype(str), "continuity": cont, "nse_ca": ca, "nse_ca_sha256": "x" * 64, "symchg": sc,
            "namechg": pd.DataFrame({"NCH_SYMBOL": ["NEWA"], "NCH_PREV_NAME": ["A OLD"], "NCH_NEW_NAME": ["A NEW"], "NCH_DT": ["01-Jan-2012"]}),
            "isin_changes": pd.DataFrame(columns=["old_symbol", "new_symbol", "isin", "old_last", "new_first"]),
            "delisted": pd.DataFrame({"SYMBOL": ["OLDB"]}), "cm": cm, "adj": adj, "sessions": sessions, "holders": holders,
            "published": published(fa)}


def make_adjusted(cm, fa):
    """Minimal third implementation of the 6C convention: rows before ex_session x factor, volume / factor."""
    a = cm.copy()
    a["adj_factor"] = 1.0
    for r in fa[fa.applied == "True"].itertuples():
        for s in r.apply_symbols.split("|"):
            m = (a.symbol == s) & (a.date < r.ex_session)
            a.loc[m, "adj_factor"] = a.loc[m, "adj_factor"] * float(r.factor)
    a["adj_close"] = a.close * a.adj_factor
    a["adj_volume"] = a.volume / a.adj_factor
    return a


def published(fa):
    rows = []
    for r in fa.itertuples():
        for x in r.apply_symbols.split("|"):
            if x != r.symbol:
                rows.append({"event_symbol": r.symbol, "ex_date": r.ex_date, "extra_symbol": x, "applied": r.applied,
                             "extra_symbol_rows_before_ex_session": "0", "factor_scales_extra_symbol_rows": "False"})
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def res():
    inp = build()
    out, summ = A.run_audit(inp)
    return inp, out, summ


def dec(out, pid):
    D = out["02_pair_by_pair_decisions.csv"]
    return D[D.pair_id == pid].iloc[0]


def P(ev, ex, x):
    return A.pair_id(ev, ex, x)


def test_exact_isin_with_historical_support_approves(res):
    _, out, _ = res
    r = dec(out, P("NEWA", S[40], "OLDA"))
    assert r.decision == "APPROVE_ADJUSTMENT_LINK" and r.rule == "R3" and r.confidence == "HIGH"
    assert r.materiality == "MEDIUM" and r.scenario == "extra_symbol_ends_before_ex_session"
    assert bool(r.separate_6c_decision_required)


def test_isin_mismatch_rejects(res):
    _, out, _ = res
    r = dec(out, P("NEWB", S[40], "OLDB"))
    assert r.decision == "REJECT_ADJUSTMENT_LINK" and r.rule == "R1"
    assert "different issuers" in r.contradicting_evidence


def test_missing_historical_isin_holds(res):
    _, out, _ = res
    r = dec(out, P("NEWC", OLD[40], "OLDC"))
    assert r.decision == "HOLD_INSUFFICIENT_EVIDENCE" and r.confidence == "LOW"
    assert "no contemporaneous CM ISIN" in r.contradicting_evidence
    I = out["03_historical_isin_evidence.csv"]
    assert (I[I.pair_id == r.pair_id].evidence_nature.str.startswith("none")).all()


def test_isin_change_around_event_crossing(res):
    _, out, _ = res
    r = dec(out, P("NEWD", S[40], "OLDD"))
    assert r.scenario == "crossing_ex_session" and r.materiality == "HIGH"
    assert r.decision == "APPROVE_ADJUSTMENT_LINK"
    I = out["03_historical_isin_evidence.csv"]
    x = I[(I.pair_id == r.pair_id) & (I.symbol == "OLDD")].iloc[0]
    assert bool(x.isin_changed_around_event) and x.isin_before == "INE00DDD0019" and x.isin_on_ex_session == "INE00DDD0027"
    M = out["05_adjustment_impact.csv"]
    m = M[M.pair_id == r.pair_id].iloc[0]
    assert m.returns_changed_within_symbol == 1 and m.rows_scaled == 40


def test_ambiguous_continuity_overlap_holds(res):
    _, out, _ = res
    r = dec(out, P("NEWE", S[40], "OLDE"))
    assert r.decision == "HOLD_INSUFFICIENT_EVIDENCE"
    assert "traded on 20 same dates" in r.contradicting_evidence


def test_symbol_change_date_inconsistent_with_trading_holds(res):
    _, out, _ = res
    r = dec(out, P("NEWF", S[60], "OLDF"))
    assert r.decision == "HOLD_INSUFFICIENT_EVIDENCE" and r.rule == "R5"
    assert "inconsistent with trading" in r.contradicting_evidence
    assert "disagree with the trading dates" in r.unresolved_question


def test_shared_isin_alone_never_approves(res):
    _, out, _ = res
    r = dec(out, P("NEWG", S[40], "OLDG"))
    assert r.decision == "REQUIRES_ADDITIONAL_SOURCE" and r.rule == "R4"
    D = out["02_pair_by_pair_decisions.csv"]
    for t in D[D.decision == "APPROVE_ADJUSTMENT_LINK"].rule_trace:
        assert '"nse_record_all_links_timing_ok": true' in t


def test_multiple_symbols_share_event_isin(res):
    _, out, _ = res
    a, b = dec(out, P("NEWH", S[40], "H1")), dec(out, P("NEWH", S[40], "H2"))
    assert a.chain == "H1 -> H2 -> NEWH" and a.chain_basis == "nse_symbolchange_path"
    assert a.decision == b.decision == "APPROVE_ADJUSTMENT_LINK"
    I = out["03_historical_isin_evidence.csv"]
    assert "H2" in I[(I.pair_id == a.pair_id) & (I.symbol == "H1")].other_symbols_with_event_isin.iloc[0]


def test_factor_text_disagreement_holds(res):
    _, out, _ = res
    r = dec(out, P("NEWJ", S[40], "OLDJ"))
    assert r.decision == "HOLD_INSUFFICIENT_EVIDENCE" and r.rule == "R2"
    C = out["04_corporate_action_source_evidence.csv"]
    c = C[C.pair_id == r.pair_id].iloc[0]
    assert c.independent_event_factor == 0.5 and not c.event_factor_agrees_6c2


def test_correct_and_incorrect_factor_application(res):
    _, out, _ = res
    M = out["05_adjustment_impact.csv"]
    good = M[M.pair_id == P("NEWA", S[40], "OLDA")].iloc[0]
    assert good.adj_factor_mismatch_rows_symbol == 0 and good.adj_volume_mismatch_rows_symbol == 0 and good.interval_ok
    assert good.rows_scaled == 20 and good.first_scaled_date == S[0] and good.last_scaled_date == S[19]
    assert math.isclose(good.relative_level_diff, -0.5) and math.isclose(good.level_diff_last_scaled_row, -50.0)
    bad = M[M.pair_id == P("NEWK", S[40], "OLDK")].iloc[0]
    assert bad.adj_factor_mismatch_rows_symbol == 1 and bad.adj_close_mismatch_rows_symbol == 1 and bad.adj_volume_mismatch_rows_symbol == 1
    assert dec(out, P("NEWK", S[40], "OLDK")).rule == "R2"


def test_zero_rows_scaled_is_not_material(res):
    _, out, _ = res
    r = dec(out, P("NEWL", S[10], "LATEL"))
    assert r.materiality == "NONE" and r.rows_scaled == 0 and r.scenario == "no_rows_scaled"


def test_event_symbol_trading_with_other_isin_at_ex_rejects(res):
    _, out, _ = res
    r = dec(out, P("NEWN", S[40], "OLDN"))
    assert r.decision == "REJECT_ADJUSTMENT_LINK"


def test_population_and_reconciliation(res):
    inp, out, summ = res
    rc = summ["reconciliation"]
    assert rc["applied_pairs"] == 13 and rc["not_applied_pairs"] == [P("NEWM", S[40], "OLDM")]
    assert rc["pairs_missing_from_rebuild"] == [] and rc["pairs_not_in_published"] == []
    D = out["02_pair_by_pair_decisions.csv"]
    assert D.pair_id.is_unique and len(D) == 13 and set(D.decision) <= set(A.DECISIONS)
    # the pre-2011 extra symbol has no CM ISIN: the rebuild of apply_symbols must flag it, not silently agree
    R = out["00_apply_symbols_rebuild_mismatches.csv"]
    assert "NEWC" in set(R.event_symbol)
    assert rc["row_event_pairs"] == int(out["05_adjustment_impact.csv"].rows_scaled.sum())
    U = out["06_unresolved_evidence_register.csv"]
    assert set(U.pair_id) == set(D[D.decision != "APPROVE_ADJUSTMENT_LINK"].pair_id)


def _h(df):
    return hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()


def test_no_joining_and_inputs_unchanged():
    inp = build()
    before = {k: _h(v) for k, v in inp.items() if isinstance(v, pd.DataFrame)}
    out, _ = A.run_audit(inp)
    assert before == {k: _h(v) for k, v in inp.items() if isinstance(v, pd.DataFrame)}
    # no output carries a price series: only audit tables, no adjusted/raw price columns per date
    for name, df in out.items():
        assert not {"adj_close", "close", "adj_open"} & set(df.columns), name
    src = open(A.__file__).read()
    for forbidden in ("to_parquet", "create_commit", "join_histories = ", "symbol_continuity.csv\")", "return_exclusion"):
        assert forbidden not in src


def test_k1_2_untouched():
    from research import pit
    assert pit.K1_RULE_VERSION == "K1-2" and pit.APPLYING_MAPPINGS == ("event_symbol", "linked_by_approved_continuity", "shared_isin_not_continuous")


def test_deterministic():
    a, sa = A.run_audit(build())
    b, sb = A.run_audit(build())
    for k in a:
        assert a[k].to_csv(index=False) == b[k].to_csv(index=False), k
    assert sa == sb


def test_independent_parser():
    assert A.independent_factor("Bonus 1:1")[0] == 0.5
    assert A.independent_factor("Bon 3:2")[0] == pytest.approx(0.4)
    assert A.independent_factor("Face Value Split (Sub-Division) - From Rs 10/- Per Share To Re 1/- Per Share")[0] == pytest.approx(0.1)
    assert A.independent_factor("Bonus 1:1 || Face Value Split (Sub-Division) - From Rs 10/- Per Share To Rs 2/- Per Share")[0] == pytest.approx(0.1)
    assert A.independent_factor("Bonus issue of preference shares 1:1")[0] is None
    assert A.isin_relation("INE00DDD0019", "INE00DDD0027") == "same_issuer_equity"
    assert A.isin_relation("INE00DDD0019", "") == "missing" and A.different_issuer("INE00BBB0011", "INE00CCC0011")
