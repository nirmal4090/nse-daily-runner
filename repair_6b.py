"""Phase 6B audit (read-only): corporate actions, extreme CM moves, symbol changes, F&O eligibility, survivorship.

  python repair_6b.py cm      NSE base-price adjustments (prev_close vs the previous session's close), the 3,494 extreme moves,
                              ISIN-based symbol changes and ISIN changes, CM universe survivorship statistics
  python repair_6b.py fo      point-in-time F&O stock eligibility spells from the F&O bhavcopy; the 4 early-ended contracts
  python repair_6b.py probe   reachability of NSE / Nifty Indices public sources (evidence only; status and row counts)
Outputs: repair/06b_audit/ (one commit per job). Raw files and unified data are not changed. Logs print counts only.
"""
import glob, hashlib, io, json, os, sys, time
from collections import Counter
from fractions import Fraction
import pandas as pd
from huggingface_hub import snapshot_download, CommitOperationAdd
import hf_sync
from repair_fo import retry

HF = "repair/06b_audit"
OUT = "b6"
FLAGS = "integrity_report/final/audit/flagged_records.csv"
EARLY = [("AIRDECCAN", "2008-12-25"), ("JSTAINLESS", "2008-12-25"), ("AKRUTI", "2009-04-30"), ("PVR", "2023-06-29")]


def dl(local, patterns):
    return retry(snapshot_download, hf_sync.repo_id(), repo_type="dataset", token=hf_sync.api.token, local_dir=local, allow_patterns=patterns)


def commit(files, msg):
    retry(hf_sync.api.create_commit, hf_sync.repo_id(), repo_type="dataset", commit_message=msg,
          operations=[CommitOperationAdd(path_in_repo=f"{HF}/{os.path.relpath(f, OUT)}", path_or_fileobj=f) for f in files])


def nearest_ratio(x, tol=0.01):
    """Closest n/m with n, m <= 20 (split / bonus / consolidation factors)."""
    if not x or x <= 0:
        return ""
    f = Fraction(x).limit_denominator(20)
    return f"{f.numerator}/{f.denominator}" if abs(float(f) / x - 1) <= tol and f.numerator <= 20 else ""


def cm():
    local = dl("/tmp/cm", ["cm_unified/cm_*.parquet", "fo_unified/coverage.csv", FLAGS])
    cols = ["date", "symbol", "series", "isin", "open", "high", "low", "close", "prev_close", "volume"]
    df = pd.concat([pd.read_parquet(f, columns=cols) for f in sorted(glob.glob(f"{local}/cm_unified/cm_*.parquet"))], ignore_index=True)
    df["date"] = df.date.astype(str).str[:10]
    sessions = sorted(df.date.unique())
    sidx = {d: i for i, d in enumerate(sessions)}
    df["si"] = df.date.map(sidx)
    df = df.sort_values(["symbol", "series", "date"]).reset_index(drop=True)
    g = df.groupby(["symbol", "series"], sort=False)
    df["p_date"], df["p_close"], df["p_si"] = g.date.shift(1), g.close.shift(1), g.si.shift(1)
    df["n_close"] = g.close.shift(-1)
    df["gap_sessions"] = df.si - df.p_si
    os.makedirs(OUT, exist_ok=True)
    out, files = {"cm_rows": len(df), "sessions": len(sessions), "first": sessions[0], "last": sessions[-1]}, []

    # 1. NSE base-price adjustments: prev_close on day t differs from the same symbol/series close on its previous row
    m = (df.p_close > 0) & (df.prev_close > 0) & ((df.prev_close / df.p_close - 1).abs() > 0.005)
    ev = df[m].copy()
    ev["factor_prev_over_base"] = (ev.p_close / ev.prev_close).round(6)
    ev["nearest_ratio"] = ev.factor_prev_over_base.map(nearest_ratio)
    ev["consecutive_session"] = ev.gap_sessions == 1
    ev["kind"] = ev.apply(lambda r: "split_or_bonus_like" if r.factor_prev_over_base > 1.05 and r.nearest_ratio else
                          ("consolidation_like" if r.factor_prev_over_base < 0.95 and r.nearest_ratio else
                           ("small_adjustment_lt_5pct (rights/dividend/other)" if abs(r.factor_prev_over_base - 1) < 0.05 else "other_ratio")), axis=1)
    ev[["date", "symbol", "series", "isin", "p_date", "p_close", "prev_close", "factor_prev_over_base", "nearest_ratio", "kind",
        "gap_sessions", "close"]].to_csv(f"{OUT}/cm_base_price_adjustments.csv", index=False)
    files.append(f"{OUT}/cm_base_price_adjustments.csv")
    comparable = int(((df.p_close > 0) & (df.prev_close > 0)).sum())
    out["base_adjustment"] = {
        "rows_comparable": comparable, "prev_close_equals_previous_close_within_0.5pct": comparable - len(ev),
        "events": len(ev), "events_consecutive_session": int(ev.consecutive_session.sum()),
        "by_kind": ev.kind.value_counts().astype(int).to_dict(),
        "by_year": ev.date.str[:4].value_counts().sort_index().astype(int).to_dict(),
        "top_ratios": ev.nearest_ratio.replace("", "none").value_counts().head(15).astype(int).to_dict()}

    # 2. the extreme moves flagged in Phase 2 (close vs NSE prev_close > 50%)
    fl = pd.read_csv(f"{local}/{FLAGS}", dtype=str, keep_default_na=False)
    fl = fl[fl.check == "extreme_price_change"]
    fc = fl[fl.dataset == "cm_bhav"].copy()
    fc[["symbol", "series"]] = fc.record_key.str.split("|", n=1, expand=True)
    x = fc.merge(df, on=["date", "symbol", "series"], how="left", suffixes=("_flag", ""))
    other_series = set(zip(df.symbol, df.date))

    def cls(r):
        if pd.isna(r.close):
            return "not_found_in_cm_unified"
        if pd.isna(r.p_close):
            return "first_row_of_symbol_series (listing, relisting or series start)"
        if r.gap_sessions > 5:
            return "resumed_after_gap_gt_5_sessions"
        if r.prev_close > 0 and abs(r.prev_close / r.p_close - 1) > 0.005:
            return "nse_base_price_adjusted_on_this_day"
        if abs(r.close - r.prev_close) <= 0.10 + 1e-9:
            return "low_price_tick (move <= Rs 0.10)"
        if pd.notna(r.n_close) and r.prev_close > 0 and abs(r.n_close / r.prev_close - 1) <= 0.10:
            return "spike_reverted_next_session (possible error)"
        return "sustained_move"
    x["outcome"] = x.apply(cls, axis=1)
    x["move_vs_prev_close"] = (x.close / x.prev_close - 1).round(4)
    x["ohlc_consistent"] = (x.low <= x[["open", "close"]].min(axis=1)) & (x.high >= x[["open", "close"]].max(axis=1))
    x[["date", "symbol", "series", "isin", "open", "high", "low", "close", "prev_close", "p_date", "p_close", "gap_sessions",
       "n_close", "volume", "move_vs_prev_close", "ohlc_consistent", "outcome"]].to_csv(f"{OUT}/cm_extreme_moves_classified.csv", index=False)
    files.append(f"{OUT}/cm_extreme_moves_classified.csv")
    fi = fl[fl.dataset != "cm_bhav"]
    fi[["dataset", "date", "record_key", "value", "expected_or_context"]].to_csv(f"{OUT}/index_extreme_moves.csv", index=False)
    files.append(f"{OUT}/index_extreme_moves.csv")
    out["extreme"] = {"flags_total": len(fl), "cm_flags": len(fc), "index_flags": len(fi),
                      "cm_outcome": x.outcome.value_counts().astype(int).to_dict(),
                      "cm_by_year": x.date.str[:4].value_counts().sort_index().astype(int).to_dict(),
                      "cm_up_vs_down": {"up": int((x.move_vs_prev_close > 0).sum()), "down": int((x.move_vs_prev_close < 0).sum())},
                      "cm_ohlc_inconsistent": int((~x.ohlc_consistent & x.close.notna()).sum()),
                      "cm_series": x.series.value_counts().head(8).astype(int).to_dict(),
                      "index_flag_dates": fi.record_key.value_counts().astype(int).to_dict()}

    # 3. symbol changes and ISIN changes (ISIN published from July 2011)
    e = df[(df.isin.fillna("") != "") & (df.series == "EQ")][["date", "symbol", "isin"]]
    first_last = e.groupby(["isin", "symbol"]).date.agg(["min", "max"]).reset_index()
    multi = first_last[first_last.groupby("isin").symbol.transform("nunique") > 1].sort_values(["isin", "min"])
    ch = []
    for isin, gg in multi.groupby("isin"):
        rows = gg.to_dict("records")
        for a, b in zip(rows, rows[1:]):
            ch.append({"isin": isin, "old_symbol": a["symbol"], "old_last": a["max"], "new_symbol": b["symbol"], "new_first": b["min"],
                       "overlap": a["max"] >= b["min"]})
    sc = pd.DataFrame(ch)
    sc.to_csv(f"{OUT}/symbol_changes_by_isin.csv", index=False)
    fl2 = e.groupby(["symbol", "isin"]).date.agg(["min", "max"]).reset_index()
    im = fl2[fl2.groupby("symbol").isin.transform("nunique") > 1].sort_values(["symbol", "min"])
    ic = []
    for sym, gg in im.groupby("symbol"):
        rows = gg.to_dict("records")
        for a, b in zip(rows, rows[1:]):
            ic.append({"symbol": sym, "old_isin": a["isin"], "old_last": a["max"], "new_isin": b["isin"], "new_first": b["min"]})
    icd = pd.DataFrame(ic)
    if len(icd) and len(ev):
        evk = set(zip(ev.symbol, ev.date))
        icd["base_adjusted_on_new_first"] = [(s, d) in evk for s, d in zip(icd.symbol, icd.new_first)]
    icd.to_csv(f"{OUT}/isin_changes_by_symbol.csv", index=False)
    files += [f"{OUT}/symbol_changes_by_isin.csv", f"{OUT}/isin_changes_by_symbol.csv"]
    out["symbol_isin"] = {"eq_rows_with_isin": len(e), "isins_with_more_than_one_symbol": int(multi.isin.nunique()),
                          "symbol_changes": len(sc), "symbol_changes_overlapping_dates": int(sc.overlap.sum()) if len(sc) else 0,
                          "symbols_with_isin_change": int(im.symbol.nunique()), "isin_changes": len(icd),
                          "isin_change_with_base_adjustment_same_day": int(icd.base_adjusted_on_new_first.sum()) if "base_adjusted_on_new_first" in icd else 0}

    # 4. survivorship: does the CM universe keep companies that stopped trading?
    eq = df[df.series.isin(["EQ", "BE", "BZ"])]
    last = eq.groupby("symbol").date.max()
    first = eq.groupby("symbol").date.min()
    yrs = sorted({d[:4] for d in sessions})
    surv = []
    for y in yrs:
        traded = eq[eq.date.str[:4] == y].symbol.unique()
        surv.append({"year": y, "symbols_traded": len(traded), "of_which_stopped_trading_before_last_session": int((last[traded] < sessions[-1][:4] + "-01-01").sum()),
                     "first_seen_this_year": int((first[traded].str[:4] == y).sum()), "last_seen_this_year": int((last[traded].str[:4] == y).sum())})
    sv = pd.DataFrame(surv)
    sv.to_csv(f"{OUT}/cm_universe_by_year.csv", index=False)
    files.append(f"{OUT}/cm_universe_by_year.csv")
    out["survivorship"] = {"symbols_ever_eq_be_bz": int(last.size), "symbols_trading_in_last_year": int((last >= sessions[-1][:4] + "-01-01").sum()),
                           "symbols_stopped_before_last_year": int((last < sessions[-1][:4] + "-01-01").sum())}
    json.dump(out, open(f"{OUT}/cm_summary.json", "w"), indent=1, default=str)
    files.append(f"{OUT}/cm_summary.json")
    commit(files, "phase 6B audit: CM base-price adjustments, extreme moves, symbol/ISIN changes, survivorship")
    print(json.dumps(out, default=str))


def fo():
    local = dl("/tmp/fo", ["fo_unified/fo_*.parquet", "fo_unified/coverage.csv", "cm_unified/cm_20*.parquet"])
    cov = pd.read_csv(f"{local}/fo_unified/coverage.csv", dtype=str)
    sess = sorted(cov[pd.to_numeric(cov.rows, errors="coerce") > 0].date)
    sidx = {d: i for i, d in enumerate(sess)}
    parts = []
    for f in sorted(glob.glob(f"{local}/fo_unified/fo_*.parquet")):
        t = pd.read_parquet(f, columns=["date", "instrument", "symbol"])
        t = t[t.instrument.isin(["FUTSTK", "OPTSTK"])]
        t["date"] = t.date.astype(str).str[:10]
        parts.append(t.drop_duplicates())
    fo_ = pd.concat(parts, ignore_index=True)
    fut = fo_[fo_.instrument == "FUTSTK"][["symbol", "date"]].drop_duplicates()
    fut["si"] = fut.date.map(sidx)
    fut = fut.sort_values(["symbol", "si"])
    fut["new_spell"] = fut.groupby("symbol").si.diff().fillna(99) > 1
    fut["spell"] = fut.groupby("symbol").new_spell.cumsum()
    sp = fut.groupby(["symbol", "spell"]).agg(start=("date", "min"), end=("date", "max"), sessions=("date", "size")).reset_index()
    sp["active_at_last_session"] = sp.end == sess[-1]
    os.makedirs(OUT, exist_ok=True)
    sp.to_csv(f"{OUT}/fo_stock_eligibility_spells.csv", index=False)
    opt_only = set(fo_[fo_.instrument == "OPTSTK"].symbol) - set(fut.symbol)
    out = {"fo_stock_symbols_ever": int(sp.symbol.nunique()), "spells": len(sp), "symbols_with_more_than_one_spell": int((sp.groupby("symbol").size() > 1).sum()),
           "active_at_last_session": int(sp.active_at_last_session.sum()), "symbols_exited": int(sp.groupby("symbol").active_at_last_session.max().eq(False).sum()),
           "entries_by_year": sp.start.str[:4].value_counts().sort_index().astype(int).to_dict(),
           "exits_by_year": sp[~sp.active_at_last_session].end.str[:4].value_counts().sort_index().astype(int).to_dict(),
           "option_only_symbols": len(opt_only)}
    # the 4 early-ended contracts: F&O spell, CM trading around the date, ISIN / symbol continuity
    cm = pd.concat([pd.read_parquet(f, columns=["date", "symbol", "series", "isin", "close", "prev_close", "volume"])
                    for f in sorted(glob.glob(f"{local}/cm_unified/cm_20*.parquet"))], ignore_index=True)
    cm["date"] = cm.date.astype(str).str[:10]
    ev = []
    for sym, exp in EARLY:
        s = sp[sp.symbol == sym]
        c = cm[(cm.symbol == sym) & (cm.series == "EQ")].sort_values("date")
        isins = sorted(set(c.isin.dropna()) - {""})
        same_isin_other = sorted(set(cm[cm.isin.isin(isins) & (cm.symbol != sym)].symbol)) if isins else []
        ev.append({"symbol": sym, "labelled_expiry": exp, "fo_spells": "|".join(f"{a}..{b}" for a, b in zip(s.start, s.end)),
                   "cm_eq_first": c.date.min() if len(c) else "", "cm_eq_last": c.date.max() if len(c) else "",
                   "cm_rows_after_fo_end": int((c.date > s.end.max()).sum()) if len(s) and len(c) else "",
                   "isins": "|".join(isins), "other_symbols_same_isin": "|".join(same_isin_other)})
    pd.DataFrame(ev).to_csv(f"{OUT}/early_ended_contracts_evidence.csv", index=False)
    out["early_ended_rows"] = len(ev)
    json.dump(out, open(f"{OUT}/fo_summary.json", "w"), indent=1, default=str)
    commit([f"{OUT}/fo_stock_eligibility_spells.csv", f"{OUT}/early_ended_contracts_evidence.csv", f"{OUT}/fo_summary.json"],
           "phase 6B audit: F&O stock eligibility spells, early-ended contracts evidence")
    print(json.dumps(out, default=str))


def probe():
    import requests
    ua = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126 Safari/537.36",
          "Accept": "*/*", "Accept-Language": "en-US,en;q=0.9"}
    urls = {
        "nse_symbolchange": "https://nsearchives.nseindia.com/content/equities/symbolchange.csv",
        "nse_namechange": "https://nsearchives.nseindia.com/content/equities/namechange.csv",
        "nse_equity_list": "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv",
        "nse_delisted": "https://nsearchives.nseindia.com/content/equities/delisted.csv",
        "nse_suspended": "https://nsearchives.nseindia.com/content/equities/suspended.csv",
        "niftyindices_nifty50_current": "https://niftyindices.com/IndexConstituent/ind_nifty50list.csv",
        "niftyindices_nifty500_current": "https://niftyindices.com/IndexConstituent/ind_nifty500list.csv",
        "nse_fo_mktlots": "https://nsearchives.nseindia.com/content/fo/fo_mktlots.csv",
    }
    s = requests.Session()
    s.headers.update(ua)
    res, files = {}, []
    os.makedirs(f"{OUT}/probe", exist_ok=True)
    for k, u in urls.items():
        try:
            r = s.get(u, timeout=30)
            ok = r.status_code == 200 and len(r.content) > 50
            res[k] = {"status": r.status_code, "bytes": len(r.content), "lines": r.text.count("\n") if ok else 0}
            if ok:
                p = f"{OUT}/probe/{k}{os.path.splitext(u)[1]}"
                open(p, "wb").write(r.content)
                res[k]["sha256"] = hashlib.sha256(r.content).hexdigest()
                files.append(p)
        except Exception as e:
            res[k] = {"error": type(e).__name__}
        time.sleep(2)
    # NSE corporate-actions API (needs the home page cookie first)
    try:
        s.get("https://www.nseindia.com/", timeout=30)
        time.sleep(2)
        r = s.get("https://www.nseindia.com/api/corporates-corporateActions?index=equities&from_date=01-01-2024&to_date=31-01-2024",
                  headers={"Referer": "https://www.nseindia.com/companies-listing/corporate-filings-actions"}, timeout=30)
        j = r.json() if r.status_code == 200 else None
        res["nse_corporate_actions_api_jan2024"] = {"status": r.status_code, "records": len(j) if isinstance(j, list) else None}
        if isinstance(j, list):
            p = f"{OUT}/probe/nse_corporate_actions_2024-01.json"
            json.dump(j, open(p, "w"))
            files.append(p)
    except Exception as e:
        res["nse_corporate_actions_api_jan2024"] = {"error": type(e).__name__}
    res["retrieved_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    json.dump(res, open(f"{OUT}/probe/probe_summary.json", "w"), indent=1)
    files.append(f"{OUT}/probe/probe_summary.json")
    commit(files, "phase 6B audit: probe of public NSE / Nifty Indices sources (evidence only)")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "sha256"} if isinstance(v, dict) else v for k, v in res.items()}))


if __name__ == "__main__":
    {"cm": cm, "fo": fo, "probe": probe}[sys.argv[1]]()
