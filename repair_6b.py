"""Phase 6B audit (read-only): corporate actions, extreme CM moves, symbol changes, F&O eligibility, survivorship.

  python repair_6b.py cm      NSE base-price adjustments (prev_close vs the previous session's close), the 3,494 extreme moves,
                              ISIN-based symbol changes and ISIN changes, CM universe survivorship statistics
  python repair_6b.py fo      point-in-time F&O stock eligibility spells from the F&O bhavcopy; the 4 early-ended contracts
  python repair_6b.py probe   reachability of NSE / Nifty Indices public sources (evidence only; status and row counts)
Outputs: repair/06b_audit/ (one commit per job). Raw files and unified data are not changed. Logs print counts only.
"""
import glob, hashlib, json, os, sys, time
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
    e = df[(df["isin"].fillna("") != "") & (df.series == "EQ")][["date", "symbol", "isin"]]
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
    im = fl2[fl2.groupby("symbol")["isin"].transform("nunique") > 1].sort_values(["symbol", "min"])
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
    out["symbol_isin"] = {"eq_rows_with_isin": len(e), "isins_with_more_than_one_symbol": int(multi["isin"].nunique()),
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
        isins = sorted(set(c["isin"].dropna()) - {""})
        same_isin_other = sorted(set(cm[cm["isin"].isin(isins) & (cm.symbol != sym)].symbol)) if isins else []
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


def ca_fetch():
    """NSE corporate actions (equities), month by month 2000-01 .. now. Evidence copy under repair/06b_audit/sources/."""
    import requests
    s = requests.Session()
    s.headers.update({"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126 Safari/537.36",
                      "Accept": "application/json, text/plain, */*", "Accept-Language": "en-US,en;q=0.9",
                      "Referer": "https://www.nseindia.com/companies-listing/corporate-filings-actions"})

    def warm():
        s.get("https://www.nseindia.com/", timeout=30)
        time.sleep(2)
    warm()
    os.makedirs(f"{OUT}/sources/nse_corporate_actions", exist_ok=True)
    now = pd.Timestamp.utcnow()
    allrec, status, files = [], {}, []
    for y in range(2000, now.year + 1):
        yrec = []
        for mth in range(1, 13):
            a = pd.Timestamp(y, mth, 1)
            if a > now.tz_localize(None):
                break
            b = a + pd.offsets.MonthEnd(0)
            u = (f"https://www.nseindia.com/api/corporates-corporateActions?index=equities&from_date={a:%d-%m-%Y}&to_date={b:%d-%m-%Y}")
            j = None
            for attempt in range(4):
                try:
                    r = s.get(u, timeout=40)
                    if r.status_code == 200:
                        j = r.json()
                        break
                    warm()
                except Exception:
                    time.sleep(5 * (attempt + 1))
                    warm()
            status[f"{y}-{mth:02d}"] = len(j) if isinstance(j, list) else "failed"
            if isinstance(j, list):
                yrec += j
            time.sleep(1.5)
        p = f"{OUT}/sources/nse_corporate_actions/{y}.json"
        json.dump(yrec, open(p, "w"))
        files.append(p)
        allrec += yrec
    ca = pd.DataFrame(allrec)
    ca.to_csv(f"{OUT}/sources/nse_corporate_actions/all.csv", index=False)
    files.append(f"{OUT}/sources/nse_corporate_actions/all.csv")
    meta = {"retrieved_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "endpoint": "nseindia.com/api/corporates-corporateActions?index=equities",
            "records": len(ca), "months_failed": [k for k, v in status.items() if v == "failed"], "records_by_year": {},
            "columns": list(ca.columns), "sha256": {os.path.basename(f): hashlib.sha256(open(f, "rb").read()).hexdigest() for f in files}}
    if len(ca) and "exDate" in ca:
        ex = pd.to_datetime(ca.exDate, format="%d-%b-%Y", errors="coerce")
        meta["records_by_year"] = ex.dt.year.value_counts().sort_index().astype(int).to_dict()
        meta["exdate_unparsed"] = int(ex.isna().sum())
    json.dump(meta, open(f"{OUT}/sources/nse_corporate_actions/meta.json", "w"), indent=1, default=str)
    files.append(f"{OUT}/sources/nse_corporate_actions/meta.json")
    commit(files, "phase 6B audit: NSE corporate actions history (evidence copy)")
    print(json.dumps({k: v for k, v in meta.items() if k not in ("sha256", "columns")}, default=str))


def ca_match():
    """Cross-source: NSE base-price adjustments in the bhavcopy vs NSE corporate-action records (same symbol, ex-date)."""
    local = dl("/tmp/cam", [f"{HF}/cm_base_price_adjustments.csv", f"{HF}/cm_extreme_moves_classified.csv", f"{HF}/sources/nse_corporate_actions/all.csv"])
    ev = pd.read_csv(f"{local}/{HF}/cm_base_price_adjustments.csv", dtype=str, keep_default_na=False)
    ca = pd.read_csv(f"{local}/{HF}/sources/nse_corporate_actions/all.csv", dtype=str, keep_default_na=False)
    ca["date"] = pd.to_datetime(ca.exDate, format="%d-%b-%Y", errors="coerce").dt.strftime("%Y-%m-%d")
    subj = ca.groupby(["symbol", "date"]).subject.agg(lambda x: " || ".join(sorted(set(x)))).reset_index()
    m = ev.merge(subj, on=["symbol", "date"], how="left")
    m["ca_on_exdate"] = m.subject.notna()
    low = m.subject.fillna("").str.lower()
    m["ca_type"] = [("split" if "split" in s else "bonus" if "bonus" in s else "rights" if "rights" in s else "demerger" if "demerger" in s or "arrangement" in s
                     else "dividend" if "dividend" in s else "other" if s else "none") for s in low]
    os.makedirs(OUT, exist_ok=True)
    m.to_csv(f"{OUT}/base_adjustments_vs_nse_ca.csv", index=False)
    x = pd.read_csv(f"{local}/{HF}/cm_extreme_moves_classified.csv", dtype=str, keep_default_na=False)
    xm = x.merge(subj, on=["symbol", "date"], how="left")
    xm["ca_on_date"] = xm.subject.notna()
    xm.to_csv(f"{OUT}/extreme_moves_vs_nse_ca.csv", index=False)
    caf = ca[ca.date.notna()]
    first_ca = caf.date.min()
    covered = m.date >= first_ca
    out = {"nse_ca_records": len(ca), "nse_ca_first_exdate": first_ca, "base_events": len(m), "base_events_in_ca_period": int(covered.sum()),
           "base_events_matched_in_ca_period": int((m.ca_on_exdate & covered).sum()),
           "match_by_kind": m[covered].groupby("kind").ca_on_exdate.agg(lambda s: f"{int(s.sum())}/{len(s)}").to_dict(),
           "matched_ca_type": m[m.ca_on_exdate].ca_type.value_counts().astype(int).to_dict(),
           "extreme_with_ca_same_day": int(xm.ca_on_date.sum()),
           "extreme_with_ca_by_outcome": xm[xm.ca_on_date].outcome.value_counts().astype(int).to_dict()}
    # NSE split/bonus records with no base adjustment in the bhavcopy (should be rare)
    sb = caf[caf.subject.str.lower().str.contains("split|bonus", regex=True)]
    evk = set(zip(ev.symbol, ev.date))
    sb = sb.assign(base_adjusted=[(a, b) in evk for a, b in zip(sb.symbol, sb.date)])
    sb.to_csv(f"{OUT}/nse_split_bonus_vs_base_adjustment.csv", index=False)
    out["nse_split_bonus_records"] = len(sb)
    out["nse_split_bonus_with_base_adjustment"] = int(sb.base_adjusted.sum())
    xm["move"] = pd.to_numeric(xm.move_vs_prev_close, errors="coerce")
    sl = xm.subject.fillna("").str.lower()
    xm["ca_split_bonus"] = sl.str.contains("split|bonus", regex=True)
    out["extreme_down_with_split_bonus"] = int((xm.ca_split_bonus & (xm.move < 0)).sum())
    out["extreme_with_split_bonus_by_outcome"] = xm[xm.ca_split_bonus].outcome.value_counts().astype(int).to_dict()
    out["base_events_consecutive_session_matched"] = f"{int((m.ca_on_exdate & (m.gap_sessions.astype(float) == 1)).sum())}/{int((m.gap_sessions.astype(float) == 1).sum())}"
    xm.to_csv(f"{OUT}/extreme_moves_vs_nse_ca.csv", index=False)
    json.dump(out, open(f"{OUT}/ca_match_summary.json", "w"), indent=1, default=str)
    commit([f"{OUT}/base_adjustments_vs_nse_ca.csv", f"{OUT}/extreme_moves_vs_nse_ca.csv", f"{OUT}/nse_split_bonus_vs_base_adjustment.csv",
            f"{OUT}/ca_match_summary.json"], "phase 6B audit: base-price adjustments vs NSE corporate actions")
    print(json.dumps(out, default=str))


def early():
    """The 4 early-ended contracts: evidence flags only in the log (index = position in EARLY)."""
    local = dl("/tmp/ea", [f"{HF}/early_ended_contracts_evidence.csv", f"{HF}/sources/nse_corporate_actions/all.csv", f"{HF}/fo_stock_eligibility_spells.csv",
                           f"{HF}/probe/nse_symbolchange.csv", f"{HF}/probe/nse_delisted.csv", f"{HF}/probe/nse_namechange.csv"])
    ev = pd.read_csv(f"{local}/{HF}/early_ended_contracts_evidence.csv", dtype=str, keep_default_na=False)
    ca = pd.read_csv(f"{local}/{HF}/sources/nse_corporate_actions/all.csv", dtype=str, keep_default_na=False)
    ca["date"] = pd.to_datetime(ca.exDate, format="%d-%b-%Y", errors="coerce")
    sc = open(f"{local}/{HF}/probe/nse_symbolchange.csv", encoding="latin-1").read().upper()
    dlist = open(f"{local}/{HF}/probe/nse_delisted.csv", encoding="latin-1").read().upper()
    nc = open(f"{local}/{HF}/probe/nse_namechange.csv", encoding="latin-1").read().upper()
    rows, log = [], []
    for i, r in enumerate(ev.itertuples(), 1):
        exp = pd.Timestamp(r.labelled_expiry)
        near = ca[(ca.symbol == r.symbol) & (ca.date >= exp - pd.Timedelta(days=200)) & (ca.date <= exp + pd.Timedelta(days=200))]
        fo_end = r.fo_spells.split("|")[-1].split("..")[-1] if r.fo_spells else ""
        rec = {"symbol": r.symbol, "labelled_expiry": r.labelled_expiry, "fo_last_futstk_session": fo_end,
               "cm_eq_last": r.cm_eq_last, "cm_rows_after_fo_end": r.cm_rows_after_fo_end, "isins": r.isins,
               "other_symbols_same_isin": r.other_symbols_same_isin,
               "nse_ca_within_200d": " || ".join(f"{d:%Y-%m-%d} {s}" for d, s in zip(near.date, near.subject)),
               "in_nse_symbolchange_file": f",{r.symbol}," in sc or sc.startswith(f"{r.symbol},") or f"\n{r.symbol}," in sc,
               "in_nse_delisted_file": f",{r.symbol}," in dlist or f"\n{r.symbol}," in dlist,
               "in_nse_namechange_file": f",{r.symbol}," in nc or f"\n{r.symbol}," in nc}
        rows.append(rec)
        log.append({"n": i, "ca_records_near": len(near), "cm_continues_after_fo_end": str(r.cm_rows_after_fo_end) not in ("", "0"),
                    "isin_shared_with_other_symbol": bool(r.other_symbols_same_isin), "symbolchange": rec["in_nse_symbolchange_file"],
                    "delisted": rec["in_nse_delisted_file"], "namechange": rec["in_nse_namechange_file"]})
    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame(rows).to_csv(f"{OUT}/early_ended_contracts_investigation.csv", index=False)
    commit([f"{OUT}/early_ended_contracts_investigation.csv"], "phase 6B audit: early-ended contracts investigation")
    print(json.dumps(log))


if __name__ == "__main__":
    {"cm": cm, "fo": fo, "probe": probe, "ca_fetch": ca_fetch, "ca_match": ca_match, "early": early}[sys.argv[1]]()
