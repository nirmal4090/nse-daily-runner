"""Phase 7-1.2 review evidence (read-only with respect to every published input and output).

Writes evidence files to a local folder; repair_7.review72() commits them to repair/phase7_1_2_review/ on HF.
Sections: gatech (P1), sme (P4), lots (P3), pit (universe gaps). Public log: counts only."""
import hashlib, io, json, os, re, urllib.request
from collections import defaultdict
import numpy as np
import pandas as pd

CA_ALL = "repair/06b_audit/sources/nse_corporate_actions/all.csv"
NSE_SYMCHG = "repair/06b_audit/probe/nse_symbolchange.csv"


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rcsv(p):
    raw = open(p, "rb").read()
    try:
        txt = raw.decode("utf-8")
    except UnicodeDecodeError:
        txt = raw.decode("latin-1")
    return pd.read_csv(io.StringIO(txt), dtype=str, keep_default_na=False)


def all_cm(ld, years, symbols=None, cols=None):
    out = []
    for y in years:
        try:
            d = ld._parquet("cm", y, cols)
        except Exception:
            continue
        if symbols is not None:
            d = d[d.symbol.isin(symbols)]
        out.append(d)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


# ============================================================================== P1 GATECH / STAMPEDE + global propagation
def gatech(ld, fetch, years, out, pit):
    res = {}
    af = ld.table("adjustment_factors").copy()
    sc = ld.table("symbol_continuity").copy()
    syms = ["GATECH", "STAMPEDE"]
    rows_af = af[af.symbol.isin(syms) | af.apply_symbols.str.split("|").apply(lambda l: any(s in l for s in syms))]
    rows_af.to_csv(f"{out}/gatech_factor_rows.csv", index=False)
    ca_p = fetch(CA_ALL)
    ca = rcsv(ca_p)
    ca["nse_row"] = range(2, len(ca) + 2)
    ca_rows = ca[ca.symbol.isin(syms) | ca.get("isin", pd.Series("", index=ca.index)).isin(set(rows_af["isin"]))]
    ca_rows.to_csv(f"{out}/gatech_nse_ca_records.csv", index=False)
    sc_rows = sc[sc.old_symbol.isin(syms) | sc.new_symbol.isin(syms)]
    sc_rows.to_csv(f"{out}/gatech_continuity_rows.csv", index=False)
    nsc_p = fetch(NSE_SYMCHG)
    nse_lines = open(nsc_p, "rb").read().decode("latin-1").splitlines()
    nse_hits = [{"line": i + 1, "text": l} for i, l in enumerate(nse_lines) if re.search(r"\b(GATECH|STAMPEDE)\b", l)]
    cm = all_cm(ld, years, set(syms))
    life = []
    for (s, se), g in cm.groupby(["symbol", "series"]):
        isins = g[g["isin"].fillna("").astype(str) != ""]
        life.append({"symbol": s, "series": se, "first": g.date.min(), "last": g.date.max(), "rows": len(g),
                     "isins": "|".join(sorted(set(isins["isin"].astype(str)))),
                     "first_isin_date": isins.date.min() if len(isins) else None})
    pd.DataFrame(life).to_csv(f"{out}/gatech_symbol_life.csv", index=False)
    # raw rows +- 15 sessions around the event, both symbols
    ev = rows_af[rows_af.symbol == "GATECH"]
    exs = str(ev.ex_session.iloc[0] or ev.ex_date.iloc[0]) if len(ev) else "2017-01-10"
    win = cm[(cm.date >= str(pd.Timestamp(exs) - pd.Timedelta(days=25))[:10]) & (cm.date <= str(pd.Timestamp(exs) + pd.Timedelta(days=25))[:10])]
    win.sort_values(["symbol", "series", "date"]).to_csv(f"{out}/gatech_cm_raw_window.csv", index=False)
    # adjusted rows for both symbols over full history: where adj_factor != 1
    adj = []
    for y in years:
        try:
            a = ld._parquet("cm_adjusted", y)
        except Exception:
            continue
        a = a[a.symbol.isin(syms)]
        if len(a):
            adj.append(a[["date", "symbol", "series", "close", "adj_close", "adj_factor"]])
    adj = pd.concat(adj, ignore_index=True) if adj else pd.DataFrame(columns=["date", "symbol", "series", "close", "adj_close", "adj_factor"])
    adj["adj_factor"] = pd.to_numeric(adj.adj_factor, errors="coerce")
    nz = adj[(adj.adj_factor - 1).abs() > 1e-12]
    nz.to_csv(f"{out}/gatech_adjusted_rows_factor_not_1.csv", index=False)
    # independent recomputation of the factor for these symbols from applied factors
    rec = pit.factor_product(af, adj[["symbol", "date"]].astype(str))
    adj["recomputed"] = rec
    res["gatech"] = {
        "factor_rows": rows_af[["symbol", "ex_date", "ex_session", "factor", "status", "applied", "apply_symbols", "isin"]].to_dict("records"),
        "factor_file": "repair/06c/adjustment_factors.csv", "factor_file_sha256": ld.lock["files"]["repair/06c/adjustment_factors.csv"]["sha256"],
        "nse_ca_file": CA_ALL, "nse_ca_file_sha256": sha_file(ca_p), "nse_ca_rows": ca_rows.to_dict("records"),
        "continuity_rows": sc_rows.to_dict("records"), "nse_symbolchange_file": NSE_SYMCHG, "nse_symbolchange_sha256": sha_file(nsc_p),
        "nse_symbolchange_lines": nse_hits, "symbol_life": life,
        "adjusted_rows_total": int(len(adj)), "adjusted_rows_factor_not_1": int(len(nz)),
        "adjusted_rows_factor_not_1_by_symbol": nz.symbol.value_counts().to_dict(),
        "adjusted_equals_recomputed": bool(np.allclose(adj.adj_factor.fillna(1).values, adj.recomputed.values)),
        "raw_close_equals_cm_unified": None}
    # raw equality: cm_adjusted raw close vs cm_unified close for both symbols
    m = adj.merge(cm[["date", "symbol", "series", "close"]].rename(columns={"close": "cm_close"}), on=["date", "symbol", "series"], how="left")
    res["gatech"]["raw_close_equals_cm_unified"] = bool((pd.to_numeric(m.close, errors="coerce") == pd.to_numeric(m.cm_close, errors="coerce")).all())

    # ---- global: every factor row, apply_symbols outside the approved-continuity closure of the event symbol
    root = pit.linked_root(sc)
    st_pair = {}
    for r in sc.to_dict("records"):
        st_pair[(r["old_symbol"], r["new_symbol"])] = r["status"]
        st_pair[(r["new_symbol"], r["old_symbol"])] = r["status"]
    allcm_isin = all_cm(ld, years, None, ["date", "symbol", "series", "isin"])
    allcm_isin = allcm_isin[allcm_isin.series.isin(["EQ", "BE", "BZ", "SM", "ST"])]
    isin_sym = allcm_isin[allcm_isin["isin"].fillna("").astype(str) != ""].groupby("symbol")["isin"].agg(lambda s: "|".join(sorted(set(s.astype(str)))))
    ext = []
    for r in af.to_dict("records"):
        aps = [x for x in str(r["apply_symbols"]).split("|") if x]
        for x in aps:
            if x == r["symbol"] or root(x) == root(r["symbol"]):
                continue
            ext.append({"event_symbol": r["symbol"], "ex_date": r["ex_date"], "ex_session": r["ex_session"], "factor": r["factor"],
                        "status": r["status"], "applied": r["applied"], "extra_symbol": x, "event_isin": r["isin"],
                        "extra_symbol_cm_isins": isin_sym.get(x, ""), "continuity_status_between": st_pair.get((r["symbol"], x), "no_direct_row"),
                        "reason_in_apply_symbols": "shares ISIN in CM (6C company_symbols adds every CM symbol with the event ISIN)"
                        if r["isin"] and r["isin"] in isin_sym.get(x, "").split("|") else "unknown"})
    ext = pd.DataFrame(ext)
    ext.to_csv(f"{out}/apply_symbols_outside_approved_continuity.csv", index=False)
    # rows of cm_adjusted changed by those extra-symbol applications (applied events only)
    aff_rows = 0
    affected = []
    if len(ext):
        app = ext[ext.applied == "True"]
        for x, g in app.groupby("extra_symbol"):
            a = []
            for y in years:
                try:
                    d = ld._parquet("cm_adjusted", y)
                except Exception:
                    continue
                d = d[d.symbol == x]
                if len(d):
                    a.append(d[["date", "symbol", "series", "adj_factor"]])
            if not a:
                continue
            a = pd.concat(a, ignore_index=True)
            for e in g.to_dict("records"):
                hit = a[a.date.astype(str) < str(e["ex_session"])]
                affected.append({"extra_symbol": x, "event_symbol": e["event_symbol"], "ex_session": e["ex_session"], "factor": e["factor"],
                                 "rows_before_ex_session": len(hit), "first_row": hit.date.min() if len(hit) else None,
                                 "last_row": hit.date.max() if len(hit) else None})
                aff_rows += len(hit)
    pd.DataFrame(affected).to_csv(f"{out}/apply_symbols_outside_continuity_affected_rows.csv", index=False)
    res["propagation"] = {"factor_rows": len(af), "rows_with_symbol_outside_approved_continuity": int(ext[["event_symbol", "ex_date"]].drop_duplicates().shape[0]) if len(ext) else 0,
                          "pairs": len(ext), "pairs_on_applied_events": int((ext.applied == "True").sum()) if len(ext) else 0,
                          "by_status": ext.status.str.split(":").str[:2].str.join(":").value_counts().to_dict() if len(ext) else {},
                          "by_reason": ext.reason_in_apply_symbols.value_counts().to_dict() if len(ext) else {},
                          "by_continuity_status": ext.continuity_status_between.value_counts().to_dict() if len(ext) else {},
                          "cm_adjusted_rows_scaled_via_unapproved_mapping": aff_rows}
    return res


# ============================================================================== P4 SME series
def sme(ld, out, rx_path):
    rx = pd.read_csv(rx_path, dtype=str, keep_default_na=False)
    ev23 = rx[rx.not_applied_reason.str.startswith("no CM observation")]
    syms = sorted(set(ev23.symbol))
    cm = all_cm(ld, ld_years(ld), set(syms), ["date", "symbol", "series", "close"])
    pres = cm.groupby(["symbol"]).series.agg(lambda s: "|".join(sorted(set(s)))).to_dict()
    rows, tests = [], []
    events = ld.return_exclusion_events()
    for e in ev23.to_dict("records"):
        s, d = e["symbol"], e["event_date"]
        sers = pres.get(s, "")
        lo = str(pd.Timestamp(d) - pd.Timedelta(days=40))[:10]
        hi = str(pd.Timestamp(d) + pd.Timedelta(days=40))[:10]
        rec = {"event_id": e["event_id"], "issue_id": e["issue_id"], "symbol": s, "registered_series": e["series"], "event_date": d,
               "cm_series_present": sers, "classification": e.get("classification")}
        for label, req in (("SM", ["SM"]), ("ST", ["ST"]), ("EQ_BE_BZ", ["EQ", "BE", "BZ"]), ("ALL", ["EQ", "BE", "BZ", "SM", "ST"])):
            ld.return_exclusion_log = []
            try:
                r = ld.returns(lo, hi, series=req, symbols=[s])
            except Exception as ex:
                rec[f"{label}_error"] = f"{type(ex).__name__}: {str(ex)[:120]}"
                continue
            mine = r[r.return_exclusions.fillna("").str.contains(re.escape(e["event_id"]))]
            rec[f"{label}_rows"] = len(r)
            rec[f"{label}_excluded_rows"] = len(mine)
            rec[f"{label}_excluded_series"] = "|".join(sorted(set(mine.series)))
            rec[f"{label}_log"] = "|".join(sorted({x["status"] + ":" + str(x.get("reason", ""))[:40] for x in ld.return_exclusion_log if x["event_id"] == e["event_id"]}))
            # first observation: event before any row of that series in window
            if label == "ALL" and len(mine):
                m0 = mine.iloc[0]
                v, why = ld.multi_session_return(r, s, m0.series, str(r[(r.series == m0.series)].date.min()), str(r[(r.series == m0.series)].date.max()))
                rec["multi_session_value_is_none"] = v is None
                rec["multi_session_reason"] = why
                pxs = ld.cm(lo, hi, series=req, symbols=[s])
                rec["prices_unchanged"] = bool(np.allclose(pd.to_numeric(r.sort_values(["series", "date"]).adjusted_close).values,
                                                           pd.to_numeric(pxs.sort_values(["series", "date"]).adjusted_close).values)) if len(pxs) == len(r) else False
        rows.append(rec)
    df = pd.DataFrame(rows)
    df.to_csv(f"{out}/sme_events_23.csv", index=False)
    # unrelated: in the same windows, every other SM/ST symbol returned must carry none of these event ids
    ids = set(ev23.event_id)
    un = 0
    checked = 0
    for e in ev23.drop_duplicates("event_date").to_dict("records")[:10]:
        lo = str(pd.Timestamp(e["event_date"]) - pd.Timedelta(days=10))[:10]
        hi = str(pd.Timestamp(e["event_date"]) + pd.Timedelta(days=10))[:10]
        r = ld.returns(lo, hi, series=["SM", "ST", "EQ", "BE", "BZ"])
        oth = r[~r.symbol.isin(syms)]
        checked += len(oth)
        un += int(oth.return_exclusions.fillna("").apply(lambda z: any(i in z for i in ids)).sum())
    man = ld.manifest()
    return {"events": len(ev23), "symbols": len(syms), "by_issue": ev23.issue_id.value_counts().to_dict(),
            "by_registered_series": ev23.series.value_counts().to_dict(),
            "cm_series_present": pd.Series([pres.get(s, "") for s in ev23.symbol]).value_counts().to_dict(),
            "applied_when_SM": int((df.get("SM_excluded_rows", pd.Series(dtype=float)).fillna(0) > 0).sum()),
            "applied_when_ST": int((df.get("ST_excluded_rows", pd.Series(dtype=float)).fillna(0) > 0).sum()),
            "applied_when_EQ_BE_BZ": int((df.get("EQ_BE_BZ_excluded_rows", pd.Series(dtype=float)).fillna(0) > 0).sum()),
            "applied_when_ALL": int((df.get("ALL_excluded_rows", pd.Series(dtype=float)).fillna(0) > 0).sum()),
            "not_applied_when_ALL_logged": int(df.get("ALL_log", pd.Series(dtype=str)).fillna("").str.contains("not_applied").sum()),
            "multi_session_none": int(df.get("multi_session_value_is_none", pd.Series(dtype=bool)).fillna(False).astype(bool).sum()),
            "prices_unchanged": int(df.get("prices_unchanged", pd.Series(dtype=bool)).fillna(False).astype(bool).sum()),
            "unrelated_rows_checked": checked, "unrelated_rows_carrying_these_ids": un,
            "manifest_exclusions_by_operation": man["exclusions_by_operation"]}


def ld_years(ld):
    from research import config as C
    return C.DATASETS["cm"]["years"]


# ============================================================================== P3 lots
def lots(fetch_out, out, ld):
    cmp_ = pd.read_csv(fetch_out("independent/lot_size_vs_nse_files.csv"), dtype=str, keep_default_na=False)
    snaps = pd.read_csv(fetch_out("independent/lot_size_snapshots.csv"), dtype=str, keep_default_na=False)
    lt = pd.read_csv(fetch_out("fo_reference/lot_sizes.csv"), dtype=str, keep_default_na=False)
    lt = lt[lt.instrument == "FUT"].copy()
    lt["mon"] = pd.to_datetime(lt.expiry).dt.strftime("%b-%y").str.upper()
    disc = cmp_[cmp_.result == "discrepancy"].copy()
    sh = snaps.set_index("source")["sha256"].to_dict() if "sha256" in snaps else {}
    reg = []
    for i, d in enumerate(disc.to_dict("records"), 1):
        rows = lt[(lt.symbol == d["symbol"]) & (lt.mon == d["month"])]
        inr = rows[(rows.from_date <= d["snapshot_date"]) & (rows.to_date >= d["snapshot_date"])]
        same_snap = cmp_[(cmp_.snapshot == d["snapshot"]) & (cmp_.symbol == d["symbol"])]
        other_snaps = cmp_[(cmp_.symbol == d["symbol"]) & (cmp_.month == d["month"])]
        reg.append({"disc_id": f"LD-{i:03d}", "symbol": d["symbol"], "contract_month": d["month"],
                    "expiry": "|".join(sorted(set(rows.expiry))), "nse_lot": d["nse_lot"], "table_lot": d["table_lot"],
                    "table_status": d["table_status"], "comparison_date": d["snapshot_date"],
                    "table_row_from": "|".join(inr.from_date), "table_row_to": "|".join(inr.to_date),
                    "table_rows_for_contract": ";".join(f"{a}..{b}:{c}:{s}" for a, b, c, s in zip(rows.from_date, rows.to_date, rows.lot_size, rows.verification_status)),
                    "nse_source": d["snapshot"], "nse_source_sha256": sh.get(d["snapshot"], ""),
                    "nse_same_snapshot_symbol_months": ";".join(f"{m}:{l}" for m, l in sorted(zip(same_snap.month, same_snap.nse_lot))),
                    "nse_same_snapshot_distinct_lots": int(same_snap.nse_lot.nunique()),
                    "nse_other_snapshots_same_contract": ";".join(f"{a}:{b}" for a, b in sorted(zip(other_snaps.snapshot_date, other_snaps.nse_lot)) if a)})
    reg = pd.DataFrame(reg)
    # per-day derived lot (one lot per symbol per day) vs per-contract lots in the NSE file
    reg["nse_file_shows_multiple_lots_for_symbol"] = reg.nse_same_snapshot_distinct_lots > 1
    reg.to_csv(f"{out}/lot_discrepancy_register_57.csv", index=False)
    # published rows: dates covered and whether any archived snapshot date falls inside a published row
    pubr = lt[lt.verification_status == "verified_published"]
    sd = sorted(set(snaps.snapshot_date) - {""})
    inside = pubr.apply(lambda r: any(r.from_date <= x <= r.to_date for x in sd), axis=1).sum() if len(pubr) else 0
    return {"discrepancies": len(reg), "symbols": int(reg.symbol.nunique()), "contracts": int(reg[["symbol", "contract_month"]].drop_duplicates().shape[0]),
            "nse_file_shows_multiple_lots_for_symbol": int(reg.nse_file_shows_multiple_lots_for_symbol.sum()),
            "published_rows": len(pubr), "published_from_min": pubr.from_date.min() if len(pubr) else None,
            "published_to_max": pubr.to_date.max() if len(pubr) else None,
            "snapshot_dates_max": sd[-1] if sd else None, "published_rows_with_a_snapshot_date_inside": int(inside)}


# ============================================================================== universe gaps
def pit_gaps(ld, fetch_out, out):
    nd = pd.read_parquet(fetch_out("universe/cm_universe_nontraded_days.parquet"))
    unk = nd[nd.status == "absent_unknown_reason"][["date", "symbol", "series"]].astype(str)
    res = {"absent_unknown_reason": len(unk)}
    # NSE delivery (MTO) file: an independent NSE file listing traded securities per day
    dv = []
    for y in range(2002, 2027):
        try:
            d = ld._parquet("delivery", y, ["date", "symbol", "series", "traded_qty"])
        except Exception:
            continue
        d = d.astype({"date": str})
        d["date"] = d.date.str[:10]
        dv.append(d.merge(unk[unk.date.str[:4] == str(y)], on=["date", "symbol", "series"], how="inner"))
    dv = pd.concat(dv, ignore_index=True) if dv else pd.DataFrame(columns=["date", "symbol", "series", "traded_qty"])
    dv["traded_qty"] = pd.to_numeric(dv.traded_qty, errors="coerce")
    dv.to_csv(f"{out}/absent_unknown_present_in_delivery.csv", index=False)
    res["present_in_nse_delivery_file"] = len(dv)
    res["present_in_delivery_traded_qty_gt0"] = int((dv.traded_qty > 0).sum())
    res["present_in_delivery_by_year"] = dv.date.str[:4].value_counts().sort_index().to_dict()
    res["unknown_by_year"] = unk.date.str[:4].value_counts().sort_index().to_dict()
    res["unknown_by_series"] = unk.series.value_counts().head(10).to_dict()
    # sessions where the CM file itself is short: many symbols absent on the same day (possible partial file)
    per_day = unk.groupby("date").size()
    res["days_with_over_500_unknown"] = int((per_day > 500).sum())
    res["unknown_on_those_days"] = int(per_day[per_day > 500].sum())
    per_day[per_day > 500].to_csv(f"{out}/days_with_many_unknown_absences.csv")
    # NSE public lists: try authoritative files (status recorded, nothing inferred)
    probes = {}
    for name, url in (("equity_l", "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"),
                      ("sme_equity_l", "https://nsearchives.nseindia.com/emerge/corporates/content/SME_EQUITY_L.csv"),
                      ("suspended", "https://nsearchives.nseindia.com/content/equities/suspension.csv"),
                      ("delisted", "https://nsearchives.nseindia.com/content/equities/delisted.csv")):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Accept": "*/*"}), timeout=40) as fh:
                b = fh.read()
            p = f"{out}/nse_{name}.csv"
            open(p, "wb").write(b)
            probes[name] = {"url": url, "status": "fetched", "bytes": len(b), "sha256": hashlib.sha256(b).hexdigest(),
                            "lines": b.count(b"\n")}
        except Exception as e:
            probes[name] = {"url": url, "status": f"unavailable: {type(e).__name__}: {str(e)[:80]}"}
    res["nse_probes"] = probes
    return res


def _nse_date(x):
    for f in ("%d-%b-%y", "%d-%b-%Y", "%d-%m-%Y"):
        try:
            return pd.to_datetime(str(x).strip(), format=f).strftime("%Y-%m-%d")
        except Exception:
            pass
    return None


def pit_more(ld, fetch_out, out, review_get, special_days):
    """Universe gaps, second pass: what the NSE lists fetched in the first pass can and cannot classify."""
    nd = pd.read_parquet(fetch_out("universe/cm_universe_nontraded_days.parquet"))
    unk = nd[nd.status == "absent_unknown_reason"][["date", "symbol", "series"]].astype(str)
    sp = pd.read_csv(fetch_out("universe/cm_universe_spells.csv"), dtype=str, keep_default_na=False)
    res = {"absent_unknown_reason": len(unk)}
    sus = rcsv(review_get("nse_suspended.csv"))
    sus.columns = [c.strip() for c in sus.columns]
    sus["d"] = sus["Date of Suspension"].map(_nse_date)
    sd = dict(zip(sus.Symbol.str.strip(), sus.d))
    m = unk[unk.symbol.isin(sd)]
    after = m[[d >= sd[s] for d, s in zip(m.date, m.symbol)]] if len(m) else m
    after.to_csv(f"{out}/absent_unknown_on_or_after_nse_suspension_date.csv", index=False)
    res["suspension_list"] = {"rows": len(sus), "dates_parsed": int(sus.d.notna().sum()), "date_range": [sus.d.min(), sus.d.max()],
                              "symbols_in_cm_spells": int(sus.Symbol.str.strip().isin(set(sp.symbol)).sum()),
                              "unknown_rows_for_listed_symbols": len(m), "unknown_rows_on_or_after_suspension_date": len(after),
                              "spells_ending_within_5_days_after_suspension": int(sum(1 for r in sp.to_dict("records") if r["symbol"] in sd and sd[r["symbol"]]
                                                                                     and r["last_observed"] <= sd[r["symbol"]] and
                                                                                     (pd.Timestamp(sd[r["symbol"]]) - pd.Timestamp(r["last_observed"])).days <= 5))}
    eq = rcsv(review_get("nse_equity_l.csv"))
    eq.columns = [c.strip() for c in eq.columns]
    eq["ld"] = eq["DATE OF LISTING"].map(_nse_date)
    first = sp.groupby("symbol").first_observed.min()
    j = eq[eq.SYMBOL.isin(first.index)].copy()
    j["first_obs"] = j.SYMBOL.map(first)
    j["days"] = [(pd.Timestamp(a) - pd.Timestamp(b)).days if a and b else None for a, b in zip(j.first_obs, j.ld)]
    j[["SYMBOL", "SERIES", "ld", "first_obs", "days"]].to_csv(f"{out}/listing_date_vs_first_observation.csv", index=False)
    res["equity_l"] = {"rows": len(eq), "in_cm": len(j), "listing_on_or_after_2000_01_03": int((j.ld >= "2000-01-03").sum()),
                       "first_obs_equals_listing": int((j.first_obs == j.ld).sum()),
                       "first_obs_within_5_days_after_listing": int(((j.days >= 0) & (j.days <= 5)).sum()),
                       "first_obs_more_than_5_days_after_listing_post2000": int(((j.days > 5) & (j.ld >= "2000-01-03")).sum()),
                       "first_obs_before_listing": int((j.days < 0).sum())}
    dl = rcsv(review_get("nse_delisted.csv"))
    dl.columns = [c.strip() for c in dl.columns]
    dl["d"] = dl["Delisted Date"].map(_nse_date)
    last = sp.groupby("symbol").last_observed.max()
    k = dl[dl.Symbol.str.strip().isin(last.index)].copy()
    k["last_obs"] = k.Symbol.str.strip().map(last)
    k["days"] = [(pd.Timestamp(b) - pd.Timestamp(a)).days if a and b else None for a, b in zip(k.last_obs, k.d)]
    res["delisted"] = {"rows": len(dl), "in_cm": len(k), "last_obs_before_delisting": int((k.days >= 0).sum()),
                       "last_obs_within_30_days_before": int(((k.days >= 0) & (k.days <= 30)).sum()),
                       "last_obs_after_delisting": int((k.days < 0).sum()), "median_gap_days": float(k.days.median()) if len(k) else None}
    sp_days = set(special_days)
    on_sp = unk[unk.date.isin(sp_days)]
    res["on_weekend_special_sessions"] = {"special_days_list": len(sp_days), "unknown_rows": len(on_sp),
                                          "note": "special_sessions.txt comes from the data audit, not from an NSE notice"}
    return res


def lots_union(fetch_at, commits, out):
    """7-1.2: Wayback captures fetched differ between runs (rate limits, and Wayback redirects a requested timestamp to the
    nearest capture it holds). Freeze the union of every independent lot run (7-1.1 and each 7-1.2 indep7 commit) as one locked
    input, so every dated discrepancy any run found is registered. Rows are deduplicated on (snapshot, symbol, month, table lot), preferring
    runs that recorded the capture actually served; a conflicting duplicate is counted, never resolved silently."""
    import hashlib
    parts, sparts, src = [], [], {}
    for label, path_ver, rev in commits:   # ordered: verified runs first
        pc = fetch_at(f"research/{path_ver}/independent/lot_size_vs_nse_files.csv", rev)
        ps = fetch_at(f"research/{path_ver}/independent/lot_size_snapshots.csv", rev)
        c = pd.read_csv(pc, dtype=str, keep_default_na=False).assign(from_run=label)
        sn = pd.read_csv(ps, dtype=str, keep_default_na=False).assign(from_run=label)
        ver = "served_timestamp" in sn.columns
        src[label] = {"revision": rev, "comparisons_sha256": hashlib.sha256(open(pc, "rb").read()).hexdigest(),
                      "snapshots_sha256": hashlib.sha256(open(ps, "rb").read()).hexdigest(), "served_capture_recorded": ver,
                      "rows": len(c), "discrepancies": int((c.result == "discrepancy").sum()), "snapshots": int(sn.source.nunique())}
        sn["_verified"] = ver & (sn.get("served_timestamp", pd.Series("", index=sn.index)).fillna("") != "") | (sn.kind == "nse_probe")
        parts.append(c)
        sparts.append(sn)
    c = pd.concat(parts, ignore_index=True)
    k = ["snapshot", "symbol", "month", "table_lot"]   # weekly contracts can carry several table lots for one NSE month
    cols = [x for x in c.columns if x != "from_run"]
    conflict = c.drop_duplicates(cols).duplicated(k, keep=False)
    runs = c.groupby(k).from_run.agg(lambda x: "|".join(sorted(set(x)))).rename("found_in_runs")
    u = c.drop_duplicates(k).merge(runs.reset_index(), on=k)
    sn = pd.concat(sparts, ignore_index=True)
    su = sn.drop_duplicates("source")
    u["capture_date_verified"] = u.snapshot.isin(set(su[su._verified].source))
    u, su = u.drop(columns="from_run"), su.drop(columns=["from_run", "_verified"])
    u.to_csv(f"{out}/lot_size_vs_nse_files_union.csv", index=False, lineterminator="\n")
    su.to_csv(f"{out}/lot_size_snapshots_union.csv", index=False, lineterminator="\n")
    d = u[u.result == "discrepancy"]
    return {"sources": src, "union_rows": len(u), "union_discrepancies": len(d), "conflicting_duplicates": int(conflict.sum()),
            "discrepancies_by_runs": d.found_in_runs.value_counts().to_dict(), "union_snapshots": int(su.source.nunique()),
            "discrepancies_capture_date_verified": int(d.capture_date_verified.sum()),
            "discrepancy_contracts": int(d[["symbol", "month"]].drop_duplicates().shape[0]), "discrepancy_symbols": int(d.symbol.nunique())}
