"""Task 4 + Task 6 evidence: independent checks that do not reuse research/ code (own readers: csv, pyarrow, pdftotext, http).
Writes research/7-1.1/independent/*. Everything is read at the locked HF revision."""
import csv, hashlib, io, json, os, re, subprocess, time, urllib.request
from collections import Counter
import pandas as pd
import pyarrow.parquet as pq


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def run(fetch, rev, out):
    os.makedirs(out, exist_ok=True)
    res = {}

    def rcsv(path):
        lp = fetch(path)
        raw = open(lp, "rb").read()
        try:
            txt = raw.decode("utf-8")
        except UnicodeDecodeError:
            txt = raw.decode("latin-1")
        return list(csv.DictReader(io.StringIO(txt)))

    # ---------- CM observations (own reader)
    cm = []
    for y in range(2000, 2027):
        t = pq.read_table(fetch(f"cm_unified/cm_{y}.parquet"), columns=["date", "symbol", "series", "isin", "close", "prev_close", "volume"]).to_pandas()
        t["date"] = t.date.astype(str).str[:10]
        cm.append(t[t.series.isin(["EQ", "BE", "BZ"])])
    cm = pd.concat(cm, ignore_index=True)
    sessions = sorted(cm.date.unique())
    sidx = {d: i for i, d in enumerate(sessions)}
    by_sym = {s: g for s, g in cm.groupby("symbol")}

    # ================= 4.1 symbol continuity
    cont = rcsv("repair/06c/symbol_continuity.csv")
    nsec = rcsv("repair/06b_audit/probe/nse_symbolchange.csv")
    nse_lines = open(fetch("repair/06b_audit/probe/nse_symbolchange.csv"), "rb").read().decode("latin-1").splitlines()
    linked = [r for r in cont if r["status"].startswith("linked")]
    amb = [r for r in cont if r["status"].startswith("ambiguous")]

    def obs(sym):
        g = by_sym.get(sym)
        return g if g is not None else cm.iloc[0:0]

    def facts(r):
        o, n = obs(r["old_symbol"]), obs(r["new_symbol"])
        od, nd = set(o.date), set(n.date)
        ol, nf = (max(od) if od else None), (min(nd) if nd else None)
        overlap = sorted(od & nd)
        gap = (sidx[nf] - sidx[ol] - 1) if ol in sidx and nf in sidx else None
        oi = sorted(set(o[o["isin"].notna() & (o["isin"].astype(str) != "")]["isin"].astype(str)))
        ni = sorted(set(n[n["isin"].notna() & (n["isin"].astype(str) != "")]["isin"].astype(str)))
        try:
            line = nse_lines[int(r["nse_line"]) - 1]
        except Exception:
            line = None
        return {"old_symbol": r["old_symbol"], "new_symbol": r["new_symbol"], "effective_date": r["effective_date"], "status": r["status"],
                "nse_line": r["nse_line"], "nse_source_line_text": line,
                "nse_line_names_both_symbols": bool(line and r["old_symbol"] in line and r["new_symbol"] in line),
                "old_last_obs": ol, "new_first_obs": nf, "sessions_between": gap, "overlap_sessions": len(overlap), "overlap_first": overlap[0] if overlap else None,
                "old_isins": "|".join(oi), "new_isins": "|".join(ni), "isin_shared": bool(set(oi) & set(ni)),
                "eff_vs_new_first_days": (pd.Timestamp(nf) - pd.Timestamp(r["effective_date"])).days if nf and r["effective_date"] else None}
    allf = [facts(r) for r in linked]
    af = pd.DataFrame(allf)
    for c in ("eff_vs_new_first_days", "sessions_between", "overlap_sessions"):
        af[c] = pd.to_numeric(af[c], errors="coerce")
    # stratified documented sample (deterministic: sorted, then every k-th)
    def pick(df, n):
        df = df.sort_values(["effective_date", "old_symbol"])
        if len(df) <= n:
            return df
        step = len(df) / n
        return df.iloc[[int(i * step) for i in range(n)]]
    chain_syms = Counter([r["old_symbol"] for r in linked] + [r["new_symbol"] for r in linked])
    strata = {
        "same_isin": af[af.status.str.contains("isin_agree")],
        "pre_isin": af[af.status.str.contains("pre-ISIN")],
        "unusual_dates": af[(af.eff_vs_new_first_days.abs() > 5) | (af.sessions_between.fillna(0) < 0)],
        "near_other_symbol_changes": af[[chain_syms[a] > 1 or chain_syms[b] > 1 for a, b in zip(af.old_symbol, af.new_symbol)]],
        "historical_data_gaps": af[af.sessions_between.fillna(0) > 5],
    }
    samp = []
    for k, df in strata.items():
        s_ = pick(df, 10).copy()
        s_["stratum"], s_["stratum_size"] = k, len(df)
        samp.append(s_)
    samp = pd.concat(samp, ignore_index=True)
    samp.to_csv(f"{out}/continuity_sample.csv", index=False, lineterminator="\n")
    af.to_csv(f"{out}/continuity_all_linked_checks.csv", index=False, lineterminator="\n")
    sm = pd.read_csv(fetch_out("security_master/security_master.csv"), dtype=str, keep_default_na=False)
    sid = dict(zip(sm.symbol, sm.security_id))
    amb_joined = [(r["old_symbol"], r["new_symbol"]) for r in amb if r["old_symbol"] in sid and r["new_symbol"] in sid and sid[r["old_symbol"]] == sid[r["new_symbol"]]]
    # a joined ambiguous pair is only acceptable if an approved linked chain joins them
    res["continuity"] = {"linked": len(linked), "ambiguous": len(amb), "sample": len(samp),
                         "strata_sizes": {k: len(v) for k, v in strata.items()},
                         "all_linked_overlap_sessions_gt0": int((af.overlap_sessions > 0).sum()),
                         "all_linked_nse_line_names_both": int(af.nse_line_names_both_symbols.sum()),
                         "all_linked_isin_shared": int(af.isin_shared.sum()),
                         "ambiguous_pairs_with_same_security_id": len(amb_joined), "ambiguous_same_id_pairs": amb_joined[:20]}

    # ================= 4.2 lot sizes vs NSE files (direct probe + web.archive.org copies of NSE's fo_mktlots.csv)
    lots = pd.read_csv(fetch_out("fo_reference/lot_sizes.csv"), dtype=str, keep_default_na=False)
    lots = lots[lots.instrument == "FUT"].copy()
    lots["mon"] = pd.to_datetime(lots.expiry).dt.strftime("%b-%y").str.upper()

    def parse_mktlots(txt):
        # some archived copies use bare CR line ends; normalise before parsing (content is not changed otherwise)
        rows = list(csv.reader(io.StringIO(txt.replace("\r\n", "\n").replace("\r", "\n"))))
        hdr_i = next((i for i, r in enumerate(rows) if any(c.strip().upper() == "SYMBOL" for c in r)), None)
        if hdr_i is None:
            return {}
        h = [c.strip().upper() for c in rows[hdr_i]]
        si = h.index("SYMBOL")
        mcols = [(i, c) for i, c in enumerate(h) if re.fullmatch(r"[A-Z]{3}-\d{2}", c)]
        outd = {}
        for r in rows[hdr_i + 1:]:
            if len(r) <= si or not r[si].strip() or r[si].strip().upper() == "SYMBOL":
                continue
            for i, c in mcols:
                v = r[i].strip() if i < len(r) else ""
                if re.fullmatch(r"\d+", v):
                    outd[(r[si].strip(), c)] = int(v)
        return outd

    snaps = [("nse_probe", "repair/06b_audit/probe/nse_fo_mktlots.csv", None, open(fetch("repair/06b_audit/probe/nse_fo_mktlots.csv"), "rb").read().decode("latin-1"))]
    wb_status = "not attempted"
    served = {}
    try:
        cdx = []
        for u in ("nseindia.com/content/fo/fo_mktlots.csv", "archives.nseindia.com/content/fo/fo_mktlots.csv", "www1.nseindia.com/content/fo/fo_mktlots.csv"):
            q = f"https://web.archive.org/cdx/search/cdx?url={u}&output=json&fl=timestamp,original,statuscode,digest&filter=statuscode:200&collapse=digest"
            with urllib.request.urlopen(urllib.request.Request(q, headers={"User-Agent": "research-validation"}), timeout=60) as fh:
                j = json.loads(fh.read().decode() or "[]")
            cdx += j[1:]
        cdx = sorted({(r[0], r[1]) for r in cdx})
        cdx = [c for c in cdx if c[0][:8] <= "20261204"]
        step = max(1, len(cdx) // 60)
        chosen = cdx[::step][:60]
        got, redirected_dupes = 0, 0
        for ts, orig in chosen:
            try:
                for attempt in range(4):   # 7-1.2: Wayback rate-limits; retry with backoff before recording a failure
                    try:
                        with urllib.request.urlopen(urllib.request.Request(f"https://web.archive.org/web/{ts}id_/{orig}", headers={"User-Agent": "research-validation"}), timeout=60) as fh:
                            raw = fh.read()
                            final_url, memento = fh.geturl(), fh.headers.get("Memento-Datetime", "")
                        break
                    except Exception:
                        if attempt == 3:
                            raise
                        time.sleep(10 * (attempt + 1))
                # 7-1.2: Wayback redirects a requested timestamp to the nearest capture it holds. Use the capture actually
                # served (redirect URL / Memento-Datetime), never the requested one, and drop repeats of the same capture.
                m_ = re.search(r"/web/(\d{14})", final_url or "")
                act = m_.group(1) if m_ else ts
                src_ = f"https://web.archive.org/web/{act}id_/{orig}"
                served[src_] = {"requested_timestamp": ts, "served_timestamp": act, "memento_datetime": memento,
                                "redirected": act != ts}
                if any(x[1] == src_ for x in snaps):
                    redirected_dupes += 1
                else:
                    snaps.append(("web_archive", src_, f"{act[:4]}-{act[4:6]}-{act[6:8]}", raw.decode("latin-1")))
                    got += 1
            except Exception as e:
                snaps.append(("web_archive_failed", f"{ts} {orig}", f"{ts[:4]}-{ts[4:6]}-{ts[6:8]}", f"ERROR {type(e).__name__}"))
            time.sleep(1.5)
        wb_status = (f"{len(cdx)} distinct snapshots listed; {len(chosen)} chosen; {got} distinct captures fetched; "
                     f"{sum(1 for v in served.values() if v['redirected'])} requests redirected to another capture; {redirected_dupes} repeats dropped")
    except Exception as e:
        wb_status = f"unavailable: {type(e).__name__}: {str(e)[:120]}"
    comp = []
    snapmeta = []
    for kind, src, d, txt in snaps:
        if txt.startswith("ERROR"):
            snapmeta.append({"kind": kind, "source": src, "snapshot_date": d, "entries": 0, "note": txt})
            continue
        try:
            m = parse_mktlots(txt)
        except csv.Error as e:
            snapmeta.append({"kind": kind, "source": src, "snapshot_date": d, "entries": 0, "note": f"PARSE_ERROR {e}"})
            continue
        snapmeta.append({"kind": kind, "source": src, "snapshot_date": d, "entries": len(m), "sha256": hashlib.sha256(txt.encode("latin-1", "replace")).hexdigest(),
                         **served.get(src, {})})
        if kind == "nse_probe":
            d = probe_date  # HF commit date of the probe file: the fetch happened on or before it
        for (sym, mon), lot in m.items():
            cand = lots[(lots.symbol == sym) & (lots.mon == mon)]
            if d is not None and not cand.empty:
                inr = cand[(cand.from_date <= d) & (cand.to_date >= d)]
                if inr.empty:
                    # the table has the contract but no lot row covering the snapshot date: the snapshot shows the lot on that
                    # date and a later revision may apply; this is not comparable, so it is not called a match or a discrepancy
                    comp.append({"snapshot": src, "snapshot_date": d, "symbol": sym, "month": mon, "nse_lot": lot,
                                 "table_lot": ";".join(sorted({str(int(float(x))) for x in cand.lot_size if x})),
                                 "table_status": ";".join(sorted(set(cand.verification_status))),
                                 "result": "unavailable_no_table_row_on_snapshot_date"})
                    continue
                cand = inr
            if cand.empty:
                comp.append({"snapshot": src, "snapshot_date": d, "symbol": sym, "month": mon, "nse_lot": lot, "table_lot": None,
                             "table_status": None, "result": "no_table_row (contract not in data window or not traded)"})
                continue
            for r in cand.drop_duplicates(["lot_size", "verification_status"]).itertuples():
                comp.append({"snapshot": src, "snapshot_date": d, "symbol": sym, "month": mon, "nse_lot": lot, "table_lot": int(float(r.lot_size)) if r.lot_size else None,
                             "table_status": r.verification_status,
                             "result": "match" if r.lot_size and int(float(r.lot_size)) == lot else "discrepancy"})
    cp = pd.DataFrame(comp)
    cp.to_csv(f"{out}/lot_size_vs_nse_files.csv", index=False, lineterminator="\n")
    pd.DataFrame(snapmeta).to_csv(f"{out}/lot_size_snapshots.csv", index=False, lineterminator="\n")
    cmp_ = cp[cp.result.isin(["match", "discrepancy"])] if len(cp) else cp
    res["lots"] = {"wayback": wb_status, "snapshots_used": int(sum(1 for s_ in snapmeta if s_["entries"] > 0)),
                   "comparisons": len(cmp_), "by_status_result": {f"{a}|{b}": int(n) for (a, b), n in cmp_.groupby(["table_status", "result"]).size().items()} if len(cmp_) else {},
                   "no_table_row": int((cp.result.str.startswith("no_table_row")).sum()) if len(cp) else 0,
                   "not_comparable_no_row_on_snapshot_date": int((cp.result == "unavailable_no_table_row_on_snapshot_date").sum()) if len(cp) else 0,
                   "probe_date_used": probe_date,
                   "table_rows_total": len(lots), "table_rows_by_status": {k: int(v) for k, v in lots.verification_status.value_counts().items()},
                   "table_contracts_compared": int(cmp_[["symbol", "month"]].drop_duplicates().shape[0]) if len(cmp_) else 0}

    # ================= 4.3 Nifty 50 press-release PDFs
    ch = rcsv("repair/06c/index_membership/nifty50_changes_resolved.csv")
    rel = sorted({r["release"] for r in ch if r["release_pdf"]})
    byrel = {}
    for r in ch:
        byrel.setdefault(r["release"], []).append(r)
    # deterministic sample: one release per 2-3 years spread + any revision releases
    years = {}
    for rr in rel:
        y = byrel[rr][0]["announcement_date"][:4]
        years.setdefault(y, []).append(rr)
    sample = [sorted(v)[0] for y, v in sorted(years.items())][::2]
    sample += [rr for rr in rel if any(x["revision_pdf"] for x in byrel[rr])][:3]
    sample = sorted(set(sample))[:18]
    pdfrows = []
    for rr in sample:
        rows_ = byrel[rr]
        pth = rows_[0]["release_pdf"]
        lp = fetch(pth)
        h = sha(lp)
        txt = subprocess.run(["pdftotext", "-layout", lp, "-"], capture_output=True, text=True).stdout
        norm = re.sub(r"\s+", " ", txt).lower()
        ann = rows_[0]["announcement_date"]
        nxt = next((s_ for s_ in sessions if s_ > ann), None)
        tdates = text_dates(txt)
        rev_info = {}
        for x in rows_:
            if x.get("revision_pdf") and x["revision_pdf"] not in rev_info:
                rlp = fetch(x["revision_pdf"])
                rtxt = subprocess.run(["pdftotext", "-layout", rlp, "-"], capture_output=True, text=True).stdout
                rev_info[x["revision_pdf"]] = {"sha": sha(rlp), "dates": text_dates(rtxt), "recorded": x["revision_sha256"]}
                with open(f"{out}/pdf_text_{x['revision_release']}.txt", "w") as fh:
                    fh.write(rtxt[:6000])
        for x in rows_:
            ri = rev_info.get(x.get("revision_pdf") or "", {})
            eff_in_rel = x["effective_date"] in tdates
            eff_in_rev = x["effective_date"] in ri.get("dates", set())
            name = re.sub(r"\b(ltd|limited|the|co|company|india|corporation|corp|of|and|&)\b\.?", " ", x["company_name"].lower())
            toks = [t_ for t_ in re.findall(r"[a-z0-9]+", name) if len(t_) > 2][:2]
            pdfrows.append({"release": rr, "pdf": pth, "sha256_recorded": x["release_sha256"], "sha256_recomputed": h, "sha_match": h == x["release_sha256"],
                            "announcement_date": ann, "effective_date": x["effective_date"], "action": x["action"], "company_name": x["company_name"],
                            "symbol": x["symbol"], "name_tokens_found_in_pdf": all(t_ in norm for t_ in toks) if toks else None,
                            "information_available_session": x["information_available_session"], "next_session_recomputed": nxt,
                            "next_session_rule_ok": (x["information_available_session"] == nxt) or (x["information_available_session"] == sessions[0] and ann < sessions[0]),
                            "announcement_date_in_text": ann in tdates, "release_text_dates": ";".join(sorted(tdates)),
                            "revision_release": x.get("revision_release") or None,
                            "revision_sha_match": (ri.get("sha") == ri.get("recorded")) if ri else None,
                            "revision_text_dates": ";".join(sorted(ri.get("dates", set()))) if ri else None,
                            "effective_date_check": ("in_release_text" if eff_in_rel else "in_revision_text" if eff_in_rev
                                                     else "NOT_FOUND_IN_TEXT")})
        with open(f"{out}/pdf_text_{rr}.txt", "w") as fh:
            fh.write(txt[:6000])
    pr = pd.DataFrame(pdfrows)
    pr.to_csv(f"{out}/nifty50_pdf_sample.csv", index=False, lineterminator="\n")
    res["pdfs"] = {"releases_with_pdf": len(rel), "sampled_releases": len(sample), "sampled_changes": len(pr),
                   "sha_match": int(pr.sha_match.sum()), "names_found": int(pr.name_tokens_found_in_pdf.fillna(False).sum()),
                   "next_session_rule_ok": int(pr.next_session_rule_ok.sum()),
                   "effective_date_check": {k: int(v) for k, v in pr.effective_date_check.value_counts().items()},
                   "announcement_date_in_text": int(pr.announcement_date_in_text.sum())}

    # ================= Task 6 VEDL 2008 evidence
    fac = [r for r in rcsv("repair/06c/adjustment_factors.csv") if r["symbol"] == "VEDL" and r["ex_date"] == "2008-08-08"]
    allca = [r for r in rcsv("repair/06b_audit/sources/nse_corporate_actions/all.csv") if r.get("symbol") in ("VEDL", "SESAGOA", "SSLT") and "2008" in json.dumps(r)]
    raw08 = json.load(open(fetch("repair/06b_audit/sources/nse_corporate_actions/2008.json")))
    raw08 = raw08 if isinstance(raw08, list) else raw08.get("data", raw08)
    raw_hits = [x for x in raw08 if isinstance(x, dict) and any(str(v) in ("VEDL", "SESAGOA", "SSLT") for v in x.values())]
    px = cm[cm.symbol.isin(["SESAGOA", "SSLT", "VEDL"]) & (cm.date >= "2008-07-25") & (cm.date <= "2008-08-25")].sort_values(["date", "series"])
    firsts = []
    for s_ in ("SESAGOA", "SSLT", "VEDL"):
        g = by_sym.get(s_)
        if g is not None:
            firsts.append({"symbol": s_, "first_obs": g.date.min(), "last_obs": g.date.max(),
                           "isins": "|".join(sorted(set(g["isin"].dropna().astype(str)) - {""})),
                           "first_isin_date": g[g["isin"].notna() & (g["isin"].astype(str) != "")].date.min() if (g["isin"].notna() & (g["isin"].astype(str) != "")).any() else None})
    isin_ch = [r for r in rcsv("repair/06b_audit/isin_changes_by_symbol.csv") if any(s_ in json.dumps(r) for s_ in ("SESAGOA", "SSLT", "VEDL"))]
    cont_v = [r for r in cont if r["old_symbol"] in ("SESAGOA", "SSLT", "VEDL") or r["new_symbol"] in ("SESAGOA", "SSLT", "VEDL")]
    nsec_v = [r for r in nsec if any(s_ in json.dumps(r) for s_ in ("SESAGOA", "SSLT", "VEDL"))]
    ved = {"factor_row": fac, "nse_all_csv_rows": allca, "nse_raw_2008_json_records": raw_hits,
           "cm_rows_2008_07_25_to_08_25": px.astype(str).to_dict("records"), "symbol_life": firsts,
           "isin_changes": isin_ch, "symbol_continuity_rows": cont_v, "nse_symbolchange_rows": nsec_v}
    if fac:
        f0 = fac[0]
        pre, exc, fct = float(f0["pre_close"]), float(f0["ex_close"]), float(f0["factor"])
        ved["boundary_recomputed"] = {"pre_close": pre, "ex_close": exc, "factor": fct, "price_ratio": exc / pre,
                                      "residual_after_factor": exc / (pre * fct) - 1, "within_35pct": abs(exc / (pre * fct) - 1) < 0.35}
    json.dump(ved, open(f"{out}/vedl_2008_evidence.json", "w"), indent=1, default=str)
    res["vedl"] = {"factor_rows": len(fac), "nse_records": len(allca), "raw_records": len(raw_hits), "cm_rows": len(px),
                   "boundary": ved.get("boundary_recomputed")}
    json.dump(res, open(f"{out}/independent_summary.json", "w"), indent=1, default=str)
    return res



MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}


def text_dates(txt):
    """All calendar dates written as 'Month D, YYYY' / 'Mon D, YYYY' / 'D Month YYYY' in a text, as ISO strings."""
    t = re.sub(r"\s+", " ", txt)
    out = set()
    for m, d, y in re.findall(r"\b([A-Za-z]{3,9})\.? (\d{1,2}),? (\d{4})", t):
        if m[:3].lower() in MONTHS and 1 <= int(d) <= 31:
            out.add(f"{y}-{MONTHS[m[:3].lower()]:02d}-{int(d):02d}")
    for d, m, y in re.findall(r"\b(\d{1,2})(?:st|nd|rd|th)? ([A-Za-z]{3,9}),? (\d{4})", t):
        if m[:3].lower() in MONTHS and 1 <= int(d) <= 31:
            out.add(f"{y}-{MONTHS[m[:3].lower()]:02d}-{int(d):02d}")
    return out

fetch_out = None
probe_date = None
