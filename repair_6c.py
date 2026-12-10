"""Phase 6C (approved 9 Dec 2026): implement the 6B decisions, Stage 1 adjusted prices, symbol continuity, CA completeness.
Raw files and cm_unified are never written. Outputs: repair/06c/ (one commit per job). Logs print counts only.

  python repair_6c.py labels        extreme-move labels (33 spikes quarantined), 39 index moves, 4 early-ended contracts,
                                    347 previous-close values on 2001-07-02, Phase 3 OHLC cross-reference
  python repair_6c.py completeness  NSE corporate-action coverage by year, type and symbol; candidate unrecorded events
  python repair_6c.py symbols       NSE symbol-change file vs ISIN continuity; approved links only where unambiguous
  python repair_6c.py factors       Stage 1 factor table (splits, bonuses, consolidations) with boundary validation
  python repair_6c.py adjusted      cm_adjusted research series (raw columns kept, adjusted columns added)
  python repair_6c.py validate      independent re-derivation of every output (csv module / separate parser)
"""
import csv, glob, hashlib, io, json, math, os, re, sys, time
from collections import Counter, defaultdict
import pandas as pd
from huggingface_hub import snapshot_download, CommitOperationAdd
import hf_sync
from repair_fo import retry, raw_text

HF = "repair/06c"
B6 = "repair/06b_audit"
OUT = "c6"
FLAGS = "integrity_report/final/audit/flagged_records.csv"
P3OHLC = "repair/03_cm/ohlc/cm_ohlc_investigation.csv"
CA = f"{B6}/sources/nse_corporate_actions/all.csv"
VERSION = "6C-1"
ADJ_VERSION = "6C-2"          # Stage 1 factors / cm_adjusted (parser v2, approved 2026-12-10); 6C-1 preserved under versions/6C-1/
PARSER_VERSION = "stage1-parser-v2"


def dl(local, patterns):
    return retry(snapshot_download, hf_sync.repo_id(), repo_type="dataset", token=hf_sync.api.token, local_dir=local, allow_patterns=patterns)


def commit(files, msg):
    retry(hf_sync.api.create_commit, hf_sync.repo_id(), repo_type="dataset", commit_message=msg,
          operations=[CommitOperationAdd(path_in_repo=f"{HF}/{os.path.relpath(f, OUT)}", path_or_fileobj=f) for f in files])


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def code_sha():
    return sha(__file__)


def cm_path(d):
    y, m, dd = d[:4], d[5:7], d[8:10]
    return [f"history/{y}/cm_bhav/cm_bhav_{y}{m}{dd}.csv.zip", f"data/{y}/{m}/{dd}/cm_bhav.csv.gz"]


def find_raw_line(local, d, symbol, series):
    """Physical line number (1-based) and text of a symbol/series row in the raw CM file of day d."""
    for p in cm_path(d):
        f = f"{local}/{p}"
        if not os.path.exists(f):
            continue
        lines = raw_text(f).splitlines()
        hdr = [h.strip().upper() for h in next(csv.reader([lines[0]]))]
        si = next(i for i, h in enumerate(hdr) if h in ("SYMBOL", "TCKRSYMB"))
        ri = next(i for i, h in enumerate(hdr) if h in ("SERIES", "SCTYSRS"))
        for n, ln in enumerate(lines[1:], 2):
            r = next(csv.reader([ln])) if ln.strip() else []
            if len(r) > max(si, ri) and r[si].strip() == symbol and r[ri].strip() == series:
                return p, n, ln, sha(f)
        return p, "", "", sha(f)
    return "", "", "", ""


def load_cm(local, cols=("date", "symbol", "series", "isin", "open", "high", "low", "close", "prev_close", "volume")):
    df = pd.concat([pd.read_parquet(f, columns=list(cols)) for f in sorted(glob.glob(f"{local}/cm_unified/cm_*.parquet"))], ignore_index=True)
    df["date"] = df.date.astype(str).str[:10]
    return df


# ----------------------------------------------------------------------------------------------------------------------
def labels():
    local = dl("/tmp/lb", [f"{B6}/cm_extreme_moves_classified.csv", f"{B6}/extreme_moves_vs_nse_ca.csv", f"{B6}/index_extreme_moves.csv",
                           f"{B6}/base_adjustments_vs_nse_ca.csv", f"{B6}/early_ended_contracts_investigation.csv", P3OHLC])
    x = pd.read_csv(f"{local}/{B6}/extreme_moves_vs_nse_ca.csv", dtype=str, keep_default_na=False)
    p3 = pd.read_csv(f"{local}/{P3OHLC}", dtype=str, keep_default_na=False)
    p3k = {(r.date, r.symbol, r.series): r.proposed_outcome for r in p3.itertuples()}
    days = sorted(set(x.date) | {"2001-07-02"})
    dl("/tmp/lb", [p for d in days for p in cm_path(d)])
    os.makedirs(OUT, exist_ok=True)
    files, s = [], {}

    lab = {"corporate_action": "documented_exception:corporate_action_unadjusted",
           "first_row": "documented_exception:listing_or_series_start", "resumed": "documented_exception:resumed_after_gap",
           "low_price": "documented_exception:low_price_tick", "nse_base": "unresolved_prev_close_base",
           "spike": "quarantine:unresolved_one_day_spike", "sustained": "unresolved_no_ca_evidence"}
    out = []
    for r in x.itertuples():
        if r.ca_on_date == "True":
            k = "corporate_action"
        else:
            k = next(key for key in ("first_row", "resumed", "low_price", "nse_base", "spike", "sustained") if r.outcome.startswith(key))
        p, n, ln, h = find_raw_line(local, r.date, r.symbol, r.series)
        ph3 = p3k.get((r.date, r.symbol, r.series), "")
        label = lab[k]
        action = "quarantine" if k == "spike" else "label"
        if k == "spike" and ph3.lower().startswith("quarantine"):
            action = "already_quarantined_phase3"   # one quarantine entry only
        out.append({"date": r.date, "symbol": r.symbol, "series": r.series, "open": r.open, "high": r.high, "low": r.low, "close": r.close,
                    "prev_close": r.prev_close, "move_vs_prev_close": r.move_vs_prev_close, "phase6b_outcome": r.outcome,
                    "nse_ca_subject": r.subject, "label": label, "action": action,
                    "linked_issue": "2001-07-02_prev_close_base" if r.date == "2001-07-02" else "",
                    "phase3_ohlc_outcome": ph3, "ohlc_consistent": r.ohlc_consistent,
                    "source_path": p, "raw_line": n, "source_line": ln, "source_sha256": h})
    ex = pd.DataFrame(out)
    ex.to_csv(f"{OUT}/cm_extreme_move_labels.csv", index=False)
    q = ex[ex.action == "quarantine"]
    q.to_csv(f"{OUT}/cm_spike_quarantine_log.csv", index=False)
    files += [f"{OUT}/cm_extreme_move_labels.csv", f"{OUT}/cm_spike_quarantine_log.csv"]
    s["cm_extreme"] = {"records": len(ex), "by_label": ex.label.value_counts().astype(int).to_dict(),
                       "quarantined": len(q), "already_quarantined_phase3": int((ex.action == "already_quarantined_phase3").sum()),
                       "raw_line_found": int((ex.raw_line != "").sum()), "linked_2001_07_02": int((ex.linked_issue != "").sum()),
                       "ohlc_inconsistent": int((ex.ohlc_consistent == "False").sum()),
                       "ohlc_inconsistent_in_phase3": int(((ex.ohlc_consistent == "False") & (ex.phase3_ohlc_outcome != "")).sum()),
                       "phase3_outcomes": ex[ex.phase3_ohlc_outcome != ""].phase3_ohlc_outcome.value_counts().astype(int).to_dict()}

    ix = pd.read_csv(f"{local}/{B6}/index_extreme_moves.csv", dtype=str, keep_default_na=False)
    ix["label"] = "documented_exception:market_wide_move"
    ix.to_csv(f"{OUT}/index_extreme_move_labels.csv", index=False)
    files.append(f"{OUT}/index_extreme_move_labels.csv")
    s["index_extreme"] = {"records": len(ix), "dates": int(ix.record_key.nunique())}

    # 2001-07-02: previous close differs from the 2001-06-29 close on consecutive sessions
    b = pd.read_csv(f"{local}/{B6}/base_adjustments_vs_nse_ca.csv", dtype=str, keep_default_na=False)
    b = b[(b.date == "2001-07-02") & (pd.to_numeric(b.gap_sessions, errors="coerce") == 1)]
    pc = []
    for r in b.itertuples():
        p, n, ln, h = find_raw_line(local, r.date, r.symbol, r.series)
        pc.append({"date": r.date, "symbol": r.symbol, "series": r.series, "prev_close_published": r.prev_close,
                   "close_2001_06_29": r.p_close, "close_2001_07_02": r.close, "label": "unresolved_prev_close_base",
                   "note": "previous close kept as published; no replacement inferred; close unaffected",
                   "extreme_flag_linked": bool(((ex.date == r.date) & (ex.symbol == r.symbol) & (ex.series == r.series)).any()),
                   "source_path": p, "raw_line": n, "source_line": ln, "source_sha256": h})
    pcd = pd.DataFrame(pc)
    pcd.to_csv(f"{OUT}/prev_close_2001_07_02_labels.csv", index=False)
    files.append(f"{OUT}/prev_close_2001_07_02_labels.csv")
    s["prev_close_2001_07_02"] = {"records": len(pcd), "with_linked_extreme_flag": int(pcd.extreme_flag_linked.sum())}

    ee = pd.read_csv(f"{local}/{B6}/early_ended_contracts_investigation.csv", dtype=str, keep_default_na=False)
    ee["label"] = ["unresolved_fo_exit" if sy == "AKRUTI" else "documented_exception:symbol_change_contract_ended" for sy in ee.symbol]
    ee["evidence"] = ["NSE symbol-change file; F&O exit at the Mar 2009 expiry is a separate open question (exclusion circular not found)"
                      if sy == "AKRUTI" else "NSE symbol-change file (effective the session after the last F&O session)" for sy in ee.symbol]
    ee.to_csv(f"{OUT}/early_ended_contract_labels.csv", index=False)
    files.append(f"{OUT}/early_ended_contract_labels.csv")
    s["early_ended"] = ee.label.value_counts().astype(int).to_dict()
    s["code_sha256"], s["version"] = code_sha(), VERSION
    json.dump(s, open(f"{OUT}/labels_summary.json", "w"), indent=1, default=str)
    files.append(f"{OUT}/labels_summary.json")
    commit(files, "phase 6C: 6B labels, spike quarantine, 2001-07-02 previous close, early-ended contracts")
    print(json.dumps({k: v for k, v in s.items() if k != "code_sha256"}, default=str))


# ----------------------------------------------------------------------------------------------------------------------
def ca_type(sj):
    s = sj.lower()
    t = []
    for k, pat in (("bonus", r"bonus"), ("split", r"split|sub-?division"), ("consolidation", r"consolidat"), ("rights", r"\brights?\b"),
                   ("demerger", r"demerg|scheme of arrangement|arrangement"), ("buyback", r"buy ?back"),
                   ("special_dividend", r"special div"), ("dividend", r"div"), ("interest_redemption", r"interest|redemption"),
                   ("meeting", r"agm|egm|meeting")):
        if re.search(pat, s):
            t.append(k)
    return "|".join(t) or "other"


def completeness():
    local = dl("/tmp/cp", [CA, f"{B6}/extreme_moves_vs_nse_ca.csv", "cm_unified/cm_*.parquet"])
    ca = pd.read_csv(f"{local}/{CA}", dtype=str, keep_default_na=False)
    ca["exd"] = pd.to_datetime(ca.exDate, format="%d-%b-%Y", errors="coerce")
    ca["year"] = ca.exd.dt.year
    ca["type"] = ca.subject.map(ca_type)
    ca["has_broadcast_date"] = ca.caBroadcastDate.str.strip().ne("") & ca.caBroadcastDate.ne("-")
    cm = load_cm(local, ("date", "symbol", "series"))
    eq = cm[cm.series == "EQ"]
    sym_year = eq.groupby(eq.date.str[:4]).symbol.nunique()
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for y, g in ca.groupby("year"):
        y = int(y)
        tt = Counter(t for ts in g.type for t in ts.split("|"))
        rows.append({"year": y, "records": len(g), "symbols_with_records": g.symbol.nunique(), "cm_eq_symbols": int(sym_year.get(str(y), 0)),
                     "records_per_100_eq_symbols": round(100 * len(g) / max(1, sym_year.get(str(y), 1)), 1),
                     **{f"type_{k}": tt.get(k, 0) for k in ("dividend", "bonus", "split", "consolidation", "rights", "demerger", "buyback", "special_dividend", "other")},
                     "with_broadcast_date": int(g.has_broadcast_date.sum())})
    cy = pd.DataFrame(rows)
    med = cy[cy.year >= 2006].records_per_100_eq_symbols.median()
    cy["coverage_status"] = ["incomplete_suspected" if r < 0.5 * med else "normal" for r in cy.records_per_100_eq_symbols]
    cy.to_csv(f"{OUT}/ca_coverage_by_year.csv", index=False)
    bysym = ca.groupby("symbol").agg(records=("subject", "size"), first_exdate=("exd", "min"), last_exdate=("exd", "max")).reset_index()
    cmspan = eq.groupby("symbol").date.agg(["min", "max"]).rename(columns={"min": "cm_first", "max": "cm_last"}).reset_index()
    bs = cmspan.merge(bysym, on="symbol", how="left").fillna({"records": 0})
    bs["no_ca_records"] = bs.records == 0
    bs.to_csv(f"{OUT}/ca_coverage_by_symbol.csv", index=False)
    # candidate unrecorded split/bonus: extreme drop close to a simple ratio with no NSE record that day
    x = pd.read_csv(f"{local}/{B6}/extreme_moves_vs_nse_ca.csv", dtype=str, keep_default_na=False)
    x["ratio"] = pd.to_numeric(x.close, errors="coerce") / pd.to_numeric(x.prev_close, errors="coerce")
    common = {0.5: "1:1 bonus or 2:1 split", 1 / 3: "2:1 bonus or 3:1 split", 0.2: "5:1 split", 0.1: "10:1 split", 0.25: "3:1 bonus or 4:1 split",
              2 / 3: "1:2 bonus"}
    def near(rt):
        for v, n in common.items():
            if rt and abs(rt / v - 1) <= 0.05:
                return n
        return ""
    x["pattern"] = x.ratio.map(near)
    cand = x[(x.ca_on_date == "False") & (x.pattern != "")]
    cand[["date", "symbol", "series", "prev_close", "close", "ratio", "pattern", "outcome"]].to_csv(f"{OUT}/candidate_unrecorded_corporate_actions.csv", index=False)
    s = {"ca_records": len(ca), "years": len(cy), "median_records_per_100_eq_symbols_2006_on": med,
         "years_incomplete_suspected": cy[cy.coverage_status != "normal"].year.tolist(),
         "type_totals": dict(Counter(t for ts in ca.type for t in ts.split("|"))),
         "records_with_broadcast_date": int(ca.has_broadcast_date.sum()),
         "eq_symbols_without_any_ca_record": int(bs.no_ca_records.sum()), "eq_symbols": len(bs),
         "candidate_unrecorded_events": len(cand), "candidate_by_year_lt_2005": int((cand.date < "2005").sum()),
         "code_sha256": code_sha(), "version": VERSION}
    json.dump(s, open(f"{OUT}/ca_completeness_summary.json", "w"), indent=1, default=str)
    files = [f"{OUT}/ca_coverage_by_year.csv", f"{OUT}/ca_coverage_by_symbol.csv", f"{OUT}/candidate_unrecorded_corporate_actions.csv",
             f"{OUT}/ca_completeness_summary.json"]
    commit(files, "phase 6C: corporate-action completeness register")
    print(json.dumps({k: v for k, v in s.items() if k != "code_sha256"}, default=str))


# ----------------------------------------------------------------------------------------------------------------------
def symbols():
    local = dl("/tmp/sy", [f"{B6}/probe/nse_symbolchange.csv", f"{B6}/symbol_changes_by_isin.csv", "cm_unified/cm_*.parquet"])
    raw = open(f"{local}/{B6}/probe/nse_symbolchange.csv", encoding="latin-1").read()
    rows = list(csv.reader(io.StringIO(raw)))
    hdr, body = rows[0], [r for r in rows[1:] if len(r) >= 4]
    nse = pd.DataFrame([{"company": r[0].strip(), "old": r[1].strip().upper(), "new": r[2].strip().upper(), "eff_raw": r[3].strip(), "nse_line": i}
                        for i, r in enumerate(body, 2)])
    nse["effective"] = pd.to_datetime(nse.eff_raw, format="%d-%b-%Y", errors="coerce").dt.strftime("%Y-%m-%d")
    isn = pd.read_csv(f"{local}/{B6}/symbol_changes_by_isin.csv", dtype=str, keep_default_na=False)
    cm = load_cm(local, ("date", "symbol", "series", "isin"))
    cm = cm[cm.series.isin(["EQ", "BE", "BZ", "SM", "ST"])]
    span = cm.groupby("symbol").date.agg(["min", "max"])
    sessions = sorted(cm.date.unique())
    import bisect
    def next_session(d):
        i = bisect.bisect_left(sessions, d)
        return sessions[i] if i < len(sessions) else ""
    isin_pairs = {(r.old_symbol, r.new_symbol): r for r in isn.itertuples()}
    used_isin = set()
    out = []
    old_counts = Counter(nse.old)
    for r in nse.itertuples():
        o, n = r.old, r.new
        ol = span["max"].get(o, "")
        nf = span["min"].get(n, "")
        ip = isin_pairs.get((o, n))
        if ip is not None:
            used_isin.add((o, n))
        in_cm = bool(ol) and bool(nf)
        eff_ns = next_session(r.effective) if isinstance(r.effective, str) else ""
        timing_ok = in_cm and nf >= ol and (nf <= eff_ns or nf == r.effective) and ol < (r.effective or "9999")
        if not isinstance(r.effective, str):
            st = "ambiguous:unparsed_effective_date"
        elif old_counts[o] > 1 and ip is None:
            st = "ambiguous:old_symbol_changed_more_than_once"
        elif ip is not None and timing_ok:
            st = "linked:nse_record_and_isin_agree"
        elif ip is not None:
            st = "ambiguous:isin_agrees_timing_differs"
        elif in_cm and timing_ok and r.effective < "2011-07-01":
            st = "linked:nse_record_and_cm_timing (pre-ISIN period)"
        elif in_cm and timing_ok:
            st = "ambiguous:nse_record_no_isin_continuity"
        elif not in_cm:
            st = "not_applicable:symbol_not_in_cm_equity_series"
        else:
            st = "ambiguous:timing_inconsistent"
        out.append({"nse_line": r.nse_line, "company": r.company, "old_symbol": o, "new_symbol": n, "effective_date": r.effective,
                    "old_last_cm": ol, "new_first_cm": nf, "isin": ip.isin if ip is not None else "", "status": st,
                    "join_histories": st.startswith("linked")})
    sm = pd.DataFrame(out)
    for r in isn.itertuples():
        if (r.old_symbol, r.new_symbol) not in used_isin:
            sm = pd.concat([sm, pd.DataFrame([{"nse_line": "", "company": "", "old_symbol": r.old_symbol, "new_symbol": r.new_symbol,
                                               "effective_date": "", "old_last_cm": r.old_last, "new_first_cm": r.new_first, "isin": r.isin,
                                               "status": "ambiguous:isin_only_no_nse_record", "join_histories": False}])], ignore_index=True)
    os.makedirs(OUT, exist_ok=True)
    sm.to_csv(f"{OUT}/symbol_continuity.csv", index=False)
    links = sm[sm.join_histories]
    # chains: a symbol must not map to two different successors
    dup_old = links.old_symbol.duplicated(keep=False).sum()
    s = {"nse_records": len(nse), "isin_changes": len(isn), "status": sm.status.value_counts().astype(int).to_dict(),
         "linked": len(links), "linked_old_symbol_with_two_successors": int(dup_old), "isin_changes_matched_to_nse": len(used_isin),
         "nse_source_sha256": sha(f"{local}/{B6}/probe/nse_symbolchange.csv"), "code_sha256": code_sha(), "version": VERSION}
    json.dump(s, open(f"{OUT}/symbol_continuity_summary.json", "w"), indent=1, default=str)
    commit([f"{OUT}/symbol_continuity.csv", f"{OUT}/symbol_continuity_summary.json"], "phase 6C: symbol continuity")
    print(json.dumps({k: v for k, v in s.items() if not k.endswith("sha256")}, default=str))


# ----------------------------------------------------------------------------------------------------------------------
RS = r"(?:rs\.?|re\.?|inr)?\s*([0-9]+(?:\.[0-9]+)?)"


def parse_components_v1(subject):
    """[6C-1, superseded] Stage 1 components of one NSE record. Convention: adjusted = raw x product of factors of events with ex-session AFTER the row date.
    bonus a:b -> b/(a+b); split FV X->Y (Y<X) -> Y/X; consolidation FV X->Y (Y>X) -> Y/X.
    Returns ({kind: factor}, derivation text) or ({}, reason). Bonus debentures / preference shares are not share bonuses."""
    s = subject.lower().replace(",", " ")
    comp, parts = {}, []
    if re.search(r"bonus\s*(?:issue\s*of\s*)?(?:deb|ncd|pref|redeemable)", s) or re.search(r"bonus\s*\w*\s*debenture", s):
        return {}, "bonus_debenture_or_preference_not_stage1"
    bon = re.findall(r"bonus[^0-9:]{0,12}?([0-9]+)\s*:\s*([0-9]+)", s)
    if len(set(bon)) > 1:
        return {}, "more_than_one_bonus_ratio_in_text"
    for a_, b_ in set(bon):
        a_, b_ = int(a_), int(b_)
        if a_ <= 0 or b_ <= 0:
            return {}, "bonus_ratio_invalid"
        comp["bonus"] = b_ / (a_ + b_)
        parts.append(f"bonus {a_}:{b_} -> {b_}/{a_ + b_}")
    mm = re.search(r"split|sub-?division|consolidat", s)
    if mm:
        m = re.search(r"from\s*" + RS + r"[^0-9]*?to\s*" + RS, s[mm.start():]) or re.search(RS + r"\s*/?-?\s*(?:per share)?\s*to\s*" + RS, s[mm.start():])
        if not m:
            return {}, "fv_change_values_not_found"
        x, y = float(m.group(1)), float(m.group(2))
        if x <= 0 or y <= 0 or x == y:
            return {}, "fv_change_values_invalid"
        kind = "split" if y < x else "consolidation"
        if ("consolidat" in s) != (kind == "consolidation"):
            return {}, "fv_direction_conflicts_with_text"
        comp[kind] = y / x
        parts.append(f"{kind} FV {x:g}->{y:g} -> {y / x:g}")
    if not comp:
        return {}, "no_stage1_ratio_in_text"
    return comp, "; ".join(parts)


BON = re.compile(r"\bbon\b(?=\s*[-:.]?\s*\d+\s*:\s*\d+)", re.I)
SPL = re.compile(r"\bspl(?=\s*[-:.]?\s*(?:from\s*)?(?:rs\.?|re\.?)?\s*[0-9.]+\s*/?-?\s*to\s*(?:rs|re)?\.?\s*[0-9])", re.I)


NON_EQUITY = re.compile(r"\bbon(?:us)?\b[^0-9:;/|]{0,30}?\b(?:ncrps|ocrps|crps|rps|redeemable|preference|pref|debentures?|deb|ncds?|warrants?|bonds?)\b", re.I)


def parse_components(subject):
    """Stage 1 parser v2 (approved 2026-12-10). Security type first: a bonus of preference shares, debentures, NCDs, warrants or
    bonds is not an equity bonus and yields no factor. Then NSE's pre-2011 abbreviations: 'Bon a:b' = bonus, 'Spl Rs X To Rs Y'
    = face-value split (only when a face-value pair follows, so special dividends are untouched). Then the v1 ratio rules."""
    if NON_EQUITY.search(subject):
        return {}, "bonus_of_non_equity_security_not_stage1"
    t = BON.sub("bonus", SPL.sub("split", subject))
    if re.search(r"bonus", t, re.I) and re.search(r"\bspl\b(?!\s*[-.]?\s*(?:div|rs|re)\b)", t, re.I):
        return {}, "spl_abbreviation_without_face_values"     # e.g. 'Agm/Spl/Bon-1:1': a split is announced but its ratio is not in the text
    return parse_components_v1(t)


def parse_components_v2(subject):
    return parse_components(subject)


def price_series(cm_by_symbol, symbols):
    """One close per day across the given symbols (same company: CA symbol, ISIN-sharing and linked predecessor symbols)."""
    parts = [cm_by_symbol[s] for s in symbols if s in cm_by_symbol]
    if not parts:
        return [], []
    g = pd.concat(parts).sort_values(["date", "p"]).drop_duplicates("date")
    return g.date.tolist(), g.close.tolist()


def company_symbols(sym, isin, links_back, isin_syms):
    out, todo = {sym}, [sym]
    while todo:
        x = todo.pop()
        for y in links_back.get(x, ()):
            if y not in out:
                out.add(y)
                todo.append(y)
    out |= isin_syms.get(isin, set())
    return sorted(out)


def factors():
    local = dl("/tmp/fa", [CA, "cm_unified/cm_*.parquet", f"{HF}/symbol_continuity.csv"])
    ca = pd.read_csv(f"{local}/{CA}", dtype=str, keep_default_na=False)
    ca["exd"] = pd.to_datetime(ca.exDate, format="%d-%b-%Y", errors="coerce").dt.strftime("%Y-%m-%d")
    ca["nse_row"] = range(2, len(ca) + 2)
    v1_scope = ca.subject.str.contains(r"bonus|split|sub-?division|consolidat", case=False, regex=True)
    scope = v1_scope | ca.subject.str.contains(SPL) | ca.subject.str.contains(BON)
    # every NSE record re-processed: v1 and v2 classification side by side
    cl = ca[["nse_row", "symbol", "isin", "exDate", "subject"]].copy()
    cl["v1_in_scope"], cl["v2_in_scope"] = v1_scope.values, scope.values
    p1 = [parse_components_v1(x) if f else ({}, "") for x, f in zip(ca.subject, v1_scope)]
    p2 = [parse_components(x) if f else ({}, "") for x, f in zip(ca.subject, scope)]
    cl["v1_components"], cl["v1_reason"] = [json.dumps(a, sort_keys=True) for a, _ in p1], [b for _, b in p1]
    cl["v2_components"], cl["v2_reason"] = [json.dumps(a, sort_keys=True) for a, _ in p2], [b for _, b in p2]
    cl["changed"] = (cl.v1_in_scope != cl.v2_in_scope) | (cl.v1_components != cl.v2_components)
    cl["parser_version"] = PARSER_VERSION
    os.makedirs(OUT, exist_ok=True)
    cl.to_csv(f"{OUT}/ca_stage1_classification.csv", index=False)
    st1 = ca[scope].copy()
    pc = [parse_components(x) for x in st1.subject]
    st1["components"] = [json.dumps(c[0]) for c in pc]
    st1["derivation"] = [c[1] for c in pc]
    sc = pd.read_csv(f"{local}/{HF}/symbol_continuity.csv", dtype=str, keep_default_na=False)
    links_back = defaultdict(set)
    for r in sc[sc.join_histories == "True"].itertuples():
        links_back[r.new_symbol].add(r.old_symbol)
    cm = load_cm(local, ("date", "symbol", "series", "isin", "close"))
    cm = cm[cm.series.isin(["EQ", "BE", "BZ", "SM", "ST"])]
    isin_syms = defaultdict(set)
    for i_, s_ in cm[cm["isin"].fillna("") != ""][["isin", "symbol"]].drop_duplicates().itertuples(index=False):
        isin_syms[i_].add(s_)
    pri = {"EQ": 0, "BE": 1, "BZ": 2, "SM": 3, "ST": 4}
    cm["p"] = cm.series.map(pri)
    cm = cm.sort_values(["symbol", "date", "p"]).drop_duplicates(["symbol", "date"])
    cm_by_symbol = {s: g[["date", "close", "p"]] for s, g in cm.groupby("symbol")}
    import bisect
    ev = []
    for (sym, d), g in st1.groupby(["symbol", "exd"]):
        kinds = defaultdict(set)
        for c in g.components:
            for k, v in json.loads(c).items():
                kinds[k].add(round(v, 10))
        reasons = sorted({x for x, c in zip(g.derivation, g.components) if c == "{}"})
        if any(len(v) > 1 for v in kinds.values()):
            ps, f, der = "conflicting_records", None, "conflicting ratios for the same event type"
        elif kinds:
            f = math.prod(next(iter(v)) for v in kinds.values())
            ps, der = "parsed", "; ".join(sorted({x for x, c in zip(g.derivation, g.components) if c != "{}"}))
        else:
            ps, f, der = "unparsed:" + "|".join(reasons), None, ""
        isin = g["isin"].iloc[0]
        syms = company_symbols(sym, isin, links_back, isin_syms)
        rec = {"symbol": sym, "ex_date": d, "isin": isin, "series": g.series.iloc[0], "nse_subject": " || ".join(sorted(set(g.subject))),
               "nse_records": len(g), "components": json.dumps({k: sorted(v) for k, v in kinds.items()}),
               "announcement_date": next((x for x in g.caBroadcastDate if x.strip() not in ("", "-")), ""),
               "record_date": next((x for x in g.recDate if x.strip() not in ("", "-")), ""),
               "factor": "" if f is None else f, "derivation": der, "parse_status": ps, "apply_symbols": "|".join(syms),
               "status": "", "pre_session": "", "pre_close": "", "ex_session": "", "ex_close": "", "residual_move_after_factor": ""}
        dts, cls_ = price_series(cm_by_symbol, syms)
        i = bisect.bisect_left(dts, d) if dts else 0
        if ps != "parsed":
            rec["status"] = "not_applied:" + ps
        elif not dts or i == 0 or i >= len(dts):
            rec["status"] = "not_applied:no_cm_prices_around_ex_date"
        else:
            pc_, xc = cls_[i - 1], cls_[i]
            implied = xc / pc_ if pc_ else 0
            if implied <= 0:
                rec["status"] = "not_applied:bad_price"
            else:
                resid = math.log(implied) - math.log(f)
                ok = abs(resid) < abs(math.log(implied)) and abs(resid) <= math.log(1.35)
                rec["status"] = ("applied:boundary_consistent" if ok else "not_applied:boundary_inconsistent") + ("|first_session_after_ex_date" if dts[i] != d else "")
                rec.update(pre_session=dts[i - 1], pre_close=pc_, ex_session=dts[i], ex_close=xc, residual_move_after_factor=round(math.exp(resid) - 1, 4))
        ev.append(rec)
    fe = pd.DataFrame(ev)
    # reviewer holds: events not to apply until re-reviewed (decision 2026-12-10)
    HOLD = {("VEDL", "2008-08-08"): "held_pending_review:reviewer_decision_2026-12-10_keep_unapplied (prices exist under predecessor SESAGOA)"}
    for (hs, hd), why in HOLD.items():
        m_ = (fe.symbol == hs) & (fe.ex_date == hd)
        fe.loc[m_, "status"] = "not_applied:" + why
    # the same event recorded under two symbols of one company must be applied once
    fe["company_key"] = [i if i else a for i, a in zip(fe["isin"], fe.apply_symbols)]
    app = fe.status.str.startswith("applied")
    dup = app & fe[app].duplicated(["company_key", "ex_session", "factor"], keep="first").reindex(fe.index, fill_value=False)
    fe.loc[dup, "status"] = "not_applied:duplicate_of_same_company_event"
    fe["applied"] = fe.status.str.startswith("applied")
    fe["convention"] = ("adjusted = raw x product(factor of applied events with ex_session > row date) over apply_symbols; prices before the "
                        "event are multiplied, prices on/after ex_session unchanged; volume divided by the same product")
    fe["availability"] = ["announcement_date recorded" if a else "NSE gives no announcement date; treat as known no earlier than ex_session"
                          for a in fe.announcement_date]
    fe["version"] = ADJ_VERSION
    fe["parser_version"] = PARSER_VERSION
    os.makedirs(OUT, exist_ok=True)
    fe.to_csv(f"{OUT}/adjustment_factors.csv", index=False)
    s = {"nse_stage1_records": len(st1), "events": len(fe), "parse_status": fe.parse_status.value_counts().astype(int).to_dict(),
         "status": fe.status.str.split("|").str[0].value_counts().astype(int).to_dict(), "applied": int(fe.applied.sum()),
         "applied_via_other_symbol": int((fe.applied & fe.apply_symbols.str.contains("\\|")).sum()),
         "applied_by_year": fe[fe.applied].ex_date.str[:4].value_counts().sort_index().astype(int).to_dict(),
         "applied_with_announcement_date": int((fe.applied & (fe.announcement_date != "")).sum()),
         "ca_records_processed": len(ca), "classification_changed_v1_to_v2": int(cl.changed.sum()), "parser_version": PARSER_VERSION,
         "previous_version_preserved_at": f"{HF}/versions/6C-1/",
         "ca_source_sha256": sha(f"{local}/{CA}"), "code_sha256": code_sha(), "version": ADJ_VERSION}
    json.dump(s, open(f"{OUT}/adjustment_factors_summary.json", "w"), indent=1, default=str)
    commit([f"{OUT}/adjustment_factors.csv", f"{OUT}/adjustment_factors_summary.json", f"{OUT}/ca_stage1_classification.csv"],
           f"phase 6C: Stage 1 adjustment factors {ADJ_VERSION} ({PARSER_VERSION})")
    print(json.dumps({k: v for k, v in s.items() if not k.endswith("sha256")}, default=str))


def adjusted():
    local = dl("/tmp/ad", [f"{HF}/adjustment_factors.csv", "cm_unified/cm_*.parquet"])
    fe = pd.read_csv(f"{local}/{HF}/adjustment_factors.csv", dtype=str, keep_default_na=False)
    fe = fe[fe.applied == "True"]
    ev = defaultdict(list)
    for r in fe.itertuples():
        for sy in r.apply_symbols.split("|"):
            ev[sy].append((r.ex_session, float(r.factor)))
    os.makedirs(f"{OUT}/cm_adjusted", exist_ok=True)
    files, tot, built = [], Counter(), {}
    for f in sorted(glob.glob(f"{local}/cm_unified/cm_*.parquet")):
        y = re.search(r"cm_(\d{4})", f).group(1)
        df = pd.read_parquet(f)
        d = df.date.astype(str).str[:10]
        fac = pd.Series(1.0, index=df.index)
        for sym in set(df.symbol) & set(ev):
            m = df.symbol == sym
            for xs, fv in ev[sym]:
                fac[m & (d < xs)] *= fv
        df["adj_factor"] = fac
        for c in ("open", "high", "low", "close", "last", "prev_close"):
            if c in df:
                df[f"adj_{c}"] = pd.to_numeric(df[c], errors="coerce") * fac
        df["adj_volume"] = pd.to_numeric(df.volume, errors="coerce") / fac
        df["adjustment_version"] = ADJ_VERSION
        p = f"{OUT}/cm_adjusted/cm_adjusted_{y}.parquet"
        df.to_parquet(p, index=False)
        files.append(p)
        tot["rows"] += len(df)
        tot["rows_adjusted"] += int((fac != 1.0).sum())
        built[y] = {"cm_unified_sha256": sha(f), "rows": len(df), "last_date": str(d.max())}
    s = {"built_from_cm_unified": built, "staleness_rule": "valid only while each cm_unified year file still has the SHA-256 recorded here; "
         "cm_unified is extended daily, so a loader must rebuild or refuse when a hash differs", "rows": tot["rows"], "rows_with_factor_not_1": tot["rows_adjusted"], "events_applied": len(fe), "symbols": len(ev),
         "description": "Adjusted for verified, recorded NSE splits, bonuses and consolidations only (Stage 1). Coverage before 2005 is incomplete. Not fully adjusted.",
         "code_sha256": code_sha(), "factors_sha256": sha(f"{local}/{HF}/adjustment_factors.csv"), "version": ADJ_VERSION,
         "parser_version": PARSER_VERSION, "previous_version_preserved_at": f"{HF}/versions/6C-1/"}
    json.dump(s, open(f"{OUT}/cm_adjusted/summary.json", "w"), indent=1)
    files.append(f"{OUT}/cm_adjusted/summary.json")
    commit(files, f"phase 6C: cm_adjusted Stage 1 research series {ADJ_VERSION}")
    print(json.dumps({k: v for k, v in s.items() if not k.endswith("sha256")}))


# ----------------------------------------------------------------------------------------------------------------------
def validate():
    """Independent checks with separate parsing (csv module, own factor parser, own boundary test)."""
    local = dl("/tmp/va", [f"{HF}/*.csv", f"{HF}/*.json", f"{HF}/cm_adjusted/*", CA, "cm_unified/cm_*.parquet", f"{B6}/probe/nse_symbolchange.csv"])
    R = lambda n: list(csv.DictReader(open(f"{local}/{HF}/{n}", newline="", encoding="latin-1")))
    res, fails = {}, []

    def check(k, c, d=""):
        res[k] = bool(c)
        if not c:
            fails.append(f"{k} {d}")
    # labels: one label per record, 33 quarantined, no double quarantine, raw lines present
    ex = R("cm_extreme_move_labels.csv")
    keys = [(r["date"], r["symbol"], r["series"]) for r in ex]
    check("extreme_one_label_per_record", len(keys) == len(set(keys)) == 3455, len(set(keys)))
    oh = [r for r in ex if r["ohlc_consistent"] == "False"]
    res["ohlc_inconsistent_rows"] = len(oh)
    check("ohlc_inconsistent_are_no_trade_rows", all(float(r["open"]) == float(r["high"]) == float(r["low"]) == 0 for r in oh), len(oh))
    q = [r for r in ex if r["action"] == "quarantine"]
    check("spike_quarantine_count", len(q) + sum(r["action"] == "already_quarantined_phase3" for r in ex) == 33, len(q))
    check("spike_quarantine_excludes_ca_record", all(r["nse_ca_subject"] == "" for r in q))
    check("quarantine_log_equals_labels", {(r["date"], r["symbol"], r["series"]) for r in R("cm_spike_quarantine_log.csv")} == {(r["date"], r["symbol"], r["series"]) for r in q})
    dl("/tmp/va", sorted({r["source_path"] for r in ex if r["source_path"]} | {r["source_path"] for r in R("prev_close_2001_07_02_labels.csv") if r["source_path"]}))
    bad = 0
    import zipfile, gzip
    cache = {}
    for r in ex + R("prev_close_2001_07_02_labels.csv"):
        p = r["source_path"]
        if not p:
            bad += 1
            continue
        if p not in cache:
            b = open(f"/tmp/va/{p}", "rb").read()
            if p.endswith(".zip"):
                b = zipfile.ZipFile(io.BytesIO(b)).read(zipfile.ZipFile(io.BytesIO(b)).namelist()[0])
            elif p.endswith(".gz"):
                b = gzip.decompress(b)
            cache[p] = b.decode("latin-1").splitlines()
        ln = cache[p][int(r["raw_line"]) - 1]
        bad += ln != r["source_line"] or hashlib.sha256(open(f"/tmp/va/{p}", "rb").read()).hexdigest() != r["source_sha256"]
    check("raw_lines_and_hashes_verified", bad == 0, bad)
    pc = R("prev_close_2001_07_02_labels.csv")
    check("prev_close_2001_07_02_count", len(pc) == 347, len(pc))
    check("prev_close_linked_extreme_118", sum(r["extreme_flag_linked"] == "True" for r in pc) == 118)
    check("index_moves_39", len(R("index_extreme_move_labels.csv")) == 39)
    el = {r["symbol"]: r["label"] for r in R("early_ended_contract_labels.csv")}
    check("early_ended_labels", el.get("AKRUTI") == "unresolved_fo_exit" and sum(v.startswith("documented_exception:symbol_change") for v in el.values()) == 3)

    # factors: re-parse NSE text independently and recompute boundary checks from cm_unified
    fe = R("adjustment_factors.csv")
    def my_kinds(t):
        t = t.lower()
        # security type: only equity-share bonuses count
        if "bon" in t and re.search(r"deb|preference|ncrps|\brps\b|\bncd|warrant|redeemable", t):
            return {}
        t = re.sub(r"\bbon\b", "bonus", t)
        t = re.sub(r"\bspl(?=[^a-z0-9]{0,4}(?:rs|re)?\.?\s*[0-9.]+\s*/?-?\s*to)", "split", t)
        if "bonus" in t and re.search(r"\bspl\s*/", t):
            return {}
        k = {}
        for a_, b_ in re.findall(r"bonus[^0-9:]*?([0-9]+)\s*:\s*([0-9]+)", t):
            k["bonus"] = int(b_) / (int(a_) + int(b_))
        mm = re.search(r"split|sub-?division|consolidat", t)
        if mm:
            tail = t[mm.start():]
            pair = re.search(r"([0-9]+(?:\.[0-9]+)?)[^0-9]{0,40}?(?<![a-z])to\s*(?:rs|re|inr)?\.?\s*([0-9]+(?:\.[0-9]+)?)", tail)
            if pair:
                k["fv"] = float(pair.group(2)) / float(pair.group(1))
        return k
    mism, mism_detail, mism_flags = 0, [], Counter()
    for r in fe:
        if r["parse_status"] == "parsed":
            kk = defaultdict(set)
            for sub in r["nse_subject"].split(" || "):
                for k_, v_ in my_kinds(sub).items():
                    kk[k_].add(round(v_, 8))
            ok = all(len(v) == 1 for v in kk.values()) and kk and abs(math.prod(next(iter(v)) for v in kk.values()) - float(r["factor"])) < 1e-6
            mism += not ok
            if not ok:
                t_ = r["nse_subject"].lower()
                mism_detail.append({"symbol": r["symbol"], "ex_date": r["ex_date"], "subject": r["nse_subject"], "factor": r["factor"],
                                    "independent": {k_: sorted(v) for k_, v in kk.items()}})
                for flag, cond in (("independent_empty", not kk), ("independent_multiple_values", any(len(v) > 1 for v in kk.values())),
                                   ("has_spl", bool(re.search(r"\bspl", t_))), ("has_bon_abbrev", bool(re.search(r"\bbon\b", t_))),
                                   ("has_bonus_word", "bonus" in t_), ("has_split_word", bool(re.search(r"split|sub-?div|consolidat", t_))),
                                   ("has_non_equity_word", bool(re.search(r"deb|preference|ncrps|\brps\b|\bncd|warrant|redeemable", t_))),
                                   ("multiple_nse_records", " || " in t_), ("before_2011", r["ex_date"] < "2011"),
                                   ("main_has_bonus", "bonus" in r["components"]), ("main_has_split", "split" in r["components"]),
                                   ("main_has_consolidation", "consolidation" in r["components"]), ("indep_has_fv", "fv" in kk),
                                   ("indep_has_bonus", "bonus" in kk), ("text_has_from", " from " in f" {t_} "), ("text_has_each", "each" in t_),
                                   ("text_has_equity_share", "equity share" in t_), ("text_has_paise_or_decimal", bool(re.search(r"paise|[0-9]\.[0-9]", t_))),
                                   ("text_has_capital_reduction", "reduction" in t_), ("text_has_scheme", "scheme" in t_)):
                    mism_flags[flag] += bool(cond)
    check("factors_reparsed_independently", mism == 0, mism)
    res["reparse_mismatch_flag_counts"] = dict(mism_flags)
    mismatch_detail_private = mism_detail      # written to HF only (validation_detail.json), never printed
    cm = load_cm(local, ("date", "symbol", "series", "close", "volume"))
    cm = cm[cm.series.isin(["EQ", "BE", "BZ", "SM", "ST"])]
    pri = {"EQ": 0, "BE": 1, "BZ": 2, "SM": 3, "ST": 4}
    cm = cm.assign(p=cm.series.map(pri)).sort_values(["symbol", "date", "p"]).drop_duplicates(["symbol", "date"])
    idx = {s: g for s, g in cm.groupby("symbol")}
    bmis = 0
    for r in fe:
        if not r["status"].startswith("applied"):
            continue
        g = pd.concat([idx[x] for x in r["apply_symbols"].split("|") if x in idx]).sort_values(["date", "p"]).drop_duplicates("date")
        pre = g[g.date < r["ex_date"]].tail(1)
        post = g[g.date >= r["ex_date"]].head(1)
        imp = float(post.close.iloc[0]) / float(pre.close.iloc[0])
        resid = math.log(imp) - math.log(float(r["factor"]))
        bmis += not (abs(resid) < abs(math.log(imp)) and abs(resid) <= math.log(1.35))
    check("applied_events_boundary_recomputed", bmis == 0, bmis)
    applied = [r for r in fe if r["applied"] == "True"]
    check("applied_only_stage1_types", all(re.search(r"bonus|split|sub-?division|consolidat|\bbon\b|\bspl\b", r["nse_subject"], re.I) for r in applied))
    check("no_applied_factor_from_non_equity_bonus", not [r for r in applied if re.search(r"ncrps|\brps\b|preference|debenture|\bncd", r["nse_subject"], re.I)])
    check("factor_table_parser_version", all(r.get("parser_version") == PARSER_VERSION and r["version"] == ADJ_VERSION for r in fe))
    # adjusted series: raw columns identical, factor recomputed independently, row counts equal
    evs = defaultdict(list)
    for r in applied:
        for x in r["apply_symbols"].split("|"):
            evs[x].append((r["ex_session"], float(r["factor"])))
    check("applied_events_unique_per_company", len({(r["company_key"], r["ex_session"]) for r in applied}) == len(applied))
    raw_cells_diff = rows = rows_bad = 0
    for f in sorted(glob.glob(f"{local}/cm_unified/cm_*.parquet")):
        y = re.search(r"cm_(\d{4})", f).group(1)
        raw = pd.read_parquet(f)
        adj = pd.read_parquet(f"{local}/{HF}/cm_adjusted/cm_adjusted_{y}.parquet")
        rows += len(raw)
        if len(raw) != len(adj):
            fails.append(f"rows_{y}")
            continue
        for c in raw.columns:
            a, b = raw[c].astype(str).values, adj[c].astype(str).values
            raw_cells_diff += int((a != b).sum())
        d = raw.date.astype(str).str[:10].values
        sy = raw.symbol.values
        want = [math.prod(fv for xs, fv in evs.get(s, ()) if dd < xs) for s, dd in zip(sy, d)]
        rows_bad += int(sum(abs(w - g) > 1e-9 for w, g in zip(want, adj.adj_factor.values)))
        cl = pd.to_numeric(raw.close, errors="coerce").values
        rows_bad += int(sum(abs(c * w - a) > 1e-6 * max(1, abs(a)) for c, w, a in zip(cl, want, adj.adj_close.values) if c == c and a == a))
    check("adjusted_raw_columns_identical", raw_cells_diff == 0, raw_cells_diff)
    check("adjusted_factor_and_close_recomputed", rows_bad == 0, rows_bad)
    res["adjusted_rows"] = rows
    # symbols: every linked pair satisfies the rules; no symbol mapped to two successors
    sm = R("symbol_continuity.csv")
    links = [r for r in sm if r["join_histories"] == "True"]
    check("links_old_unique", len({r["old_symbol"] for r in links}) == len(links))
    check("links_timing", all(r["new_first_cm"] >= r["old_last_cm"] for r in links))
    check("links_have_nse_record", all(r["nse_line"] != "" for r in links))
    nse_rows = sum(1 for r in csv.reader(open(f"{local}/{B6}/probe/nse_symbolchange.csv", encoding="latin-1")) if len(r) >= 4) - 1
    check("every_nse_record_classified", sum(1 for r in sm if r["nse_line"] != "") == nse_rows, nse_rows)
    res["failures"], res["all_passed"] = fails, not fails
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(f"{OUT}/validation.json", "w"), indent=1)
    json.dump({"reparse_mismatch_detail": mismatch_detail_private}, open(f"{OUT}/validation_detail.json", "w"), indent=1)
    commit([f"{OUT}/validation.json", f"{OUT}/validation_detail.json"], "phase 6C: independent validation")
    print(json.dumps(res))
    if fails:
        sys.exit(1)


def press():
    """Nifty Indices press-release archive: list, download index-change releases, extract text (evidence for index_membership)."""
    import requests
    from pypdf import PdfReader
    s = requests.Session()
    s.headers.update({"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126 Safari/537.36"})
    r = s.get("https://niftyindices.com/media", timeout=60)
    html = r.text
    os.makedirs(f"{OUT}/press", exist_ok=True)
    open(f"{OUT}/press/media_page.html", "w").write(html)
    items = []
    for m in re.finditer(r'<a[^>]+href="([^"]*Press_Release/[^"]+)"[^>]*>(.*?)</a>', html, re.I | re.S):
        href, title = m.group(1), re.sub(r"<[^>]+>|\s+", " ", m.group(2)).strip()
        url = href if href.startswith("http") else "https://niftyindices.com" + ("" if href.startswith("/") else "/") + href
        dm = re.search(r"ind_prs(\d{2})(\d{2})(\d{4})", href)
        items.append({"url": url, "title": title, "release_date": f"{dm.group(3)}-{dm.group(2)}-{dm.group(1)}" if dm else ""})
    idx = pd.DataFrame(items).drop_duplicates("url")
    pat = r"change|replace|inclusion|exclusion|reconstitut|rebalanc|maintenance|constituent"
    idx["index_change_title"] = idx.title.str.contains(pat, case=False, regex=True)
    sel = idx[idx.index_change_title]
    texts, meta = [], []
    for r_ in sel.itertuples():
        name = r_.url.rsplit("/", 1)[-1]
        p = f"{OUT}/press/pdf/{name if name.lower().endswith('.pdf') else name + '.pdf'}"
        os.makedirs(os.path.dirname(p), exist_ok=True)
        st, n50, txt = "", False, ""
        for attempt in range(3):
            try:
                rr = s.get(r_.url, timeout=60)
                st = rr.status_code
                if st == 200 and rr.content[:4] == b"%PDF":
                    open(p, "wb").write(rr.content)
                    txt = "\n".join((pg.extract_text() or "") for pg in PdfReader(io.BytesIO(rr.content)).pages)
                    break
            except Exception as e:
                st = type(e).__name__
            time.sleep(3)
        t = txt.upper()
        n50 = bool(re.search(r"NIFTY ?50\b|S&P CNX NIFTY\b|CNX NIFTY\b(?! JUNIOR)|NIFTY INDEX\b", t))
        meta.append({"url": r_.url, "title": r_.title, "release_date": r_.release_date, "http": st, "pdf": os.path.basename(p) if txt else "",
                     "sha256": sha(p) if txt else "", "mentions_nifty50": n50, "chars": len(txt)})
        if txt:
            open(p[:-4] + ".txt", "w").write(txt)
        time.sleep(1)
    md = pd.DataFrame(meta)
    idx.to_csv(f"{OUT}/press/press_release_index.csv", index=False)
    md.to_csv(f"{OUT}/press/index_change_releases.csv", index=False)
    files = [f"{OUT}/press/media_page.html", f"{OUT}/press/press_release_index.csv", f"{OUT}/press/index_change_releases.csv"] + \
        sorted(glob.glob(f"{OUT}/press/pdf/*"))
    sm = {"releases_listed": len(idx), "first": idx.release_date.replace("", None).min(), "last": idx.release_date.replace("", None).max(),
          "index_change_titles": len(sel), "downloaded": int((md.pdf != "").sum()) if len(md) else 0,
          "mention_nifty50": int(md.mentions_nifty50.sum()) if len(md) else 0, "by_year": sel.release_date.str[:4].value_counts().sort_index().astype(int).to_dict()}
    json.dump(sm, open(f"{OUT}/press/summary.json", "w"), indent=1, default=str)
    files.append(f"{OUT}/press/summary.json")
    commit(files, "phase 6C: Nifty Indices press releases (index changes) evidence")
    print(json.dumps(sm, default=str))


def manifest():
    """Reproducibility: every 6C output and input with SHA-256, code commit, version."""
    local = dl("/tmp/mf", [f"{HF}/**", CA, f"{B6}/probe/*", "cm_unified/cm_*.parquet", P3OHLC, FLAGS])
    rows = []
    for role, pat in (("output", f"{HF}/**/*"), ("input", CA), ("input", f"{B6}/probe/*"), ("input", "cm_unified/cm_*.parquet"), ("input", P3OHLC), ("input", FLAGS)):
        for f in sorted(glob.glob(f"{local}/{pat}", recursive=True)):
            if os.path.isfile(f) and not f.endswith("manifest.csv"):
                rows.append({"role": role, "path": os.path.relpath(f, local), "bytes": os.path.getsize(f), "sha256": sha(f)})
    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame(rows).to_csv(f"{OUT}/manifest.csv", index=False)
    meta = {"version": VERSION, "runner_commit": os.environ.get("GITHUB_SHA", ""), "code_sha256": code_sha(), "files": len(rows),
            "rebuild": "python repair_6c.py symbols; factors; adjusted; labels; completeness; validate (workflow repair_6c.yml at runner_commit)",
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    json.dump(meta, open(f"{OUT}/manifest.json", "w"), indent=1)
    commit([f"{OUT}/manifest.csv", f"{OUT}/manifest.json"], "phase 6C: reproducibility manifest")
    print(json.dumps({k: v for k, v in meta.items() if k != "code_sha256"}))


def register():
    from huggingface_hub import hf_hub_download
    api, rid = hf_sync.api, hf_sync.repo_id()
    p = retry(hf_hub_download, rid, "repair/unresolved_register.csv", repo_type="dataset", token=api.token, cache_dir="/tmp/rg")
    reg = list(csv.DictReader(open(p, newline="")))
    cols = list(reg[0].keys())
    reg = [r for r in reg if r["issue_id"] and not r["issue_id"].startswith("P6C-")]
    d, e = "2026-12-09", HF + "/"
    new = [
        ("P6C-extreme_corporate_action_unadjusted", "cm", 855, "closed", "documented_exception:corporate_action_unadjusted", e + "cm_extreme_move_labels.csv", "Move on an NSE corporate-action ex-date; raw kept", "None"),
        ("P6C-extreme_listing_or_series_start", "cm", 801, "closed", "documented_exception:listing_or_series_start", e + "cm_extreme_move_labels.csv", "Previous close is NSE base/issue price", "None"),
        ("P6C-extreme_resumed_after_gap", "cm", 535, "closed", "documented_exception:resumed_after_gap", e + "cm_extreme_move_labels.csv", "Trading resumed after >5 missing sessions", "None"),
        ("P6C-extreme_low_price_tick", "cm", 356, "closed", "documented_exception:low_price_tick", e + "cm_extreme_move_labels.csv", "Move of Rs 0.10 or less", "None"),
        ("P6C-extreme_prev_close_base", "cm", 146, "open", "unresolved_prev_close_base", e + "cm_extreme_move_labels.csv", "118 linked to 2001-07-02", "Needs NSE source"),
        ("P6C-extreme_one_day_spike", "cm", 33, "quarantined", "quarantine:unresolved_one_day_spike", e + "cm_spike_quarantine_log.csv", "Approved quarantine; values and raw lines kept", "Reinstate only with an authoritative source"),
        ("P6C-extreme_no_ca_evidence", "cm", 729, "open", "unresolved_no_ca_evidence", e + "cm_extreme_move_labels.csv", "Kept, no value change; 339 in 2000-2001", "Check against candidate unrecorded corporate actions"),
        ("P6C-index_market_wide_move", "index", 39, "closed", "documented_exception:market_wide_move", e + "index_extreme_move_labels.csv", "Market-wide days", "None"),
        ("P6C-prev_close_2001_07_02", "cm", 347, "open", "unresolved_prev_close_base", e + "prev_close_2001_07_02_labels.csv", "Previous close kept as published; closes unaffected; no replacement inferred", "Needs NSE source"),
        ("P6C-early_ended_symbol_change", "reference", 3, "closed", "documented_exception:symbol_change_contract_ended", e + "early_ended_contract_labels.csv", "AIRDECCAN, JSTAINLESS, PVR", "None"),
        ("P6C-akruti_fo_exit", "reference", 1, "open", "unresolved_fo_exit", e + "early_ended_contract_labels.csv", "F&O exit at Mar 2009 expiry; exclusion circular not found", "Locate NSE circular"),
        ("P6C-ca_coverage_pre_2005", "corporate_actions", 5, "open", "research_limitation:ca_history_incomplete", e + "ca_coverage_by_year.csv", "NSE records thin for 2000-2004; adjusted series incomplete there", "Second source for 2000-2004"),
        ("P6C-ca_candidate_unrecorded", "corporate_actions", 412, "open", "unresolved_candidate_unrecorded_ca", e + "candidate_unrecorded_corporate_actions.csv", "Ratio-like drops with no NSE record (147 before 2005); not adjusted", "Second source"),
        ("P6C-factor_not_applied", "corporate_actions", 47, "open", "unresolved_factor_not_applied", e + "adjustment_factors.csv", "6C-2: 24 boundary-inconsistent (threshold unchanged), 12 non-equity bonus (NCRPS/debenture/preference, never Stage 1), 7 unparsed, 3 no prices, 1 held", "Review each; do not relax the 35% rule"),
        ("P6C-parser_v2_correction", "corporate_actions", 28, "closed", "corrected:parser_v2", e + "parser_v2/factor_changes_6C-1_to_6C-2.csv", "Approved 2026-12-10: 2 NCRPS factors removed (RADIOCITY, TVSHLTD 2023); 26 abbreviated NSE events added; 6C-1 kept under versions/6C-1/", "None"),
        ("P6C-vedl_2008_held", "corporate_actions", 1, "open", "held_pending_review", e + "adjustment_factors.csv", "Reviewer said keep unapplied (no CM prices); prices exist under predecessor SESAGOA and the boundary test passes (+6.3%)", "Reviewer decision"),
        ("P6C-cm_adjusted_staleness", "cm", 1, "open", "research_limitation:derived_series_staleness", e + "cm_adjusted/summary.json", "cm_unified grows daily; cm_adjusted records source hashes", "Phase 7 loader must rebuild or refuse on hash mismatch"),
        ("P6C-index_publication_time", "index_membership", 198, "open", "research_limitation:no_publication_time", e + "index_membership/nifty50_changes_resolved.csv", "Archive gives release date only; changes treated as known from the next session", "Find publication timestamps"),
        ("P6C-symbol_continuity_ambiguous", "reference", 102, "open", "unresolved_symbol_mapping", e + "symbol_continuity.csv", "Not joined", "Review each"),
        ("P6C-nifty50_before_2000", "index_membership", 1, "open", "research_limitation:membership_not_reconstructed", e + "index_membership/summary.json", "Nifty 50 membership reconstructed from 2000-01-03 (first CM session); 1996-1999 not reconstructed", "None needed unless pre-2000 research"),
        ("P6C-nifty50_start_before_coverage", "index_membership", 50, "open", "research_limitation:inclusion_date_unknown", e + "index_membership/index_membership_nifty50.csv", "Members on 2000-01-03 are documented by the walk-back, but their original inclusion and announcement dates are not", "Pre-1998 sources"),
        ("P6C-nifty50_inclusion_count", "index_membership", 1, "open", "unreconciled_external_count", e + "index_membership/validation.json", "84 documented permanent inclusions 1999-2021 (79 from 2000) vs NSE 101 for 1996-2021; the 17 not matched fall before the press archive (1996-1998)", "Pre-1998 sources"),
        ("P6C-nifty50_temporary_demerger_entities", "index_membership", 4, "closed", "documented_exception:temporary_demerger_inclusion", e + "index_membership/index_membership_nifty50.csv", "JIOFIN, ITCHOTELS, TMCV, KWIL held at zero price before listing; index holds 51", "None"),
        ("P6C-press_release_download_failed", "index_membership", 3, "open", "unresolved_source_missing", e + "press/other_releases.csv", "3 of 1,542 releases could not be downloaded (titles not index changes)", "Retry"),
        ("P6C-other_index_membership", "index_membership", 1, "open", "research_limitation:membership_not_reconstructed", "", "Only Nifty 50 reconstructed; Nifty Bank, Next 50, 100, 500 not yet", "Later phase"),
        ("P6C-ca_announcement_dates", "corporate_actions", 0, "open", "research_limitation:no_announcement_dates", e + "adjustment_factors.csv", "NSE API gives no announcement dates; treat events as known no earlier than ex-date", "Find announcement source"),
    ]
    for t in new:
        reg.append(dict(zip(cols, [t[0], "6C", t[1], str(t[2]), t[3], t[4], t[5], t[6], t[7], str(t[2]), d])))
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/unresolved_register.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(reg)
    retry(api.create_commit, rid, repo_type="dataset", commit_message="register: Phase 6C entries",
          operations=[CommitOperationAdd(path_in_repo="repair/unresolved_register.csv", path_or_fileobj=f"{OUT}/unresolved_register.csv")])
    print(f"register: {len(new)} P6C entries, {len(reg)} total")


def press_text():
    """Layout-preserving text (pdftotext -layout) for every downloaded release; OCR (tesseract) when a page has no text layer."""
    import subprocess
    local = dl("/tmp/pt", [f"{HF}/press/pdf/*.pdf"])
    pdfs = sorted(glob.glob(f"{local}/{HF}/press/pdf/*.pdf"))
    os.makedirs(f"{OUT}/press/layout", exist_ok=True)
    st = Counter()
    for p in pdfs:
        name = os.path.basename(p)[:-4]
        out = f"{OUT}/press/layout/{name}.txt"
        subprocess.run(["pdftotext", "-layout", p, out], capture_output=True)
        txt = open(out, encoding="utf-8", errors="replace").read() if os.path.exists(out) else ""
        hdr = re.search(r"(S&P CNX Nifty|CNX Nifty|Nifty 50|NIFTY 50)", txt)
        rows = re.search(r"(?m)^\s*1[.)]?\s+[A-Z][A-Za-z]", txt)
        if hdr and not rows:
            tmp = f"/tmp/ocr_{name}"
            subprocess.run(["pdftoppm", "-r", "300", "-png", p, tmp], capture_output=True)
            ocr = []
            for img in sorted(glob.glob(tmp + "*.png")):
                r = subprocess.run(["tesseract", img, "-", "--psm", "6"], capture_output=True, text=True)
                ocr.append(r.stdout)
            open(f"{OUT}/press/layout/{name}.ocr.txt", "w").write("\n".join(ocr))
            st["ocr"] += 1
        st["layout"] += 1
    files = sorted(glob.glob(f"{OUT}/press/layout/*"))
    commit(files, "phase 6C: layout text and OCR of press releases")
    print(json.dumps(dict(st)))


def _layout_one(p, outdir):
    import subprocess
    name = os.path.basename(p)[:-4]
    out = f"{outdir}/{name}.txt"
    subprocess.run(["pdftotext", "-layout", p, out], capture_output=True)
    txt = open(out, encoding="utf-8", errors="replace").read() if os.path.exists(out) else ""
    if len(re.sub(r"\s", "", txt)) < 200:
        tmp = f"/tmp/ocr_{name}"
        subprocess.run(["pdftoppm", "-r", "300", "-png", p, tmp], capture_output=True)
        ocr = [subprocess.run(["tesseract", img, "-", "--psm", "6"], capture_output=True, text=True).stdout for img in sorted(glob.glob(tmp + "*.png"))]
        open(f"{outdir}/{name}.ocr.txt", "w").write("\n".join(ocr))
        return True
    return False


def press_rest():
    """Download the releases whose titles did not match the change filter (e.g. 'Corporate Adjustment' = demerger dummy inclusions), with layout text/OCR."""
    import requests
    local = dl("/tmp/pr", [f"{HF}/press/press_release_index.csv"])
    idx = pd.read_csv(f"{local}/{HF}/press/press_release_index.csv", dtype=str, keep_default_na=False)
    rest = idx[idx.index_change_title != "True"]
    s = requests.Session()
    s.headers.update({"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126 Safari/537.36"})
    s.get("https://niftyindices.com/media", timeout=60)
    os.makedirs(f"{OUT}/press/pdf_other", exist_ok=True)
    os.makedirs(f"{OUT}/press/layout_other", exist_ok=True)
    meta, st = [], Counter()
    for r_ in rest.itertuples():
        name = r_.url.rsplit("/", 1)[-1]
        p = f"{OUT}/press/pdf_other/{name if name.lower().endswith('.pdf') else name + '.pdf'}"
        code, ok = "", False
        for attempt in range(3):
            try:
                rr = s.get(r_.url, timeout=60)
                code = rr.status_code
                if code == 200 and rr.content[:4] == b"%PDF":
                    open(p, "wb").write(rr.content)
                    ok = True
                    break
            except Exception as e:
                code = type(e).__name__
            time.sleep(3)
        ocr = _layout_one(p, f"{OUT}/press/layout_other") if ok else False
        st["downloaded" if ok else "failed"] += 1
        st["ocr"] += ocr
        meta.append({"url": r_.url, "title": r_.title, "release_date": r_.release_date, "http": code,
                     "pdf": os.path.basename(p) if ok else "", "sha256": sha(p) if ok else "", "ocr": ocr})
        time.sleep(1)
    pd.DataFrame(meta).to_csv(f"{OUT}/press/other_releases.csv", index=False)
    files = [f"{OUT}/press/other_releases.csv"] + sorted(glob.glob(f"{OUT}/press/pdf_other/*")) + sorted(glob.glob(f"{OUT}/press/layout_other/*"))
    commit(files, "phase 6C: remaining Nifty Indices press releases (evidence)")
    print(json.dumps(dict(st)))


N50 = re.compile(r"(?:S&P\s+CNX\s+NIFTY|CNX\s+NIFTY|NIFTY\s*50|NIFTY)(?!\s*(?:50\s+)?(?:VALUE|EQUAL|NEXT|JUNIOR|MIDCAP|SMALLCAP|DIVIDEND|SHARIAH|ALPHA|LOW|HIGH|QUALITY|100|200|500|BANK|IT\b|INFRA|ENERGY|FMCG|PHARMA|FIN|AUTO|METAL|REALTY|MEDIA|PSU|PSE|PVT|COMMOD|CONSUM|MNC|SERV|TOTAL|LARGE|MID|ARBITRAGE|FUTURES|TR\b|PR\b|DOLLAR|USD|INDIA|INDICES|IPO|CPSE|GROWTH|DEFTY|INDEX FUTURES|EMERGE|SME|MICRO|ESG|MULTI|TARGET|G-?SEC|CORPORATE|AAA|REIT|RURAL|HOUSING|TRANSPORT|MOBILITY|NON|OIL|HEALTH|CHEMIC|CAPITAL|EV|DIGITAL|MANUFACT|TOURISM|DEFENCE|RAILWAY|WAVES|INTERNET|SHARIA))", re.I)


def press_scan():
    """Every occurrence of the Nifty 50 index name (any historical name) in every release, with context, for the membership curation."""
    local = dl("/tmp/ps", [f"{HF}/press/layout/*", f"{HF}/press/layout_other/*"])
    rows = []
    for f in sorted(glob.glob(f"{local}/{HF}/press/layout*/*.txt")):
        name = os.path.basename(f)[:-4]
        t = re.sub(r"\s+", " ", open(f, encoding="utf-8", errors="replace").read())
        hits = [m.start() for m in N50.finditer(t)]
        kw = bool(re.search(r"exclud|includ|replac|dummy|demerg|spun", t, re.I))
        rows.append({"file": os.path.relpath(f, f"{local}/{HF}/press"), "release": name.replace(".ocr", ""), "n50_hits": len(hits), "change_words": kw,
                     "dummy": bool(re.search(r"dummy|spun[- ]off|temporar", t, re.I)),
                     "context": " || ".join(t[max(0, h - 250):h + 350] for h in hits[:6])})
    os.makedirs(f"{OUT}/press", exist_ok=True)
    pd.DataFrame(rows).to_csv(f"{OUT}/press/nifty50_scan.csv", index=False)
    commit([f"{OUT}/press/nifty50_scan.csv"], "phase 6C: Nifty 50 mentions scan of all press releases")
    print(json.dumps({"files": len(rows), "with_hits": sum(r["n50_hits"] > 0 for r in rows)}))


# ----------------------------------------------------------------------------------------------------------------------
MEM = "index_membership"


def _release_meta(local):
    """release key -> (pdf file, sha256, release_date, title), and release key -> text (layout + OCR)."""
    meta, text = {}, {}
    for f, sub in ((f"{local}/{HF}/press/index_change_releases.csv", "pdf"), (f"{local}/{HF}/press/other_releases.csv", "pdf_other")):
        if not os.path.exists(f):
            continue
        for r in csv.DictReader(open(f, newline="")):
            if r["pdf"]:
                meta[r["pdf"][:-4]] = {"pdf": f"{HF}/press/{sub}/{r['pdf']}", "sha256": r["sha256"], "release_date": r["release_date"], "title": r["title"]}
    for f in glob.glob(f"{local}/{HF}/press/layout*/*.txt"):
        k = os.path.basename(f)[:-4].replace(".ocr", "")
        text[k] = text.get(k, "") + " " + re.sub(r"\s+", " ", open(f, encoding="utf-8", errors="replace").read())
    return meta, text


def membership():
    """Nifty 50 historical membership: walk back from today's published list through documented changes (reference_data/nifty50_changes.csv)."""
    import bisect
    cited = sorted(set(pd.read_csv("reference_data/nifty50_changes.csv", dtype=str, keep_default_na=False)[["release", "revision_release"]].values.ravel()) - {""})
    texts = [f"{HF}/press/{d}/{k}{x}" for k in cited for d in ("layout", "layout_other") for x in (".txt", ".ocr.txt")]
    pdfs = [f"{HF}/press/{d}/{k}.pdf" for k in cited for d in ("pdf", "pdf_other")]
    local = dl("/tmp/mb", [f"{HF}/press/index_change_releases.csv", f"{HF}/press/other_releases.csv", *texts, *pdfs,
                           f"{B6}/probe/niftyindices_nifty50_current.csv", f"{HF}/symbol_continuity.csv", "cm_unified/cm_*.parquet"])
    meta, text = _release_meta(local)
    ch = pd.read_csv("reference_data/nifty50_changes.csv", dtype=str, keep_default_na=False)
    ren_man = pd.read_csv("reference_data/nifty50_symbol_renames.csv", dtype=str, keep_default_na=False) if os.path.exists("reference_data/nifty50_symbol_renames.csv") else pd.DataFrame(columns=["old_symbol", "new_symbol", "first_session", "evidence"])
    cur = pd.read_csv(f"{local}/{B6}/probe/niftyindices_nifty50_current.csv", dtype=str, keep_default_na=False)
    cur.columns = [c.strip() for c in cur.columns]
    now = sorted(cur["Symbol"].str.strip())
    cm = load_cm(local, ("date", "symbol", "series", "isin"))
    cm = cm[cm.series.isin(["EQ", "BE", "BZ"])]
    sessions = sorted(cm.date.unique())
    by_sym = {s: sorted(g.date.unique()) for s, g in cm.groupby("symbol")}
    isin_of = cm[cm["isin"].astype(str).str.len() == 12].groupby("symbol")["isin"].agg(lambda x: x.value_counts().index[0]).to_dict()

    def traded(sym, a, b):
        d = by_sym.get(sym, [])
        i = bisect.bisect_left(d, a)
        return i < len(d) and d[i] < b

    def shift(d, days):
        return (pd.Timestamp(d) + pd.Timedelta(days=days)).strftime("%Y-%m-%d")

    # 1. resolve each documented change to the symbol traded at the time; evidence checks
    res = []
    for r in ch.itertuples():
        cands = [c for c in r.symbol_candidates.split("|") if c]
        temp = "temporary" in r.note or "spun-off" in r.company_name
        win = (shift(r.effective_date, -45), r.effective_date) if r.action == "exclude" else (r.effective_date, shift(r.effective_date, 45))
        sym = next((c for c in cands if traded(c, *win)), "")
        how = "cm_trading_in_window" if sym else ""
        if not sym and temp:
            sym, how = cands[0], "not_yet_listed_spun_off_entity"
        if not sym and r.effective_date < sessions[0]:
            how = "before_cm_data_coverage"
        diag = ""
        if not sym:
            pre = cands[0][:3]
            diag = "|".join(sorted({s for s, d in by_sym.items() if s.startswith(pre) and traded(s, *win)}))[:300]
        rel = meta.get(r.release, {})
        rev = meta.get(r.revision_release, {}) if r.revision_release else {}
        t = text.get(r.release, "") + " " + (text.get(r.revision_release, "") if r.revision_release else "")
        words = [w for w in re.sub(r"\(.*?\)", " ", r.company_name).split() if re.search(r"[A-Za-z]", w) and w.lower().strip(".") not in ("the", "ltd", "limited")][:2]
        core = re.sub(r"[^a-z]", "", "".join(words).lower())
        tn = re.sub(r"[^a-z]", "", t.lower())
        name_found = (len(core) >= 3 and core in tn) or bool(sym and re.search(r"(?<![A-Z0-9])" + re.escape(sym) + r"(?![A-Z0-9])", t))
        res.append({**r._asdict(), "symbol": sym, "symbol_resolved_by": how, "symbol_diagnostic": diag,
                    "release_pdf": rel.get("pdf", ""), "release_sha256": rel.get("sha256", ""), "release_listed_date": rel.get("release_date", ""),
                    "revision_pdf": rev.get("pdf", ""), "revision_sha256": rev.get("sha256", ""),
                    "company_named_in_release_text": name_found})
    rs = pd.DataFrame(res).drop(columns=["Index"])
    # information availability: the archive gives a release date but no publication time. Conservative rule: a release is usable
    # from the first trading session AFTER its release date (a release dated D may have appeared after D's close).
    def next_session_after(d):
        i = bisect.bisect_right(sessions, d)
        return sessions[i] if i < len(sessions) else ""
    rs["publication_time"] = "not published in the archive"
    rs["information_available_session"] = rs.announcement_date.map(next_session_after)
    rs["available_on_or_before_effective"] = rs.information_available_session <= rs.effective_date
    from pypdf import PdfReader
    pdfmeta = {}
    for p in set(rs.release_pdf) | set(rs.revision_pdf):
        if p and os.path.exists(f"{local}/{p}"):
            try:
                md = PdfReader(f"{local}/{p}").metadata or {}
                pdfmeta[p] = (str(md.get("/CreationDate", "")), str(md.get("/ModDate", "")))
            except Exception:
                pdfmeta[p] = ("unreadable", "")
    rs["release_pdf_creation_date_metadata"] = rs.release_pdf.map(lambda p: pdfmeta.get(p, ("", ""))[0])
    rs["release_pdf_mod_date_metadata"] = rs.release_pdf.map(lambda p: pdfmeta.get(p, ("", ""))[1])

    # 2. renames that affect constituents: approved continuity links + documented manual renames
    sc = pd.read_csv(f"{local}/{HF}/symbol_continuity.csv", dtype=str, keep_default_na=False)
    links = sc[sc.join_histories == "True"][["old_symbol", "new_symbol", "new_first_cm"]].rename(columns={"new_first_cm": "first_session"})
    links["source"] = "symbol_continuity:linked"
    rm = ren_man.rename(columns={})[["old_symbol", "new_symbol", "first_session"]].assign(source="reference_data/nifty50_symbol_renames.csv")
    renames = pd.concat([links, rm], ignore_index=True)

    # 3. walk back
    ev = defaultdict(lambda: {"inc": [], "exc": [], "ren": []})
    for r in rs.itertuples():
        if r.symbol:
            ev[r.effective_date]["inc" if r.action == "include" else "exc"].append(r)
    for r in renames.itertuples():
        ev[r.first_session]["ren"].append(r)
    first_cm = sessions[0]
    start = max(first_cm, "1998-10-07")
    members = set(now)
    errors, log, intervals = [], [], []      # intervals: (from_date, to_date_exclusive, frozenset)
    hi = "9999-12-31"
    for d in sorted(ev, reverse=True):
        if d <= start:
            break
        e = ev[d]
        relevant_ren = [x for x in e["ren"] if x.new_symbol in members]
        if not (e["inc"] or e["exc"] or relevant_ren):
            continue
        intervals.append((d, hi, frozenset(members)))
        for x in e["inc"]:
            if x.symbol not in members:
                errors.append({"date": d, "check": "undo_inclusion_symbol_absent", "symbol": x.symbol, "release": x.release})
            members.discard(x.symbol)
        for x in e["exc"]:
            if x.symbol in members:
                errors.append({"date": d, "check": "undo_exclusion_symbol_already_present", "symbol": x.symbol, "release": x.release})
            members.add(x.symbol)
        for x in relevant_ren:
            members.discard(x.new_symbol)
            members.add(x.old_symbol)
        log.append({"date": d, "size_from_date": len(intervals[-1][2]), "size_before_date": len(members), "inclusions": len(e["inc"]), "exclusions": len(e["exc"]),
                    "renames": "|".join(f"{x.old_symbol}>{x.new_symbol}" for x in relevant_ren)})
        hi = d
    intervals.append((start, hi, frozenset(members)))
    intervals.sort()

    # expected size: 50, plus one per documented extra security (DVR, temporary spun-off entity)
    extra = []
    for sym in ("TATAMTRDVR",) + tuple(rs[rs.note.str.contains("temporary")].symbol.unique()):
        inc = rs[(rs.symbol == sym) & (rs.action == "include")].effective_date.min()
        exc = rs[(rs.symbol == sym) & (rs.action == "exclude")].effective_date.max()
        if inc:
            extra.append((inc, exc or "9999-12-31"))
    for a, b, m in intervals:
        exp = 50 + sum(1 for x, y in extra if x <= a < y)
        if len(m) != exp:
            errors.append({"date": a, "check": f"size_{len(m)}_expected_{exp}", "symbol": "", "release": ""})

    # 4. spells
    inc_by = {(r.symbol, r.effective_date): r for r in rs[rs.action == "include"].itertuples()}
    exc_by = {(r.symbol, r.effective_date): r for r in rs[rs.action == "exclude"].itertuples()}
    ren_new = {(r.new_symbol, r.first_session): r for r in renames.itertuples()}
    ren_old = {(r.old_symbol, r.first_session): r for r in renames.itertuples()}
    spells, open_ = [], {}
    for a, b, m in intervals:
        for s_ in m - set(open_):
            open_[s_] = a
        for s_ in [x for x in open_ if x not in m]:
            spells.append((s_, open_.pop(s_), a))
    for s_, a in open_.items():
        spells.append((s_, a, ""))
    rows = []
    for s_, a, b in sorted(spells, key=lambda x: (x[1], x[0])):
        si = inc_by.get((s_, a))
        sr = ren_new.get((s_, a))
        ei = exc_by.get((s_, b)) if b else None
        er = ren_old.get((s_, b)) if b else None
        start_ev = "inclusion" if si else ("symbol_change" if sr is not None else ("coverage_start" if a == start else "UNEXPLAINED"))
        end_ev = "" if not b else ("exclusion" if ei else ("symbol_change" if er is not None else "UNEXPLAINED"))
        sess = [d for d in by_sym.get(s_, []) if d >= a and (not b or d < b)]
        all_sess = sessions[bisect.bisect_left(sessions, a): bisect.bisect_left(sessions, b) if b else len(sessions)]
        cov = round(len(sess) / len(all_sess), 4) if all_sess else 0.0
        status = "validated_documented" if start_ev in ("inclusion", "symbol_change") and end_ev in ("", "exclusion", "symbol_change") else \
                 ("start_before_documented_coverage" if start_ev == "coverage_start" else "unresolved")
        rows.append({"index": "NIFTY 50", "symbol": s_, "isin": isin_of.get(s_, ""), "effective_start": a, "effective_end_exclusive": b,
                     "start_event": start_ev, "start_announcement_date": si.announcement_date if si else "", "start_release_pdf": si.release_pdf if si else "",
                     "start_release_sha256": si.release_sha256 if si else "", "start_revision_pdf": si.revision_pdf if si else "",
                     "end_event": end_ev, "end_announcement_date": ei.announcement_date if ei else "", "end_release_pdf": ei.release_pdf if ei else "",
                     "end_release_sha256": ei.release_sha256 if ei else "", "end_revision_pdf": ei.revision_pdf if ei else "",
                     "renamed_from_or_to": (f"from {sr.old_symbol} ({sr.source})" if sr is not None else "") + (f" to {er.new_symbol} ({er.source})" if er is not None else ""),
                     "cm_trading_coverage": cov, "validation_status": status,
                     "start_information_available_session": si.information_available_session if si else "",
                     "end_information_available_session": ei.information_available_session if ei else "",
                     "available_for_backtest_from": si.information_available_session if si else ("continuation_of_previous_symbol" if sr is not None else ""),
                     "availability_rule": "first trading session after the release date (no publication time in the archive); membership itself starts at effective_start"})
    mem = pd.DataFrame(rows)
    # 5. reconciliation and evidence checks
    inc_to_2021 = int(((rs.action == "include") & (rs.effective_date <= "2021-12-31") & ~rs.note.str.contains("temporary")).sum())
    unresolved_sym = rs[rs.symbol == ""]
    no_pdf = rs[rs.release_pdf == ""]
    no_name = rs[~rs.company_named_in_release_text]
    low_cov = mem[(mem.cm_trading_coverage < 0.9) & (mem.start_event != "coverage_start")]
    os.makedirs(f"{OUT}/{MEM}", exist_ok=True)
    rs.to_csv(f"{OUT}/{MEM}/nifty50_changes_resolved.csv", index=False)
    mem.to_csv(f"{OUT}/{MEM}/index_membership_nifty50.csv", index=False)
    pd.DataFrame(log).to_csv(f"{OUT}/{MEM}/nifty50_walkback_log.csv", index=False)
    pd.DataFrame(errors, columns=["date", "check", "symbol", "release"]).to_csv(f"{OUT}/{MEM}/nifty50_walkback_errors.csv", index=False)
    shutil_copy("reference_data/nifty50_changes.csv", f"{OUT}/{MEM}/nifty50_changes_curated.csv")
    sm = {"version": VERSION, "current_list_size": len(now), "coverage_start": start, "documented_changes": len(rs),
          "releases": int(rs.release.nunique()), "symbols_unresolved": len(unresolved_sym), "release_pdf_missing": len(no_pdf),
          "company_not_named_in_release_text": len(no_name), "walkback_errors": len(errors), "spells": len(mem),
          "spells_status": mem.validation_status.value_counts().astype(int).to_dict(), "spells_low_cm_coverage": len(low_cov),
          "inclusions_1999_to_2021_permanent": inc_to_2021,
          "changes_available_after_effective_date": int((~rs.available_on_or_before_effective & (rs.effective_date >= start)).sum()), "nse_25_year_journey_inclusions_1996_to_2021": 101,
          "extra_security_periods": extra, "renames_applied": int(sum(bool(x["renames"]) for x in log)),
          "code_sha256": code_sha(), "curated_table_sha256": sha("reference_data/nifty50_changes.csv")}
    json.dump(sm, open(f"{OUT}/{MEM}/summary.json", "w"), indent=1, default=str)
    commit(sorted(glob.glob(f"{OUT}/{MEM}/*")), "phase 6C: Nifty 50 historical membership (documented reconstruction)")
    print(json.dumps({k: v for k, v in sm.items() if not k.endswith("sha256")}, default=str))


def shutil_copy(a, b):
    import shutil
    shutil.copyfile(a, b)


def validate_membership():
    """Independent check of the Nifty 50 membership (csv module only): forward replay, sizes, spells, evidence hashes, availability."""
    local = dl("/tmp/vm", [f"{HF}/{MEM}/*", f"{HF}/press/index_change_releases.csv", f"{HF}/press/other_releases.csv",
                           f"{B6}/probe/niftyindices_nifty50_current.csv", f"{HF}/symbol_continuity.csv"])
    R = lambda n: list(csv.DictReader(open(f"{local}/{HF}/{MEM}/{n}", newline="", encoding="utf-8")))
    mem, chg = R("index_membership_nifty50.csv"), R("nifty50_changes_resolved.csv")
    sm = json.load(open(f"{local}/{HF}/{MEM}/summary.json"))
    fails, res = [], {"version": VERSION}

    def check(name, ok, detail=""):
        res[name] = {"passed": bool(ok), "detail": detail}
        if not ok:
            fails.append(name)
    start = sm["coverage_start"]
    # curated table in repo == copy published on HF
    check("curated_table_published_unchanged", sha("reference_data/nifty50_changes.csv") == sha(f"{local}/{HF}/{MEM}/nifty50_changes_curated.csv"))
    # membership on any date from spells
    def members(d):
        return {m["symbol"] for m in mem if m["effective_start"] <= d and (m["effective_end_exclusive"] == "" or d < m["effective_end_exclusive"])}
    cur = {r["Symbol"].strip() for r in csv.DictReader(open(f"{local}/{B6}/probe/niftyindices_nifty50_current.csv", newline="", encoding="utf-8-sig"))}
    check("today_equals_published_list", members("2026-12-09") == cur, len(members("2026-12-09") ^ cur))
    # forward replay: start set + documented changes + renames must reproduce every spell boundary
    links = [r for r in csv.DictReader(open(f"{local}/{HF}/symbol_continuity.csv", newline="")) if r["join_histories"] == "True"]
    dates = sorted({m["effective_start"] for m in mem} | {m["effective_end_exclusive"] for m in mem if m["effective_end_exclusive"]})
    S = members(start)
    replay_bad = 0
    for d in dates:
        if d <= start:
            continue
        for c in chg:
            if c["effective_date"] == d and c["symbol"]:
                if c["action"] == "include":
                    S.add(c["symbol"])
                else:
                    S.discard(c["symbol"])
        for l in links:
            if l["new_first_cm"] == d and l["old_symbol"] in S:
                S.discard(l["old_symbol"]); S.add(l["new_symbol"])
        replay_bad += S != members(d)
    check("forward_replay_matches_every_boundary", replay_bad == 0, replay_bad)
    # sizes: 50, or 51 inside a documented extra-security period
    extra = [tuple(x) for x in sm["extra_security_periods"]]
    bad = [d for d in [start] + dates if d >= start and len(members(d)) != 50 + sum(a <= d < b for a, b in extra)]
    check("size_50_or_documented_51", not bad, bad[:5])
    # spells: no overlap per symbol; every boundary explained
    by = defaultdict(list)
    for m in mem:
        by[m["symbol"]].append((m["effective_start"], m["effective_end_exclusive"] or "9999"))
    ov = sum(1 for v in by.values() for (a, b), (c, d) in zip(sorted(v), sorted(v)[1:]) if c < b)
    check("no_overlapping_spells", ov == 0, ov)
    check("every_boundary_explained", all(m["start_event"] in ("inclusion", "symbol_change", "coverage_start") and m["end_event"] in ("", "exclusion", "symbol_change") for m in mem))
    inc = {(c["symbol"], c["effective_date"]) for c in chg if c["action"] == "include"}
    exc = {(c["symbol"], c["effective_date"]) for c in chg if c["action"] == "exclude"}
    check("inclusion_spells_match_documented_inclusion", all((m["symbol"], m["effective_start"]) in inc for m in mem if m["start_event"] == "inclusion"))
    check("exclusion_spells_match_documented_exclusion", all((m["symbol"], m["effective_end_exclusive"]) in exc for m in mem if m["end_event"] == "exclusion"))
    # availability: announcement strictly before effective date; backtest availability never before announcement
    check("announcement_before_effective", all(c["announcement_date"] < c["effective_date"] for c in chg), [c["release"] for c in chg if c["announcement_date"] >= c["effective_date"]][:5])
    import bisect
    check("information_available_strictly_after_release_date", all(c["information_available_session"] > c["announcement_date"] for c in chg if c["effective_date"] >= start))
    check("spell_availability_equals_change_availability", all(m["available_for_backtest_from"] in ("", "continuation_of_previous_symbol") or
          any(c["symbol"] == m["symbol"] and c["effective_date"] == m["effective_start"] and c["action"] == "include" and c["information_available_session"] == m["available_for_backtest_from"] for c in chg) for m in mem))
    late = [c["release"] + ":" + c["symbol"] for c in chg if c["effective_date"] >= start and c["information_available_session"] > c["effective_date"]]
    res["changes_known_only_after_effective_date"] = late
    # evidence: every change in coverage has a release PDF whose SHA-256 matches the archive, and names the company
    pdfs = [c for c in chg if c["effective_date"] >= start]
    hb = 0
    for c in pdfs:
        for p, h in ((c["release_pdf"], c["release_sha256"]), (c["revision_pdf"], c["revision_sha256"])):
            if p:
                f = hf_get(p)
                hb += sha(f) != h
    check("release_pdfs_present", all(c["release_pdf"] for c in pdfs))
    check("release_pdf_sha256_recomputed", hb == 0, hb)
    nn = [c["release"] + ":" + c["company_name"] for c in pdfs if c["company_named_in_release_text"] != "True"]
    check("company_named_in_release", not nn, nn)
    check("all_changes_in_coverage_resolved", all(c["symbol"] for c in pdfs))
    res["failures"], res["all_passed"] = fails, not fails
    res["note"] = "Inclusion count vs NSE '25 Years Journey of Nifty50' (101 inclusions 1996-2021) cannot be fully reconciled: press archive starts 1998-09-02 and the Sept 1998 table is not machine-readable."
    os.makedirs(f"{OUT}/{MEM}", exist_ok=True)
    json.dump(res, open(f"{OUT}/{MEM}/validation.json", "w"), indent=1)
    commit([f"{OUT}/{MEM}/validation.json"], "phase 6C: independent validation of Nifty 50 membership")
    print(json.dumps({"all_passed": res["all_passed"], "failures": fails}))
    if fails:
        sys.exit(1)


def hf_get(path):
    from huggingface_hub import hf_hub_download
    return retry(hf_hub_download, hf_sync.repo_id(), path, repo_type="dataset", token=hf_sync.api.token, cache_dir="/tmp/hfget")


COND = "review_conditions"


def conditions():
    """Phase 6C review conditions 1, 2, 4, 5 (record-level reconciliations; no data changes)."""
    import bisect
    local = dl("/tmp/co", [CA, "cm_unified/cm_*.parquet", f"{HF}/cm_adjusted/*.parquet", f"{HF}/adjustment_factors.csv", f"{HF}/symbol_continuity.csv",
                           f"{B6}/symbol_changes_by_isin.csv"])
    os.makedirs(f"{OUT}/{COND}", exist_ok=True)
    out = {"version": VERSION}
    # ---- 1. Stage 1 input records: 6B rule (subject has split|bonus, parsed ex-date) vs 6C rule (adds sub-division, consolidation)
    ca = pd.read_csv(f"{local}/{CA}", dtype=str, keep_default_na=False)
    ca["nse_row"] = range(2, len(ca) + 2)
    ca["exd"] = pd.to_datetime(ca.exDate, format="%d-%b-%Y", errors="coerce").dt.strftime("%Y-%m-%d")
    sub = ca.subject.str.lower()
    in6b = ca.exd.notna() & sub.str.contains("split|bonus", regex=True)
    in6c = sub.str.contains(r"bonus|split|sub-?division|consolidat", regex=True)
    diff = ca[in6b != in6c].copy()
    diff["in_6b_count"], diff["in_6c_count"] = in6b[in6b != in6c], in6c[in6b != in6c]
    diff["reason"] = ["6C rule adds consolidation wording" if "consolidat" in x.lower() else
                      ("6C rule adds sub-division wording" if re.search(r"sub-?division", x, re.I) else
                       ("ex-date not parseable (6B required a parsed ex-date)" if b != b or not b else "other")) for x, b in zip(diff.subject, diff.exd)]
    diff[["nse_row", "symbol", "isin", "exDate", "subject", "in_6b_count", "in_6c_count", "reason"]].to_csv(f"{OUT}/{COND}/stage1_record_reconciliation.csv", index=False)
    out["c1"] = {"records_6b_rule": int(in6b.sum()), "records_6c_rule": int(in6c.sum()), "only_in_6c": int((in6c & ~in6b).sum()),
                 "only_in_6b": int((in6b & ~in6c).sum()), "by_reason": diff.reason.value_counts().astype(int).to_dict()}
    # ---- 2. boundary-rule sensitivity (factors are never created by the rule; it only accepts or rejects NSE ratios)
    fe = pd.read_csv(f"{local}/{HF}/adjustment_factors.csv", dtype=str, keep_default_na=False)
    tested = fe[fe.pre_close != ""].copy()
    f_ = tested.factor.astype(float)
    imp = tested.ex_close.astype(float) / tested.pre_close.astype(float)
    resid = (imp.apply(math.log) - f_.apply(math.log))
    closer = resid.abs() < imp.apply(math.log).abs()
    grid = {}
    for lab, lim in (("25pct", 1.25), ("35pct_current", 1.35), ("50pct", 1.5), ("75pct", 1.75), ("100pct", 2.0), ("no_limit", float("inf"))):
        acc = closer & (resid.abs() <= math.log(lim))
        grid[lab] = {"accepted": int(acc.sum()), "rejected": int((~acc).sum())}
    grid["no_closer_rule_no_limit"] = {"accepted": int(len(tested)), "rejected": 0}
    out["c2"] = {"events_with_boundary_prices": int(len(tested)), "grid": grid,
                 "note": "Counts are before same-company de-duplication. Every applied factor is the NSE ratio itself; the rule cannot create or change a factor."}
    rej = fe[fe.status.str.startswith("not_applied:boundary_inconsistent")].copy()
    rr = resid[tested.status.str.startswith("not_applied:boundary_inconsistent")]
    rej["implied_ratio"] = (rej.ex_close.astype(float) / rej.pre_close.astype(float)).round(4)
    rej["closer_to_factor_than_to_no_event"] = closer[rej.index].values
    rej["residual_after_factor"] = rej.residual_move_after_factor
    rej["accepted_if_limit_50pct"] = (rej.closer_to_factor_than_to_no_event & (rr.abs() <= math.log(1.5)).values).values
    rej["accepted_if_no_limit"] = rej.closer_to_factor_than_to_no_event.values
    rej["nse_evidence"] = [f"{n} NSE record(s); record date {rd or 'none'}" for n, rd in zip(rej.nse_records, rej.record_date)]
    rej["days_pre_to_ex_session"] = [(pd.Timestamp(b) - pd.Timestamp(a)).days for a, b in zip(rej.pre_session, rej.ex_session)]
    cols = ["symbol", "ex_date", "isin", "nse_subject", "nse_evidence", "factor", "pre_session", "pre_close", "ex_session", "ex_close", "days_pre_to_ex_session",
            "implied_ratio", "residual_after_factor", "closer_to_factor_than_to_no_event", "accepted_if_limit_50pct", "accepted_if_no_limit", "status"]
    rej[cols].to_csv(f"{OUT}/{COND}/boundary_rejected_events.csv", index=False)
    out["c2"]["rejected_28"] = {"count": len(rej), "not_closer_to_factor": int((~rej.closer_to_factor_than_to_no_event).sum()),
                                "accepted_at_50pct": int(rej.accepted_if_limit_50pct.sum()), "accepted_with_no_limit": int(rej.accepted_if_no_limit.sum()),
                                "gap_over_10_days": int((rej.days_pre_to_ex_session > 10).sum())}
    # ---- 4. symbol continuity: final reconciliation, unresolved table, link rules re-checked
    sc = pd.read_csv(f"{local}/{HF}/symbol_continuity.csv", dtype=str, keep_default_na=False)
    cm = load_cm(local, ("date", "symbol", "series", "isin"))
    cme = cm[cm.series.isin(["EQ", "BE", "BZ", "SM", "ST"])]
    last_isin = cme[cme["isin"].astype(str).str.len() == 12].sort_values("date").groupby("symbol")["isin"].last().to_dict()
    first_isin = cme[cme["isin"].astype(str).str.len() == 12].sort_values("date").groupby("symbol")["isin"].first().to_dict()
    days = {s: set(g.date) for s, g in cme[cme.symbol.isin(set(sc.old_symbol) | set(sc.new_symbol))].groupby("symbol")}
    L = sc[sc.join_histories == "True"].copy()
    L["has_nse_record"] = L.nse_line != ""
    L["overlapping_trading_days"] = [len(days.get(o, set()) & days.get(n, set())) for o, n in zip(L.old_symbol, L.new_symbol)]
    L["old_last_isin"] = L.old_symbol.map(last_isin).fillna("")
    L["new_first_isin"] = L.new_symbol.map(first_isin).fillna("")
    L["isin_check"] = ["isin_continuous" if a and a == b else ("isin_changed" if a and b else "isin_not_available (pre-ISIN CM period)") for a, b in zip(L.old_last_isin, L.new_first_isin)]
    L.to_csv(f"{OUT}/{COND}/symbol_links_checked.csv", index=False)
    U = sc[(sc.join_histories != "True") & ~sc.status.str.startswith("not_applicable")].copy()
    U["auto_join"] = False
    U["handling"] = "excluded from automatic joins; histories stay separate until resolved with evidence"
    U.to_csv(f"{OUT}/{COND}/symbol_mapping_unresolved.csv", index=False)
    out["c4"] = {"rows": len(sc), "linked": len(L), "not_applicable": int(sc.status.str.startswith("not_applicable").sum()), "unresolved": len(U),
                 "unresolved_by_status": U.status.value_counts().astype(int).to_dict(),
                 "linked_without_nse_record": int((~L.has_nse_record).sum()), "linked_with_overlapping_days": int((L.overlapping_trading_days > 0).sum()),
                 "linked_isin_check": L.isin_check.value_counts().astype(int).to_dict()}
    # ---- 5. cm_adjusted vs current cm_unified: keys, row counts, all raw columns
    yrs = []
    for f in sorted(glob.glob(f"{local}/cm_unified/cm_*.parquet")):
        y = re.search(r"cm_(\d{4})", f).group(1)
        raw = pd.read_parquet(f)
        ap = f"{local}/{HF}/cm_adjusted/cm_adjusted_{y}.parquet"
        adj = pd.read_parquet(ap) if os.path.exists(ap) else pd.DataFrame(columns=raw.columns)
        key = ["date", "symbol", "series"]
        rk = raw[key].astype(str).apply(tuple, axis=1)
        ak = adj[key].astype(str).apply(tuple, axis=1) if len(adj) else pd.Series([], dtype=object)
        cells = -1
        if len(raw) == len(adj) and (rk.values == ak.values).all():
            cells = int(sum((raw[c].astype(str).values != adj[c].astype(str).values).sum() for c in raw.columns))
        yrs.append({"year": y, "cm_unified_rows": len(raw), "cm_adjusted_rows": len(adj), "keys_identical_in_order": bool(len(raw) == len(adj) and (rk.values == ak.values).all()),
                    "duplicate_keys_raw": int(rk.duplicated().sum()), "raw_column_cells_differing": cells,
                    "missing_raw_columns_in_adjusted": "|".join(c for c in raw.columns if c not in adj.columns),
                    "cm_unified_sha256": sha(f), "cm_adjusted_sha256": sha(ap) if os.path.exists(ap) else ""})
    Y = pd.DataFrame(yrs)
    Y.to_csv(f"{OUT}/{COND}/cm_adjusted_vs_cm_unified.csv", index=False)
    out["c5"] = {"years": len(Y), "rows_unified": int(Y.cm_unified_rows.sum()), "rows_adjusted": int(Y.cm_adjusted_rows.sum()),
                 "years_not_identical": Y[(~Y.keys_identical_in_order) | (Y.raw_column_cells_differing != 0) | (Y.missing_raw_columns_in_adjusted != "")].year.tolist()}
    # ---- parser review found by condition 2 (preview only; factors unchanged until approved)
    st_rule = r"bonus|split|sub-?division|consolidat"
    scope2 = sub.str.contains(st_rule, regex=True) | ca.subject.str.contains(SPL) | ca.subject.str.contains(BON)
    pv = ca[scope2].copy()
    pv["v1"] = [json.dumps(parse_components_v1(x)[0], sort_keys=True) if re.search(st_rule, x, re.I) else "not_in_scope" for x in pv.subject]
    pv["v2"] = [json.dumps(parse_components_v2(x)[0], sort_keys=True) for x in pv.subject]
    pv["v2_derivation"] = [parse_components_v2(x)[1] for x in pv.subject]
    ch = pv[pv.v1 != pv.v2].copy()
    sc_links = defaultdict(set)
    for r in sc[sc.join_histories == "True"].itertuples():
        sc_links[r.new_symbol].add(r.old_symbol)
    cmc = load_cm(local, ("date", "symbol", "series", "isin", "close"))
    cmc = cmc[cmc.series.isin(["EQ", "BE", "BZ", "SM", "ST"])]
    isin_syms = defaultdict(set)
    for i_, s_ in cmc[cmc["isin"].fillna("") != ""][["isin", "symbol"]].drop_duplicates().itertuples(index=False):
        isin_syms[i_].add(s_)
    cmc["p"] = cmc.series.map({"EQ": 0, "BE": 1, "BZ": 2, "SM": 3, "ST": 4})
    cmc = cmc.sort_values(["symbol", "date", "p"]).drop_duplicates(["symbol", "date"])
    by_sym = {s_: g[["date", "close", "p"]] for s_, g in cmc[cmc.symbol.isin(set(ch.symbol) | {o for n in ch.symbol for o in sc_links.get(n, ())})].groupby("symbol")}
    rows = []
    for r in ch.itertuples():
        comp = json.loads(r.v2)
        f2 = math.prod(comp.values()) if comp else None
        cur = fe[(fe.symbol == r.symbol) & (fe.ex_date == r.exd)]
        rec = {"nse_row": r.nse_row, "symbol": r.symbol, "ex_date": r.exd, "subject": r.subject, "current_parse": r.v1, "revised_parse": r.v2,
               "current_status": cur.status.iloc[0] if len(cur) else "not_in_factor_table", "current_factor": cur.factor.iloc[0] if len(cur) else "",
               "revised_derivation": r.v2_derivation, "revised_factor": f2 if f2 else "", "boundary_result_if_revised": ""}
        if f2:
            dts, cls_ = price_series(by_sym, company_symbols(r.symbol, r.isin, sc_links, isin_syms))
            i = bisect.bisect_left(dts, r.exd) if dts else 0
            if dts and 0 < i < len(dts):
                imp = cls_[i] / cls_[i - 1] if cls_[i - 1] else 1e-9
                res_ = math.log(imp) - math.log(f2)
                ok = abs(res_) < abs(math.log(imp)) and abs(res_) <= math.log(1.35)
                rec.update(boundary_result_if_revised=("would_apply" if ok else "would_stay_rejected"), implied_ratio=round(imp, 4),
                           residual_after_factor=round(math.exp(res_) - 1, 4), pre_session=dts[i - 1], ex_session=dts[i])
            else:
                rec["boundary_result_if_revised"] = "no_cm_prices"
        else:
            rec["boundary_result_if_revised"] = "not_stage1_under_revised_parse"
        rows.append(rec)
    P = pd.DataFrame(rows)
    P.to_csv(f"{OUT}/{COND}/parser_review_preview.csv", index=False)
    out["parser_review"] = {"currently_applied_and_would_be_removed": int((P.current_status.str.startswith("applied") & (P.boundary_result_if_revised != "would_apply")).sum()) if len(P) else 0,
                            "records_changed": len(P), "newly_in_scope": int((P.current_parse == "not_in_scope").sum()) if len(P) else 0,
                            "result": P.boundary_result_if_revised.value_counts().astype(int).to_dict() if len(P) else {}}
    # ---- rejected events: is there a session within +-5 of the NSE ex-date whose move matches the ratio? (information only)
    near = []
    for r in rej.itertuples():
        dts, cls_ = price_series({r.symbol: cmc[cmc.symbol == r.symbol][["date", "close", "p"]]}, [r.symbol])
        i = bisect.bisect_left(dts, r.ex_date) if dts else 0
        best = ""
        for k in range(max(1, i - 5), min(len(dts), i + 6)):
            imp = cls_[k] / cls_[k - 1] if cls_[k - 1] else 0
            if imp > 0 and abs(math.log(imp) - math.log(float(r.factor))) < abs(math.log(float(r.factor))) / 2:
                best = f"{dts[k]} ratio {imp:.4f}"
                break
        near.append(best)
    R2 = rej[cols].copy()
    R2["ratio_matched_within_5_sessions"] = near
    R2.to_csv(f"{OUT}/{COND}/boundary_rejected_events.csv", index=False)
    out["c2"]["rejected_28"]["ratio_matched_on_nearby_session"] = int(sum(bool(x) for x in near))
    json.dump(out, open(f"{OUT}/{COND}/summary.json", "w"), indent=1, default=str)
    commit(sorted(glob.glob(f"{OUT}/{COND}/*")), "phase 6C review: conditions 1, 2, 4, 5 reconciliations")
    print(json.dumps(out, default=str))


V1 = f"{HF}/versions/6C-1"


def snapshot_6c1():
    """Preserve the 6C-1 Stage 1 output (factors and cm_adjusted) before the approved parser fix: server-side copy, one commit."""
    from huggingface_hub import CommitOperationCopy
    api, rid = hf_sync.api, hf_sync.repo_id()
    files = [f for f in api.list_repo_files(rid, repo_type="dataset")
             if f in (f"{HF}/adjustment_factors.csv", f"{HF}/adjustment_factors_summary.json") or f.startswith(f"{HF}/cm_adjusted/")]
    if any(f.startswith(V1) for f in api.list_repo_files(rid, repo_type="dataset")):
        print(json.dumps({"snapshot": "already_exists", "files": len(files)}))
        return
    ops = [CommitOperationCopy(src_path_in_repo=f, path_in_repo=f.replace(f"{HF}/", f"{V1}/", 1)) for f in files]
    retry(api.create_commit, rid, repo_type="dataset", operations=ops, commit_message="phase 6C: preserve Stage 1 version 6C-1 before parser v2")
    print(json.dumps({"snapshot": "created", "files": len(files)}))


def factor_diff():
    """Before/after (6C-1 vs 6C-2): every added, removed or changed factor; cm_adjusted rows and symbols that change; checks."""
    local = dl("/tmp/fd", [f"{V1}/*", f"{V1}/cm_adjusted/*", f"{HF}/adjustment_factors.csv", f"{HF}/ca_stage1_classification.csv",
                           f"{HF}/cm_adjusted/*", "cm_unified/cm_*.parquet", CA, f"{B6}/sources/nse_corporate_actions/*.json"])
    old = pd.read_csv(f"{local}/{V1}/adjustment_factors.csv", dtype=str, keep_default_na=False)
    new = pd.read_csv(f"{local}/{HF}/adjustment_factors.csv", dtype=str, keep_default_na=False)
    k = ["symbol", "ex_date"]
    m = old.merge(new, on=k, how="outer", suffixes=("_old", "_new"), indicator=True)
    def chg(r):
        ao, an = r.applied_old == "True", r.applied_new == "True"
        if ao and not an:
            return "removed"
        if an and not ao:
            return "added"
        if ao and an and abs(float(r.factor_old) - float(r.factor_new)) > 1e-12:
            return "changed"
        return ""
    m["change"] = m.apply(chg, axis=1)
    m["cause"] = ["" if c == "" else ("new_cm_data_since_6C-1 (ex-date prices now available)" if c == "added" and so == "not_applied:no_cm_prices_around_ex_date"
                  else "parser_v2") for c, so in zip(m.change, m.status_old)]
    D = m[m.change != ""][k + ["change", "cause", "nse_subject_old", "nse_subject_new", "factor_old", "factor_new", "status_old", "status_new",
                               "apply_symbols_new", "ex_session_new", "residual_move_after_factor_new"]].copy()
    # verify each added/changed event's NSE text verbatim in the original NSE API year files
    raw = set()
    for f in glob.glob(f"{local}/{B6}/sources/nse_corporate_actions/*.json"):
        try:
            for rec in json.load(open(f)):
                raw.add((str(rec.get("symbol", "")).strip(), str(rec.get("exDate", "")).strip(), str(rec.get("subject", "")).strip()))
        except Exception:
            pass
    def in_raw(r):
        if r.change not in ("added", "changed"):
            return ""
        d = pd.Timestamp(r.ex_date).strftime("%d-%b-%Y")
        subs = [x.strip() for x in str(r.nse_subject_new).split(" || ")]
        return all((r.symbol, d, x) in raw for x in subs)
    D["nse_text_verbatim_in_original_api_files"] = D.apply(in_raw, axis=1)
    os.makedirs(f"{OUT}/parser_v2", exist_ok=True)
    D.to_csv(f"{OUT}/parser_v2/factor_changes_6C-1_to_6C-2.csv", index=False)
    # cm_adjusted rows/symbols changed; raw columns of 6C-2 identical to cm_unified
    rows_changed, syms, raw_diff, rows_total = 0, set(), 0, 0
    per_year = []
    for f in sorted(glob.glob(f"{local}/cm_unified/cm_*.parquet")):
        y = re.search(r"cm_(\d{4})", f).group(1)
        u = pd.read_parquet(f)
        a1 = pd.read_parquet(f"{local}/{V1}/cm_adjusted/cm_adjusted_{y}.parquet", columns=["date", "symbol", "series", "adj_factor"])
        a2 = pd.read_parquet(f"{local}/{HF}/cm_adjusted/cm_adjusted_{y}.parquet")
        rows_total += len(a2)
        raw_diff += int(sum((u[c].astype(str).values != a2[c].astype(str).values).sum() for c in u.columns)) if len(u) == len(a2) else 10**9
        j = a2[["date", "symbol", "series", "adj_factor"]].merge(a1, on=["date", "symbol", "series"], how="left", suffixes=("", "_v1"))
        ch = (j.adj_factor - j.adj_factor_v1.fillna(1.0)).abs() > 1e-12
        rows_changed += int(ch.sum())
        syms |= set(j.symbol[ch])
        per_year.append({"year": y, "rows": len(a2), "rows_factor_changed": int(ch.sum()), "rows_new_since_6C-1": int(j.adj_factor_v1.isna().sum())})
    pd.DataFrame(per_year).to_csv(f"{OUT}/parser_v2/cm_adjusted_rows_changed_by_year.csv", index=False)
    ap = new[new.applied == "True"]
    cls = pd.read_csv(f"{local}/{HF}/ca_stage1_classification.csv", dtype=str, keep_default_na=False)
    ncrps = cls[cls.subject.str.contains(r"ncrps|\brps\b|preference|debenture", case=False, regex=True) & cls.subject.str.contains(r"\bbon", case=False, regex=True)]
    ncrps_applied = ap[ap.nse_subject.str.contains(r"ncrps|\brps\b|preference|debenture", case=False, regex=True)]
    summ = {
        "ca_records_processed": len(cls), "classification_changed": int((cls.changed == "True").sum()),
        "applied_before": int((old.applied == "True").sum()), "applied_after": int(len(ap)),
        "added": int((D.change == "added").sum()), "added_by_cause": D[D.change == "added"].cause.value_counts().astype(int).to_dict(), "removed": int((D.change == "removed").sum()), "changed": int((D.change == "changed").sum()),
        "removed_list": [f"{a} {b}" for a, b in D[D.change == "removed"][k].itertuples(index=False)],
        "changed_list": [f"{a} {b}" for a, b in D[D.change == "changed"][k].itertuples(index=False)],
        "added_text_verified_verbatim": int((D.nse_text_verbatim_in_original_api_files == True).sum()),
        "boundary_rejected_before": int(old.status.str.startswith("not_applied:boundary_inconsistent").sum()),
        "boundary_rejected_after": int(new.status.str.startswith("not_applied:boundary_inconsistent").sum()),
        "non_equity_bonus_records": len(ncrps), "non_equity_bonus_records_with_components": int((ncrps.v2_components != "{}").sum()),
        "non_equity_bonus_factors_applied": len(ncrps_applied),
        "applied_duplicate_company_event": int(ap.duplicated(["company_key", "ex_session"]).sum()),
        "applied_conflicting_same_symbol_session": int(ap.groupby(["apply_symbols", "ex_session"]).factor.nunique().gt(1).sum()),
        "cm_adjusted_rows": rows_total, "cm_adjusted_rows_factor_changed": rows_changed, "cm_adjusted_symbols_changed": len(syms),
        "raw_cells_differing_from_cm_unified": raw_diff,
        "status_after": new.status.str.split("|").str[0].value_counts().astype(int).to_dict(),
    }
    json.dump(summ, open(f"{OUT}/parser_v2/summary.json", "w"), indent=1, default=str)
    commit(sorted(glob.glob(f"{OUT}/parser_v2/*")), "phase 6C: parser v2 before/after reconciliation")
    print(json.dumps({x: v for x, v in summ.items() if not x.endswith("_list") and x != "status_after"}, default=str))


if __name__ == "__main__":
    {"labels": labels, "completeness": completeness, "symbols": symbols, "factors": factors, "adjusted": adjusted, "validate": validate, "press": press, "manifest": manifest, "register": register, "press_text": press_text, "press_rest": press_rest, "press_scan": press_scan, "membership": membership, "validate_membership": validate_membership, "conditions": conditions, "snapshot_6c1": snapshot_6c1, "factor_diff": factor_diff}[sys.argv[1]]()
