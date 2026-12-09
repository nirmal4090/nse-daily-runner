"""Phase 6A implementation (approved 9 Dec 2026). Raw files are never written; outputs go to repair/06_reference/implementation/.

  python repair_ref_impl.py implement   labels, quarantine logs, GSEC10 duplicate_removal audit, expiry overlap accounting
  python repair_ref_impl.py validate    independent re-read of the raw files (csv module, no pandas) against every output
  python repair_ref_impl.py register    register entries for 6A outcomes, the survivorship limitation and the items moved to 6B
Logs print counts only.
"""
from datetime import date
import bisect, csv, gzip, hashlib, io, json, os, re, sys
from collections import Counter, defaultdict
from huggingface_hub import hf_hub_download, snapshot_download, CommitOperationAdd
import hf_sync
from repair_fo import retry

HF = "repair/06_reference/implementation"
CHK = "repair/06_reference"
P4Q = "repair/04_fo/implementation/quarantine_log.csv"
OUT = "impl"
EXPECT = {"holiday": 659, "closure": 397, "redated": 338, "no_successor": 4, "seen_after": 424,
          "not_computed": 211, "rounding": 340, "vix_unresolved": 5, "nifty_it": 193, "ohlc_unresolved": 22,
          "p_rounding": 1959, "p_total": 23, "p_offset": 5, "p_empty": 2}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def text(p):
    b = open(p, "rb").read()
    if p.endswith(".gz"):
        b = gzip.decompress(b)
    return b.decode("latin-1")


def data_lines(t):
    """raw_line convention used in Phase 6A checks: header = 1, blank lines skipped."""
    return [ln for ln in t.splitlines() if ln.strip()]


def rows(p):
    return list(csv.DictReader(io.StringIO(text(p))))


def num(x):
    try:
        return float(str(x).replace(",", "").strip())
    except ValueError:
        return None


def write(name, recs, cols=None):
    os.makedirs(os.path.dirname(f"{OUT}/{name}") or OUT, exist_ok=True)
    cols = cols or (list(recs[0].keys()) if recs else ["empty"])
    with open(f"{OUT}/{name}", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(recs)
    return f"{OUT}/{name}"


def commit(files, msg):
    retry(hf_sync.api.create_commit, hf_sync.repo_id(), repo_type="dataset", commit_message=msg,
          operations=[CommitOperationAdd(path_in_repo=f"{HF}/{os.path.relpath(f, OUT)}", path_or_fileobj=f) for f in files])


def dl(local, patterns):
    return retry(snapshot_download, hf_sync.repo_id(), repo_type="dataset", token=hf_sync.api.token, local_dir=local,
                 allow_patterns=patterns)


# ----------------------------------------------------------------------------------------------------------------------
def implement():
    local = dl("/tmp/im", ["reference/lot_sizes.csv", "reference/expiries.csv", "fo_unified/coverage.csv", P4Q,
                           f"{CHK}/index_checks.csv", f"{CHK}/participant_flagged_recomputed.csv"])
    ic = rows(f"{local}/{CHK}/index_checks.csv")
    pf = rows(f"{local}/{CHK}/participant_flagged_recomputed.csv")
    need = sorted({r["path"] for r in ic} | {r["path"] for r in pf} | {"index_history/INDIA_VIX.csv"})
    dl("/tmp/im", need)
    files, summary, sources = [], {}, {}

    def src(p):
        if p not in sources:
            sources[p] = sha(f"{local}/{p}")
        return sources[p]

    # ---- lots ----------------------------------------------------------------------------------------------------
    lots = rows(f"{local}/reference/lot_sizes.csv")
    for r in lots:
        pub = r["method"] == "published"
        r["verification_status"] = "verified_published" if pub else "derived_unverified"
        r["label"] = "" if pub else "derived_unverified"
        r["effective_from"], r["effective_to"] = r["from_date"], r["to_date"]
        r["source_status"] = ("NSE-published lot in the source data" if pub
                              else "derived from OI multiples; no NSE historical lot source in the dataset; not authoritative")
    files.append(write("lot_sizes_labelled.csv", lots))
    summary["lots"] = {"rows": len(lots),
                       "by_status": dict(Counter(r["verification_status"] for r in lots)),
                       "derived_unverified_from_before_2024_07": sum(r["label"] == "derived_unverified" and r["from_date"] < "2024-07-01" for r in lots),
                       "derived_unverified_from_2024_07_on": sum(r["label"] == "derived_unverified" and r["from_date"] >= "2024-07-01" for r in lots),
                       "published_before_2024_07": sum(r["label"] == "" and r["from_date"] < "2024-07-01" for r in lots)}

    # ---- expiries --------------------------------------------------------------------------------------------------
    ex = rows(f"{local}/reference/expiries.csv")
    cov = rows(f"{local}/fo_unified/coverage.csv")
    sl = sorted({r["date"] for r in cov if (num(r["rows"]) or 0) > 0})
    ss, last = set(sl), sl[-1]
    nxt = {d: sl[i + 1] for i, d in enumerate(sl[:-1])}

    def prev(d):
        i = bisect.bisect_left(sl, d)
        return sl[i - 1] if i else None
    by_sym = defaultdict(list)
    for r in ex:
        by_sym[r["symbol"]].append(r)
    closures = {"2005-07-28": "NSE closed (Mumbai floods); expiry held 2005-07-29",
                "2008-11-27": "NSE closed (Mumbai attacks); expiry held 2008-11-28"}
    p4 = [r for r in rows(f"{local}/{P4Q}") if r["quarantine_reason"] == "unresolved_expiry_before_trade_date"]
    p4c = Counter((r["symbol"], r["expiry"]) for r in p4)
    p4d = defaultdict(set)
    for r in p4:
        p4d[(r["symbol"], r["expiry"])].add(r["date"])
    for r in ex:
        e, ls = r["expiry"], r["last_seen"]
        r["successor_expiry"] = ""
        if e > last:
            o, lab = "future_expiry", "not_yet_checkable"
        elif e in ss:
            o, lab = "expiry_is_trading_session", ""
        elif e in closures:
            o, lab = "closure_adjusted_expiry", "documented_exception:closure_adjusted_expiry"
        elif ls == prev(e):
            o, lab = "holiday_expiry_label", "documented_exception:holiday_expiry_label"
        else:
            nd = nxt.get(ls)
            d0 = date.fromisoformat(e)
            succ = [s for s in by_sym[r["symbol"]] if s["expiry"] != e and s["first_seen"] in (ls, nd)
                    and abs((date.fromisoformat(s["expiry"]) - d0).days) <= 7]
            if succ:
                o, lab = "expiry_redated", "documented_exception:expiry_redated"
                r["successor_expiry"] = "|".join(sorted({s["expiry"] for s in succ}))
            else:
                o, lab = "ended_early_no_successor", "unresolved:moved_to_6B"
        r["primary_outcome"], r["label"] = o, lab
        r["last_seen_after_expiry"] = str(e <= last and ls > e)
        k = (r["symbol"], e)
        r["phase4_quarantined_records"] = p4c.get(k, 0)
        r["phase4_quarantine_dates"] = "|".join(sorted(p4d.get(k, ())))
        if r["last_seen_after_expiry"] == "True":
            if o == "closure_adjusted_expiry":
                r["seen_after_expiry_accounting"] = f"closure: {closures[e]}; records labelled in Phase 4 (valid_holiday_adjusted)"
            elif p4c.get(k) and r["phase4_quarantine_dates"] == ls:
                r["seen_after_expiry_accounting"] = "phase4_quarantine: all post-expiry records quarantined (unresolved_expiry_before_trade_date)"
            else:
                r["seen_after_expiry_accounting"] = "UNEXPLAINED"
        else:
            r["seen_after_expiry_accounting"] = ""
        r["closure_note"] = closures.get(e, "")
    files.append(write("expiries_labelled.csv", ex))
    oc = Counter(r["primary_outcome"] for r in ex)
    # overlap accounting (requirement B): primary outcome x seen-after-expiry x Phase 4 quarantine
    ov = Counter((r["primary_outcome"], r["last_seen_after_expiry"], "yes" if r["phase4_quarantined_records"] else "no",
                  r["expiry"] if r["last_seen_after_expiry"] == "True" or r["primary_outcome"] == "closure_adjusted_expiry" else "")
                 for r in ex)
    ovr = [{"primary_outcome": a, "last_seen_after_expiry": b, "in_phase4_expiry_quarantine": c, "expiry": d, "expiries": n}
           for (a, b, c, d), n in sorted(ov.items())]
    files.append(write("expiry_overlap_accounting.csv", ovr))
    files.append(write("expiries_ended_early_6B.csv", [r for r in ex if r["primary_outcome"] == "ended_early_no_successor"]))
    sa = [r for r in ex if r["last_seen_after_expiry"] == "True"]
    summary["expiries"] = {
        "rows": len(ex), "primary_outcome": dict(oc), "primary_outcome_total": sum(oc.values()),
        "seen_after_expiry": len(sa),
        "seen_after_by_accounting": dict(Counter(r["seen_after_expiry_accounting"].split(":")[0] for r in sa)),
        "seen_after_by_outcome": dict(Counter(r["primary_outcome"] for r in sa)),
        "closure_not_seen_after": sum(r["primary_outcome"] == "closure_adjusted_expiry" and r["last_seen_after_expiry"] == "False" for r in ex),
        "phase4_quarantine_records": len(p4), "phase4_quarantine_contracts_symbol_expiry": len(p4c),
        "phase4_records_matched_to_expiry_rows": sum(p4c[(r["symbol"], r["expiry"])] for r in ex if (r["symbol"], r["expiry"]) in p4c),
        "ended_early_no_successor": [f"{r['symbol']} {r['expiry']}" for r in ex if r["primary_outcome"] == "ended_early_no_successor"]}

    # ---- index -----------------------------------------------------------------------------------------------------
    lab, qlog, dup = [], [], []
    dl_cache = {}

    def dline(p, n):
        if p not in dl_cache:
            dl_cache[p] = data_lines(text(f"{local}/{p}"))
        return dl_cache[p][n - 1]
    hist = {}

    def hline(p, key):
        if p not in hist:
            L = data_lines(text(f"{local}/{p}"))
            hist[p] = {ln.split(",")[0]: (i + 1, ln) for i, ln in enumerate(L)}
        return hist[p].get(key, ("", ""))
    seen_dup = Counter()
    for r in ic:
        c, p = r["check"], r["path"]
        rec = {"check": c, "dataset": r["dataset"], "date": r["date"] or r["key"], "path": p, "key": r["key"],
               "value": r["value"], "source_sha256": src(p)}
        if c == "index_bad_close":
            n = int(float(r["raw_line"]))
            rec.update(raw_line=n, source_line=dline(p, n), label="documented_exception:index_not_computed",
                       action="label", use_in_returns="False",
                       reason="NSE 'not computed' line (open/high/low '-', close 0); not a genuine zero value or return")
        elif c == "index_file_vs_history":
            L = data_lines(text(f"{local}/{p}"))
            n = next(i + 1 for i, ln in enumerate(L) if "VIX" in ln.upper())
            hn, hl = hline("index_history/INDIA_VIX.csv", r["date"])
            rec.update(raw_line=n, source_line=L[n - 1], history_path="index_history/INDIA_VIX.csv", history_raw_line=hn,
                       history_line=hl, abs_diff=r["abs_diff"], use_in_returns="True")
            if float(r["abs_diff"]) <= 0.0100001:
                rec.update(label="documented_exception:rounding_0.01", action="label", reason="daily file and history differ by 0.01")
            else:
                rec.update(label="unresolved", action="label", reason=f"daily file and history differ by {r['abs_diff']}")
        elif c == "index_duplicate_dates":
            seen_dup[(p, r["key"])] += 1
            lines = [int(x) for x in r["raw_lines"].split("|")]
            closes = r["closes_this_day"].split("|")
            if "Alpha" in r["key"]:
                n = lines[closes.index(r["value"].split("=")[1])]
            else:
                n = lines[seen_dup[(p, r["key"])] - 1]
            rec.update(raw_line=n, source_line=dline(p, n))
            if "Alpha" in r["key"] and r["value"] == "close=1572.9":
                rec.update(label="quarantine:index_second_series_same_name", action="quarantine", use_in_returns="False",
                           reason=f"second CNX Alpha line; does not continue the series (prev {r['closes_prev_file']}, next {r['closes_next_file']})")
                qlog.append(rec)
            elif "Alpha" in r["key"]:
                rec.update(label="retained:continues_series", action="label", use_in_returns="True",
                           reason=f"continues the series (prev {r['closes_prev_file']}, next {r['closes_next_file']})")
            elif n == lines[-1]:
                rec.update(label="duplicate_removal", action="remove_from_clean_output", use_in_returns="False",
                           reason=f"identical to raw line {lines[0]} in the same file; raw line kept")
                dup.append(rec)
            else:
                rec.update(label="retained:first_of_identical_pair", action="label", use_in_returns="True",
                           reason=f"identical line {lines[-1]} removed from the clean output")
        else:
            if p.startswith("index_history/"):
                n, sline = hline(p, r["key"])
            else:
                L = data_lines(text(f"{local}/{p}"))
                n = next(i + 1 for i, ln in enumerate(L) if ln.split(",")[0].strip().strip('"') == r["key"])
                sline = L[n - 1]
            rec.update(raw_line=n, source_line=sline)
            v = [num(x) for x in sline.split(",")[1:5]] if p.startswith("index_history/") else [None] * 4
            if r["dataset"] == "NIFTY_IT" and None not in v and v[3] < v[2] and v[3] * 5 < v[0]:
                rec.update(label="quarantine:index_history_scale_inconsistency", action="quarantine", use_in_returns="False",
                           reason="close is about 1/10 of open/high/low (2003-08 to 2005); no second source in the dataset")
                qlog.append(rec)
            else:
                rec.update(label="unresolved", action="label", use_in_returns="True", reason="OHLC inconsistent; no authoritative second source")
        lab.append(rec)
    cols = ["check", "dataset", "date", "path", "key", "value", "raw_line", "source_line", "source_sha256", "label", "action",
            "use_in_returns", "reason", "history_path", "history_raw_line", "history_line", "abs_diff"]
    files.append(write("index_labels.csv", lab, cols))
    files.append(write("index_quarantine_log.csv", qlog, cols))
    files.append(write("index_duplicate_removal_audit.csv", dup, cols))
    # clean copies of the affected files (all other lines byte-identical; raw files untouched)
    excl = defaultdict(set)
    for r in qlog + dup:
        excl[r["path"]].add(int(r["raw_line"]))
    for p, ns in excl.items():
        L = data_lines(text(f"{local}/{p}"))
        keep = [ln for i, ln in enumerate(L, 1) if i not in ns]
        name = f"clean/{p.replace('.gz', '')}"
        os.makedirs(os.path.dirname(f"{OUT}/{name}"), exist_ok=True)
        open(f"{OUT}/{name}", "w", encoding="latin-1").write("\n".join(keep) + "\n")
        files.append(f"{OUT}/{name}")
    files.append(write("clean/index_clean_exclusions.csv", [{"path": r["path"], "raw_line": r["raw_line"], "date": r["date"],
                 "key": r["key"], "label": r["label"], "source_line": r["source_line"]} for r in qlog + dup]))
    summary["index"] = {"flags": len(lab), "by_label": dict(Counter(r["label"] for r in lab)),
                        "quarantined": len(qlog), "duplicate_removal": len(dup),
                        "clean_files": {p: {"raw_lines": len(data_lines(text(f'{local}/{p}'))), "excluded": len(ns)} for p, ns in excl.items()}}

    # ---- participant -----------------------------------------------------------------------------------------------
    # Re-read from the raw line (csv module). Three raw layouts matter here:
    #  - NSE wrote "NA" in some cells (2012-01-03 DII): unresolved, nothing quarantined
    #  - header written into the title line, so every row label sits one row above its values (2013-08-22 OI): quarantine whole row
    #  - total column differs from the sum of its components: <=2 rounding label, >100 quarantine that total field only
    allp = dl("/tmp/im", ["history/*/participant/*", "data/*/*/*/participant_*.csv"])
    import glob
    def offset_layout(lines):
        # a "Client Type" row that carries numbers: the header went into the title line and labels moved up one row
        for x in lines:
            f = [y.strip().strip('"') for y in x.split(",")]
            if re.match(r"client[_ ]type$", f[0], re.I) and len(f) > 1 and num(f[1]) is not None:
                return True
        return False
    allfiles = sorted(os.path.relpath(f, allp) for f in glob.glob(f"{allp}/history/*/participant/*") + glob.glob(f"{allp}/data/*/*/*/participant_*.csv"))
    shifted = [p for p in allfiles if offset_layout(text(f"{allp}/{p}").splitlines())]
    plab, pq = [], []
    pcache = {}

    def sides(lines, n):
        h = next(i for i, x in enumerate(lines) if x.lower().lstrip('"\t ').startswith(("client_type", "client type")) and "long" in x.lower())
        hdr = [x.strip().strip('"').lower() for x in next(csv.reader([lines[h]]))]
        v = [x.strip() for x in next(csv.reader([lines[n - 1]]))]
        d = dict(zip(hdr, v))
        out = {}
        for side in ("long", "short"):
            comp = [d[k] for k in hdr if side in k and "total" not in k]
            tot = next(d[k] for k in hdr if "total" in k and side in k)
            out[side] = (num(tot), sum(num(x) or 0 for x in comp), [x for x in comp + [tot] if num(x) is None])
        return out
    for r in pf:
        p, n = r["path"], int(r["raw_line"])
        if p not in pcache:
            pcache[p] = text(f"{local}/{p}").splitlines()
        lines = pcache[p]
        sline = lines[n - 1]
        rec = {"path": p, "date": r["date"], "kind": r["kind"], "raw_line": n, "client_type": r["client_type"],
               "source_line": sline, "source_sha256": src(p), "flagged": "True"}
        if p in shifted:
            rec.update(total_long="", sum_long="", total_short="", sum_short="", diff_long="", diff_short="",
                       label="quarantine:participant_row_labels_offset", quarantined_fields="all", components_available="False",
                       reason="title line holds the header, so each row label sits one row above its values (e.g. the TOTAL row is empty "
                              "and the values with long = short are under 'Pro'); values not re-attributed")
            pq.append(rec)
            plab.append(rec)
            continue
        s_ = sides(lines, n)
        (tl, sl_, nl), (ts, ss_, ns) = s_["long"], s_["short"]
        dlg = None if tl is None else tl - sl_
        dsh = None if ts is None else ts - ss_
        rec.update(total_long=tl, sum_long=sl_, total_short=ts, sum_short=ss_, diff_long=dlg, diff_short=dsh)
        if nl or ns:
            rec.update(label="unresolved", quarantined_fields="", components_available="True",
                       reason=f"NSE published non-numeric cell(s) {sorted(set(nl + ns))} in this row; totals equal the numeric components")
        elif max(abs(dlg), abs(dsh)) <= 2:
            rec.update(label="documented_exception:nse_total_rounding", quarantined_fields="", components_available="True",
                       reason="NSE total differs from the sum of its columns by 1-2 contracts")
        elif max(abs(dlg), abs(dsh)) > 100:
            qf = [s for s, d in (("total_long", dlg), ("total_short", dsh)) if abs(d) > 100]
            rec.update(label="quarantine:participant_total_mismatch", quarantined_fields="|".join(qf), components_available="True",
                       reason=f"total differs from the sum of its components by {dlg:g} (long) / {dsh:g} (short); components kept")
            pq.append(rec)
        else:
            rec.update(label="unresolved", quarantined_fields="", components_available="True", reason="total off by 3-100")
        plab.append(rec)
    flagged_keys = {(r["path"], r["raw_line"]) for r in plab}
    extra = 0
    for p in shifted:
        lines = text(f"{allp}/{p}").splitlines()
        for i, x in enumerate(lines, 1):
            f0 = x.split(",")[0].strip().strip('"')
            if re.match(r"^(client[_ ]type|client|dii|fii|pro|total)$", f0, re.I) and (p, i) not in flagged_keys:
                pq.append({"path": p, "date": re.search(r"(\d{8})", p).group(1) if re.search(r"(\d{8})", p) else "", "kind": "oi" if "_oi" in p else "vol",
                           "raw_line": i, "client_type": f0, "source_line": x, "source_sha256": sha(f"{allp}/{p}"),
                           "label": "quarantine:participant_row_labels_offset", "quarantined_fields": "all", "components_available": "False",
                           "reason": "same offset layout as the flagged rows (found by a full scan; not in the original flags)", "flagged": "False"})
                extra += 1
    pcols = ["path", "date", "kind", "raw_line", "client_type", "source_line", "source_sha256", "total_long", "sum_long", "total_short",
             "sum_short", "diff_long", "diff_short", "label", "quarantined_fields", "components_available", "reason", "flagged"]
    files.append(write("participant_labels.csv", plab, pcols))
    files.append(write("participant_quarantine_log.csv", pq, pcols))
    summary["participant"] = {"flags": len(plab), "by_label": dict(Counter(r["label"] for r in plab)),
                              "quarantine_files": dict(Counter(r["path"] for r in pq)),
                              "quarantined_fields": dict(Counter(r["quarantined_fields"] for r in pq)),
                              "files_scanned_for_offset_layout": len(glob.glob(f"{allp}/history/*/participant/*") + glob.glob(f"{allp}/data/*/*/*/participant_*.csv")),
                              "offset_layout_files": shifted, "offset_rows_not_in_flags_quarantined": extra}

    # ---- expected counts (approved in the Phase 6A review) ----------------------------------------------------------
    got = {"holiday": oc["holiday_expiry_label"], "closure": oc["closure_adjusted_expiry"], "redated": oc["expiry_redated"],
           "no_successor": oc["ended_early_no_successor"], "seen_after": len(sa),
           "not_computed": summary["index"]["by_label"].get("documented_exception:index_not_computed", 0),
           "rounding": summary["index"]["by_label"].get("documented_exception:rounding_0.01", 0),
           "vix_unresolved": sum(r["label"] == "unresolved" and r["check"] == "index_file_vs_history" for r in lab),
           "nifty_it": summary["index"]["by_label"].get("quarantine:index_history_scale_inconsistency", 0),
           "ohlc_unresolved": sum(r["label"] == "unresolved" and r["check"] == "index_ohlc_inconsistent" for r in lab),
           "p_rounding": summary["participant"]["by_label"].get("documented_exception:nse_total_rounding", 0),
           "p_total": summary["participant"]["by_label"].get("quarantine:participant_total_mismatch", 0),
           "p_offset": summary["participant"]["by_label"].get("quarantine:participant_row_labels_offset", 0),
           "p_empty": summary["participant"]["by_label"].get("unresolved", 0)}
    summary["expected_vs_got"] = {k: [EXPECT[k], got[k]] for k in EXPECT}
    summary["unexplained_seen_after_expiry"] = sum(r["seen_after_expiry_accounting"] == "UNEXPLAINED" for r in ex)
    summary["source_files_sha256"] = sources
    ok = all(EXPECT[k] == got[k] for k in EXPECT) and summary["unexplained_seen_after_expiry"] == 0
    summary["all_expected_counts_match"] = ok
    json.dump(summary, open(f"{OUT}/implementation_summary.json", "w"), indent=1, default=str)
    files.append(f"{OUT}/implementation_summary.json")
    print(json.dumps({"expected_vs_got": summary["expected_vs_got"], "unexplained_seen_after_expiry": summary["unexplained_seen_after_expiry"],
                      "expiry_outcomes": summary["expiries"]["primary_outcome"], "seen_after_by_accounting": summary["expiries"]["seen_after_by_accounting"],
                      "lots": summary["lots"], "index_by_label": summary["index"]["by_label"], "participant_by_label": summary["participant"]["by_label"],
                      "offset_layout_files": len(summary["participant"]["offset_layout_files"]), "offset_rows_not_in_flags": extra}, default=str))
    if not ok:
        sys.exit("expected counts differ; nothing committed")
    commit(files, "phase 6A implementation: labels, quarantines, GSEC10 duplicate_removal, expiry overlap accounting")


# ----------------------------------------------------------------------------------------------------------------------
def validate():
    """Independent: csv module only, re-reads every raw file, never reuses the implementation's parsing."""
    local = dl("/tmp/va", ["reference/lot_sizes.csv", "reference/expiries.csv", "fo_unified/coverage.csv", P4Q, f"{HF}/*", f"{HF}/clean/**"])
    I = lambda n: list(csv.DictReader(open(f"{local}/{HF}/{n}", newline="", encoding="latin-1")))
    summ = json.load(open(f"{local}/{HF}/implementation_summary.json"))
    il, pl = I("index_labels.csv"), I("participant_labels.csv")
    dl("/tmp/va", sorted({r["path"] for r in il} | {r["path"] for r in pl} | {"index_history/INDIA_VIX.csv"}))
    res, fails = {}, []

    def check(name, cond, detail=""):
        res[name] = bool(cond)
        if not cond:
            fails.append(f"{name} {detail}")

    def raw_bytes_text(p):
        b = open(f"{local}/{p}", "rb").read()
        return gzip.decompress(b).decode("latin-1") if p.endswith(".gz") else b.decode("latin-1")

    # raw files unchanged since implementation
    changed = [p for p, h in summ["source_files_sha256"].items() if hashlib.sha256(open(f"{local}/{p}", "rb").read()).hexdigest() != h]
    check("raw_source_files_unchanged", not changed, len(changed))
    res["raw_source_files_checked"] = len(summ["source_files_sha256"])

    # lots: every original cell identical; status iff method
    raw = list(csv.reader(open(f"{local}/reference/lot_sizes.csv", newline="")))
    lab = list(csv.reader(open(f"{local}/{HF}/lot_sizes_labelled.csv", newline="")))
    w = len(raw[0])
    check("lots_rows_equal", len(raw) == len(lab), (len(raw), len(lab)))
    check("lots_original_cells_identical", all(a == b[:w] for a, b in zip(raw, lab)))
    h = lab[0]
    mi, vi = h.index("method"), h.index("verification_status")
    check("lots_status_iff_method", all((r[vi] == "verified_published") == (r[mi] == "published") for r in lab[1:]))
    res["lots_derived_unverified"] = sum(r[vi] == "derived_unverified" for r in lab[1:])
    res["lots_cells_compared"] = sum(len(r) for r in raw)

    # expiries: recompute independently
    sess = sorted({r["date"] for r in csv.DictReader(open(f"{local}/fo_unified/coverage.csv")) if r["rows"] not in ("", "0", "0.0")})
    S = set(sess)
    exr = list(csv.DictReader(open(f"{local}/reference/expiries.csv")))
    exl = I("expiries_labelled.csv")
    check("expiry_rows_equal", len(exr) == len(exl))
    check("expiry_original_cells_identical", all(all(a[k] == b[k] for k in a) for a, b in zip(exr, exl)))
    cats = Counter(r["primary_outcome"] for r in exl)
    check("expiry_categories_exclusive_and_complete", sum(cats.values()) == len(exr) and all(r["primary_outcome"] for r in exl))
    mism = 0
    for r in exl:
        e, ls = r["expiry"], r["last_seen"]
        if e > sess[-1]:
            want = {"future_expiry"}
        elif e in S:
            want = {"expiry_is_trading_session"}
        elif e in ("2005-07-28", "2008-11-27"):
            want = {"closure_adjusted_expiry"}
        else:
            pv = max(d for d in sess if d < e)
            want = {"holiday_expiry_label"} if ls == pv else {"expiry_redated", "ended_early_no_successor"}
        mism += r["primary_outcome"] not in want
    check("expiry_outcomes_recomputed_equal", mism == 0, mism)
    red = [r for r in exl if r["primary_outcome"] == "expiry_redated"]
    keys = {(r["symbol"], r["expiry"]) for r in exr}
    check("redated_successor_exists", all(all((r["symbol"], s) in keys for s in r["successor_expiry"].split("|")) for r in red))
    sa = [r for r in exr if r["expiry"] <= sess[-1] and r["last_seen"] > r["expiry"]]
    p4 = [r for r in csv.DictReader(open(f"{local}/{P4Q}")) if r["quarantine_reason"] == "unresolved_expiry_before_trade_date"]
    p4k = defaultdict(set)
    for r in p4:
        p4k[(r["symbol"], r["expiry"])].add(r["date"])
    acc = Counter()
    for r in sa:
        k = (r["symbol"], r["expiry"])
        if r["expiry"] in ("2005-07-28", "2008-11-27") and r["last_seen"] == min(d for d in sess if d > r["expiry"]):
            acc["closure_adjusted"] += 1
        elif k in p4k and p4k[k] == {r["last_seen"]}:
            acc["phase4_quarantine"] += 1
        else:
            acc["unexplained"] += 1
    res["seen_after_expiry"] = len(sa)
    res["seen_after_accounting"] = dict(acc)
    check("seen_after_each_counted_once", sum(acc.values()) == len(sa) and acc["unexplained"] == 0)
    check("phase4_quarantine_all_contracts_in_reference", all(k in keys for k in p4k))
    res["phase4_records"], res["phase4_contracts"] = len(p4), len(p4k)
    check("seen_after_matches_labels", {(r["symbol"], r["expiry"]) for r in sa} ==
          {(r["symbol"], r["expiry"]) for r in exl if r["last_seen_after_expiry"] == "True"})
    res["expiry_categories"] = dict(cats)

    # index: each labelled line equals the raw line; values re-derived
    cache = {}

    def L(p):
        if p not in cache:
            cache[p] = [ln for ln in raw_bytes_text(p).splitlines() if ln.strip()]
        return cache[p]
    bad = Counter()
    for r in il:
        ln = L(r["path"])[int(r["raw_line"]) - 1]
        if ln != r["source_line"]:
            bad["line"] += 1
        f = next(csv.reader([ln]))
        f = [x.strip() for x in f]
        if r["label"] == "documented_exception:index_not_computed":
            bad["not_computed"] += not (f[2:5] == ["-", "-", "-"] and num(f[5]) == 0)
        elif r["check"] == "index_file_vs_history":
            hl = L(r["history_path"])[int(r["history_raw_line"]) - 1]
            hv = num(next(csv.reader([hl]))[4])
            d = abs(num(f[5]) - hv)
            bad["vix"] += (r["label"] == "documented_exception:rounding_0.01") != (d <= 0.0100001)
        elif r["dataset"] == "NIFTY_IT":
            o, hi, lo, c = (num(x) for x in f[1:5])
            bad["nifty_it"] += (r["label"] == "quarantine:index_history_scale_inconsistency") != (c < lo and c * 5 < o)
    for k in ("line", "not_computed", "vix", "nifty_it"):
        check(f"index_{k}_verified", bad[k] == 0, bad[k])
    # NIFTY_IT: the 194 are exactly the scale-inconsistent rows in the raw history
    it = [next(csv.reader([x])) for x in L("index_history/NIFTY_IT.csv")[1:]]
    scale = {r[0] for r in it if all(num(v) is not None for v in r[1:5]) and num(r[4]) * 5 < num(r[1])}
    q = I("index_quarantine_log.csv")
    check("nifty_it_quarantine_equals_raw_scale_rows", scale == {r["key"] for r in q if r["dataset"] == "NIFTY_IT"}, len(scale))
    # clean files = raw minus excluded lines, nothing else
    ex_ = I("clean/index_clean_exclusions.csv")
    exs = defaultdict(set)
    for r in ex_:
        exs[r["path"]].add(int(r["raw_line"]))
    for p, ns in exs.items():
        raw_l = L(p)
        cl = [x for x in open(f"{local}/{HF}/clean/{p.replace('.gz', '')}", encoding="latin-1").read().splitlines() if x.strip()]
        check(f"clean_equals_raw_minus_excluded:{p}", cl == [x for i, x in enumerate(raw_l, 1) if i not in ns])
        check(f"clean_row_count:{p}", len(cl) == len(raw_l) - len(ns))
    gs = [r for r in I("index_duplicate_removal_audit.csv")]
    check("gsec10_duplicate_identical_to_kept_line",
          len(gs) == 1 and L(gs[0]["path"])[int(gs[0]["raw_line"]) - 1] == L(gs[0]["path"])[int(gs[0]["raw_line"]) - 2])
    check("index_quarantine_unique", len({(r["path"], r["raw_line"]) for r in q}) == len(q))
    res["index_labels"] = dict(Counter(r["label"] for r in il))
    res["index_quarantined"], res["index_duplicate_removed"] = len(q), len(gs)

    # participant: recompute from the raw line
    pb = Counter()
    pc = {}
    for r in pl:
        if r["path"] not in pc:
            pc[r["path"]] = raw_bytes_text(r["path"]).splitlines()
        ln = pc[r["path"]][int(r["raw_line"]) - 1]
        pb["line"] += ln != r["source_line"]
    pq = I("participant_quarantine_log.csv")
    for r in pl:
        lines = pc[r["path"]]
        if any(re.match(r'^["\s]*client[_ ]type["\s]*,\s*"?[0-9]', x, re.I) for x in lines):
            tot = [x for x in lines if x.upper().startswith("TOTAL")]
            want = "quarantine:participant_row_labels_offset"
            pb["offset_wrong"] += not (r["label"] == want and len(tot) == 1 and set(tot[0].split(",")[1:]) <= {""})
            continue
        hi = [i for i, x in enumerate(lines) if re.match(r'^["\s]*client[_ ]type', x, re.I)][0]
        hdr = [x.strip().strip('"').lower() for x in next(csv.reader([lines[hi]]))]
        v = dict(zip(hdr, [x.strip() for x in next(csv.reader([lines[int(r["raw_line"]) - 1]]))]))
        bad_cells, diffs = False, {}
        for side in ("long", "short"):
            comp = [v[k] for k in hdr if side in k and "total" not in k]
            tk = [k for k in hdr if "total" in k and side in k][0]
            if any(num(x) is None for x in comp + [v[tk]]):
                bad_cells = True
                continue
            diffs[side] = num(v[tk]) - sum(num(x) for x in comp)
        if bad_cells:
            want, qf = "unresolved", ""
        elif max(abs(d) for d in diffs.values()) <= 2:
            want, qf = "documented_exception:nse_total_rounding", ""
        elif max(abs(d) for d in diffs.values()) > 100:
            want = "quarantine:participant_total_mismatch"
            qf = "|".join(f"total_{s}" for s in ("long", "short") if abs(diffs[s]) > 100)
        else:
            want, qf = "unresolved", ""
        pb["label_wrong"] += r["label"] != want
        pb["quarantine_fields_wrong"] += r["quarantined_fields"] != qf
        pb["components_missing"] += want == "quarantine:participant_total_mismatch" and r["components_available"] != "True"
    check("participant_offset_layout_verified", pb["offset_wrong"] == 0, pb["offset_wrong"])
    check("participant_labels_recomputed", pb["label_wrong"] == 0, pb["label_wrong"])
    check("participant_quarantine_fields_recomputed", pb["quarantine_fields_wrong"] == 0, pb["quarantine_fields_wrong"])
    off = [r for r in pq if r["label"] == "quarantine:participant_row_labels_offset"]
    offp = {r["path"] for r in off}
    for p in offp:
        if p not in pc:
            pc[p] = raw_bytes_text(p).splitlines()
    want_off = {(p, str(i)) for p in offp for i, x in enumerate(pc[p], 1)
                if re.match(r'^["\s]*(client[_ ]type|client|dii|fii|pro|total)["\s]*,', x, re.I)}
    check("participant_offset_files_fully_quarantined", want_off == {(r["path"], r["raw_line"]) for r in off})
    check("participant_offset_source_lines_verified", all(pc[r["path"]][int(r["raw_line"]) - 1] == r["source_line"] for r in off))
    check("participant_flagged_quarantine_in_log",
          {(r["path"], r["raw_line"]) for r in pl if r["label"].startswith("quarantine")} <= {(r["path"], r["raw_line"]) for r in pq})
    check("participant_log_only_offset_or_total", all(r["label"] in ("quarantine:participant_row_labels_offset", "quarantine:participant_total_mismatch") for r in pq))
    res["participant_offset_files"] = len(offp)
    res["participant_offset_rows_quarantined"] = len(off)
    check("participant_lines_verified", pb["line"] == 0, pb["line"])
    check("participant_components_kept", pb["components_missing"] == 0)
    check("participant_labels_unique", len({(r["path"], r["raw_line"]) for r in pl}) == len(pl))
    res["participant_labels"] = dict(Counter(r["label"] for r in pl))
    res["participant_quarantined"] = len(pq)
    res["failures"] = fails
    res["all_passed"] = not fails
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(f"{OUT}/validation.json", "w"), indent=1)
    print(json.dumps(res))
    commit([f"{OUT}/validation.json"], "phase 6A independent validation")
    if fails:
        sys.exit(1)


# ----------------------------------------------------------------------------------------------------------------------
def register():
    api, rid = hf_sync.api, hf_sync.repo_id()
    p = retry(hf_hub_download, rid, "repair/unresolved_register.csv", repo_type="dataset", token=api.token, cache_dir="/tmp/rg")
    s = json.load(open(retry(hf_hub_download, rid, f"{HF}/implementation_summary.json", repo_type="dataset", token=api.token, cache_dir="/tmp/rg")))
    reg = list(csv.DictReader(open(p, newline="")))
    cols = list(reg[0].keys())
    il = s["index"]["by_label"]
    ev = f"{HF}/"
    d = "2026-12-09"
    new = [
        ("P6-lot_derived_unverified", "reference", s["lots"]["by_status"].get("derived_unverified", 0), "retained_labelled", "derived_unverified",
         ev + "lot_sizes_labelled.csv", "Derived lots (mainly before 2024-07) are not authoritative; value, method, confidence and dates kept",
         "Verify against an NSE historical lot source if one is found"),
        ("P6-expiry_holiday_label", "reference", 659, "closed", "documented_exception:holiday_expiry_label", ev + "expiries_labelled.csv",
         "NSE kept the scheduled date; contract ended the session before", "None"),
        ("P6-expiry_closure_adjusted", "reference", 397, "closed", "documented_exception:closure_adjusted_expiry", ev + "expiries_labelled.csv",
         "2005-07-28 and 2008-11-27 closures; expiry held the next session", "None"),
        ("P6-expiry_redated", "reference", 338, "closed", "documented_exception:expiry_redated", ev + "expiries_labelled.csv",
         "Same-symbol successor with the new date starts the next session", "None"),
        ("P6-expiry_seen_after_expiry", "reference", 424, "closed", "accounted:overlap", ev + "expiry_overlap_accounting.csv",
         "393 closure-adjusted + 31 Phase 4 quarantine (707 records); each counted once", "None"),
        ("P6-expiry_ended_early_no_successor", "reference", 4, "open", "unresolved:moved_to_6B", ev + "expiries_ended_early_6B.csv",
         "AIRDECCAN, JSTAINLESS, AKRUTI, PVR; investigate each independently, no corporate action assumed", "Phase 6B"),
        ("P6-index_not_computed", "index", il.get("documented_exception:index_not_computed", 0), "closed", "documented_exception:index_not_computed",
         ev + "index_labels.csv", "Never to be read as genuine zero values or returns (use_in_returns=False)", "None"),
        ("P6-index_vix_rounding", "index", il.get("documented_exception:rounding_0.01", 0), "closed", "documented_exception:rounding_0.01",
         ev + "index_labels.csv", "Daily file vs history differ by 0.01", "None"),
        ("P6-index_vix_difference", "index", 5, "open", "unresolved", ev + "index_labels.csv", "Differences 0.03-1.01; no authoritative source",
         "Needs NSE source"),
        ("P6-index_nifty_it_scale", "index", 193, "quarantined", "quarantine:index_history_scale_inconsistency", ev + "index_quarantine_log.csv",
         "Approved quarantine; original values and lines kept", "Reinstate only with an authoritative second source"),
        ("P6-index_cnx_alpha_second_series", "index", 1, "quarantined", "quarantine:index_second_series_same_name", ev + "index_quarantine_log.csv",
         "1,572.9 line (2013-02-08, raw line 34); 4,713.18 kept", "None"),
        ("P6-index_gsec10_duplicate", "index", 1, "closed", "duplicate_removal", ev + "index_duplicate_removal_audit.csv",
         "Removed from clean output only; raw line 48 kept", "None"),
        ("P6-index_ohlc_unresolved", "index", 22, "open", "unresolved", ev + "index_labels.csv", "21 + NIFTY_IT 2005-12-16 (open below low, not the scale issue); no authoritative second source", "Needs NSE source"),
        ("P6-participant_total_rounding", "participant", 1959, "closed", "documented_exception:nse_total_rounding", ev + "participant_labels.csv",
         "NSE totals off by 1-2 contracts", "None"),
        ("P6-participant_total_mismatch", "participant", 23, "quarantined", "quarantine:participant_total_mismatch",
         ev + "participant_quarantine_log.csv", "Total fields only (5 OI files, 2016-2017); components kept", "Reinstate only with an authoritative source"),
        ("P6-participant_row_labels_offset", "participant", 5, "quarantined", "quarantine:participant_row_labels_offset",
         ev + "participant_quarantine_log.csv", "2013-08-22 OI file: row labels one row above their values; whole rows quarantined, nothing re-attributed",
         "Nirmal to decide: keep quarantined, or re-attribute with documented evidence"),
        ("P6-participant_na_cells", "participant", 2, "open", "unresolved", ev + "participant_labels.csv",
         "NSE published NA cells (2012-01-03 DII, OI and volume); totals equal the numeric components", "None available"),
        ("P6-limitation_index_membership", "index", 0, "open", "research_limitation:survivorship_bias", "repair/PHASE6A_IMPLEMENTATION_REPORT.md",
         "SIGNIFICANT: no historical index constituents or membership dates in the dataset; any index or universe study is exposed to survivorship bias",
         "Phase 6B: source NSE constituent history; until then studies must not assume current membership held in the past"),
        ("P6-moved_to_6B", "reference", 0, "open", "scope:phase_6B", "-",
         "Index constituents and membership dates; symbol changes; F&O eligibility changes; corporate-action explanations for terminations; the 3,494 extreme CM price changes",
         "Phase 6B audit"),
    ]
    reg = [r for r in reg if r["issue_id"] and not r["issue_id"].startswith("P6-")]
    for i, ph, ds, n, st, lb, e, dec, nx in [(a, "6A", b, c, dd, ee, f, g, h) for a, b, c, dd, ee, f, g, h in new]:
        reg.append(dict(zip(cols, [i, ph, ds, str(n), st, lb, e, dec, nx, str(n), d])))
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/unresolved_register.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(reg)
    retry(api.create_commit, rid, repo_type="dataset", commit_message="register: Phase 6A outcomes, survivorship limitation, 6B scope",
          operations=[CommitOperationAdd(path_in_repo="repair/unresolved_register.csv", path_or_fileobj=f"{OUT}/unresolved_register.csv")])
    print(f"register: {len(new)} P6 entries, {len(reg)} total")


if __name__ == "__main__":
    {"implement": implement, "validate": validate, "register": register}[sys.argv[1]]()
