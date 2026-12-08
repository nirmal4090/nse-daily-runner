"""Phase 5.3-5.6: delivery reconciliation against the raw files (read-only; nothing is created, filled or changed).

  python repair_delivery_recon.py year 2021   per-record evidence for the year's delivery flags
  python repair_delivery_recon.py summary     combine years, copied-file checks (delivery 2021-11-04, fii_stats 2018-09-11)

Two-sided: every comparison reads BOTH raw files (delivery and CM bhavcopy) for the day, not the parquet.
5.3/5.4 cm_eq_missing_in_delivery (delivery_file_problem, eligible_missing): is the security in the raw delivery file?
5.5 delivery_qty_vs_cm: raw delivery traded qty vs raw CM volume on the same day and on the neighbouring sessions.
5.6 delivery_pct_mismatch: NSE percentage vs deliverable/traded, rounded and truncated.
Outputs: repair/05_delivery/recon/ (one commit per job). Logs print counts only.
"""
import glob, gzip, hashlib, io, json, os, re, sys
from collections import Counter
import pandas as pd
from huggingface_hub import hf_hub_download, snapshot_download, CommitOperationAdd
import hf_sync
import unified
from repair_fo import retry

HF = "repair/05_delivery/recon"
FLAGS = "integrity_report/final/audit/flagged_records.csv"
ELIG = "repair/03_cm/delivery_reconciliation/cm_delivery_eligibility.csv"
EARLY = "repair/05_delivery/early_2002_unlabelled_quantity/table.csv"


def kv(s):
    return {a: b for a, b in (x.split("=", 1) for x in str(s).split("|") if "=" in x)}


def load(kind, local, y):
    out = {}
    for ymd, p, _ in unified.jobs_for(kind, local, y):
        d = f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:]}"
        t = unified.raw(p)
        df = (unified.delivery_rows if kind == "delivery" else unified.cm_rows)(t)
        df.columns = [c.strip() for c in df.columns]
        for c in df.columns:
            if df[c].dtype == object:
                df[c] = df[c].astype("string").str.strip()
        for c in ("traded_qty", "deliverable_qty", "deliverable_pct", "volume", "close"):
            if c in df:
                df[c] = pd.to_numeric(df[c].astype("string").str.replace(",", ""), errors="coerce")
        out[d] = (os.path.relpath(p, local), hashlib.sha256(open(p, "rb").read()).hexdigest(), df, t)
    return out


def year(y):
    api, rid = hf_sync.api, hf_sync.repo_id()
    local = retry(snapshot_download, rid, repo_type="dataset", token=api.token, local_dir=f"/tmp/r{y}",
                  allow_patterns=[f"history/{y}/delivery/*", f"data/{y}/*/*/delivery.csv.gz", f"history/{y}/cm_bhav/*",
                                  f"data/{y}/*/*/cm_bhav.csv.gz", FLAGS, ELIG, EARLY])
    flg = pd.read_csv(f"{local}/{FLAGS}", dtype=str, keep_default_na=False)
    flg = flg[(flg.dataset == "delivery") & (flg.date.str[:4] == str(y))]
    el = pd.read_csv(f"{local}/{ELIG}", dtype=str, keep_default_na=False)
    el = el[(el.date.str[:4] == str(y)) & el.classification.isin(["delivery_file_problem", "eligible_missing"])]
    early = pd.read_csv(f"{local}/{EARLY}", dtype=str, keep_default_na=False) if os.path.exists(f"{local}/{EARLY}") else pd.DataFrame()
    early_keys = set(zip(early.date, early.symbol, early.series)) if len(early) else set()
    D, C = load("delivery", local, y), load("cm", local, y)
    days = sorted(set(D) | set(C))
    prev = {d: days[i - 1] if i else None for i, d in enumerate(days)}
    nxt = {d: days[i + 1] if i + 1 < len(days) else None for i, d in enumerate(days)}
    os.makedirs("rc", exist_ok=True)
    out = {}

    # 5.3 / 5.4 missing delivery
    rows = []
    for r in el.itertuples():
        rec = {"date": r.date, "symbol": r.symbol, "series": r.series, "phase3_class": r.classification}
        c = C.get(r.date)
        if c:
            cm = c[2][(c[2].symbol == r.symbol) & (c[2].series == r.series)]
            rec.update({"cm_source_file": c[0], "cm_sha256": c[1], "cm_rows": len(cm),
                        "cm_volume_raw": cm.volume.iloc[0] if len(cm) else None})
        else:
            rec.update({"cm_rows": 0})
        d = D.get(r.date)
        if d is None:
            rec["outcome"] = "no_raw_delivery_file"
        else:
            rec.update({"delivery_source_file": d[0], "delivery_sha256": d[1], "delivery_rows_parsed": len(d[2])})
            same = d[2][(d[2].symbol == r.symbol) & (d[2].series == r.series)]
            other = d[2][(d[2].symbol == r.symbol) & (d[2].series != r.series)]
            in_text = re.search(rf"(^|,)\s*{re.escape(r.symbol)}\s*,", d[3], re.M) is not None
            if len(d[2]) == 0 and (r.date, r.symbol, r.series) in early_keys:
                rec["outcome"] = "in_early_2002_unlabelled_table"
            elif len(d[2]) == 0:
                rec["outcome"] = "parsed_empty_file_symbol_in_text_not_in_table" if in_text else "absent_from_raw_delivery (one-quantity file)"
            elif len(same):
                rec.update({"outcome": "present_in_raw_delivery", "delivery_traded_qty": same.traded_qty.iloc[0]})
            elif len(other):
                rec.update({"outcome": "present_under_other_series", "delivery_series": "|".join(other.series.astype(str))})
            elif in_text:
                rec["outcome"] = "symbol_in_raw_text_not_parsed"
            else:
                rec["outcome"] = "absent_from_raw_delivery"
        if rec.get("cm_rows", 0) == 0:
            rec["outcome"] = rec["outcome"] + ";cm_row_not_found_in_raw"
        rows.append(rec)
    miss = pd.DataFrame(rows)
    miss.to_csv(f"rc/missing_{y}.csv", index=False)
    out["missing"] = {f"{a}|{b}": int(n) for (a, b), n in miss.groupby(["phase3_class", "outcome"]).size().items()} if len(miss) else {}
    # files whose parsed delivery is empty though the file exists
    out["delivery_files_parsed_empty"] = [d for d, v in D.items() if len(v[2]) == 0]

    # 5.5 quantity vs CM volume
    q = flg[flg.check == "delivery_qty_vs_cm"]
    qrows = []
    for r in q.itertuples():
        sym, ser = r.record_key.split("|")[:2]
        rec = {"date": r.date, "symbol": sym, "series": ser, "flag_value": r.value}
        d, c = D.get(r.date), C.get(r.date)
        dq = d[2][(d[2].symbol == sym) & (d[2].series == ser)].traded_qty if d else pd.Series(dtype=float)
        rec["delivery_traded_qty_raw"] = dq.iloc[0] if len(dq) else None
        rec["delivery_source_file"] = d[0] if d else ""
        rec["delivery_sha256"] = d[1] if d else ""
        def vol(day, all_series=False):
            cc = C.get(day) if day else None
            if not cc:
                return None
            m = cc[2][(cc[2].symbol == sym) & ((cc[2].series == ser) | all_series)]
            return m.volume.sum() if all_series else (m.volume.iloc[0] if len(m) else None)
        rec.update({"cm_volume_raw": vol(r.date), "cm_volume_all_series": vol(r.date, True),
                    "cm_volume_prev_session": vol(prev.get(r.date)), "cm_volume_next_session": vol(nxt.get(r.date)),
                    "cm_source_file": c[0] if c else "", "cm_sha256": c[1] if c else ""})
        t, v = rec["delivery_traded_qty_raw"], rec["cm_volume_raw"]
        fv = kv(r.value)
        if t is None or v is None or pd.isna(t) or pd.isna(v):
            o = "raw_row_not_found"
        elif str(int(t)) != fv.get("traded_qty", "").split(".")[0] or str(int(v)) != fv.get("volume", "").split(".")[0]:
            o = "flag_value_differs_from_raw (parsing)"
        elif t == rec["cm_volume_all_series"]:
            o = "equals_cm_volume_all_series"
        elif rec["cm_volume_prev_session"] is not None and not pd.isna(rec["cm_volume_prev_session"]) and t == v + rec["cm_volume_prev_session"]:
            o = "equals_cm_volume_this_plus_previous_session"
        elif t == rec["cm_volume_prev_session"]:
            o = "equals_cm_volume_previous_session"
        elif t == rec["cm_volume_next_session"]:
            o = "equals_cm_volume_next_session"
        elif t > v:
            o = "delivery_traded_greater_than_cm"
        else:
            o = "delivery_traded_less_than_cm"
        rec["outcome"] = o
        qrows.append(rec)
    qd = pd.DataFrame(qrows)
    qd.to_csv(f"rc/qty_{y}.csv", index=False)
    out["qty"] = qd.outcome.value_counts().astype(int).to_dict() if len(qd) else {}
    # day-level: share of delivery rows whose traded qty equals CM volume on D-1, D, D+1 (only days with flags)
    dl = []
    for day in sorted(set(qd.date)) if len(qd) else []:
        d = D.get(day)
        if not d or not len(d[2]):
            continue
        rec = {"date": day, "delivery_rows": len(d[2]), "flags": int((qd.date == day).sum())}
        for tag, dd in (("prev", prev.get(day)), ("same", day), ("next", nxt.get(day))):
            cc = C.get(dd) if dd else None
            if not cc:
                rec[f"match_{tag}"] = None; continue
            m = d[2].merge(cc[2][["symbol", "series", "volume"]], on=["symbol", "series"])
            rec[f"match_{tag}"] = round(float((m.traded_qty == m.volume).mean()), 4) if len(m) else None
        pc = C.get(prev.get(day)) if prev.get(day) else None
        sc = C.get(day)
        if pc and sc:
            v2 = sc[2][["symbol", "series", "volume"]].merge(pc[2][["symbol", "series", "volume"]], on=["symbol", "series"], how="left", suffixes=("", "_p"))
            v2["vsum"] = v2.volume + v2.volume_p.fillna(0)
            m = d[2].merge(v2, on=["symbol", "series"])
            rec["match_prev_plus_same"] = round(float((m.traded_qty == m.vsum).mean()), 4) if len(m) else None
        dl.append(rec)
    pd.DataFrame(dl).to_csv(f"rc/qty_days_{y}.csv", index=False)

    # 5.6 percentage
    p = flg[flg.check == "delivery_pct_mismatch"]
    prow = []
    for r in p.itertuples():
        f = kv(r.value)
        t, dq, pc = float(f.get("traded_qty", "nan")), float(f.get("deliverable_qty", "nan")), float(f.get("deliverable_pct", "nan"))
        exact = dq / t * 100 if t else float("nan")
        prow.append({"date": r.date, "key": r.record_key, "traded_qty": t, "deliverable_qty": dq, "pct_published": pc,
                     "pct_exact": exact, "diff": pc - exact,
                     "outcome": "matches_truncation" if abs(int(exact * 100) / 100 - pc) < 1e-9 else
                                ("within_0.01" if abs(pc - exact) <= 0.0100001 else "other")})
    pdf = pd.DataFrame(prow)
    pdf.to_csv(f"rc/pct_{y}.csv", index=False)
    out["pct"] = pdf.outcome.value_counts().astype(int).to_dict() if len(pdf) else {}
    out["pct_by_date_top"] = pdf.date.value_counts().head(5).astype(int).to_dict() if len(pdf) else {}

    # consecutive identical delivery files (content, ignoring nothing)
    hs = [(d, v[1]) for d, v in sorted(D.items())]
    out["identical_consecutive_delivery_files"] = [f"{a}={b}" for (a, x), (b, z) in zip(hs, hs[1:]) if x == z]
    pdh = [(d, pd.util.hash_pandas_object(v[2].drop(columns=["source"], errors="ignore"), index=False).sum()) for d, v in sorted(D.items()) if len(v[2])]
    out["identical_consecutive_delivery_content"] = [f"{a}={b}" for (a, x), (b, z) in zip(pdh, pdh[1:]) if x == z]
    out["year"] = y
    json.dump(out, open(f"rc/summary_{y}.json", "w"), indent=1, default=str)
    ops = [CommitOperationAdd(path_in_repo=f"{HF}/years/{os.path.basename(f)}", path_or_fileobj=f) for f in glob.glob(f"rc/*_{y}.*")]
    retry(api.create_commit, rid, repo_type="dataset", operations=ops, commit_message=f"phase 5 delivery recon {y}")
    print(json.dumps({k: v for k, v in out.items()}, default=str)[:3000])


def summary():
    api, rid = hf_sync.api, hf_sync.repo_id()
    local = retry(snapshot_download, rid, repo_type="dataset", token=api.token, local_dir="/tmp/rs",
                  allow_patterns=[f"{HF}/years/*", "history/2021/delivery/delivery_2021110[34]*", "history/2021/cm_bhav/*2021110[34]*",
                                  "history/2018/fii_stats/fii_stats_2018091[01]*"])
    ss = [json.load(open(f)) for f in sorted(glob.glob(f"{local}/{HF}/years/summary_*.json"))]
    tot = {}
    for key in ("missing", "qty", "pct"):
        c = Counter()
        for s in ss:
            c.update(s.get(key, {}))
        tot[key] = dict(c)
    tot["delivery_files_parsed_empty"] = sum((s["delivery_files_parsed_empty"] for s in ss), [])
    tot["identical_consecutive_delivery_files"] = sum((s["identical_consecutive_delivery_files"] for s in ss), [])
    tot["identical_consecutive_delivery_content"] = sum((s["identical_consecutive_delivery_content"] for s in ss), [])
    # 5.6 copied files
    cp = {}
    def g(pat):
        f = glob.glob(f"{local}/{pat}")
        return f[0] if f else None
    for name, a, b in (("delivery_2021-11-04", "history/2021/delivery/delivery_20211103*", "history/2021/delivery/delivery_20211104*"),
                       ("fii_stats_2018-09-11", "history/2018/fii_stats/fii_stats_20180910*", "history/2018/fii_stats/fii_stats_20180911*")):
        fa, fb = g(a), g(b)
        if not (fa and fb):
            cp[name] = "file missing"; continue
        ba, bb = unified.raw(fa).encode("latin-1"), unified.raw(fb).encode("latin-1")
        rec = {"sha256_prev": hashlib.sha256(open(fa, "rb").read()).hexdigest(), "sha256_this": hashlib.sha256(open(fb, "rb").read()).hexdigest(),
               "decompressed_identical": ba == bb, "bytes_prev": len(ba), "bytes_this": len(bb)}
        txt = bb.decode("latin-1")
        rec["dates_in_prev_file"] = sorted(set(re.findall(r"\d{2}-[A-Za-z]{3}-\d{4}", ba.decode("latin-1"))))[:10]
        rec["dates_in_this_file"] = sorted(set(re.findall(r"\d{2}-[A-Za-z]{3}-\d{4}", txt)))[:10]
        try:
            u16 = bb.decode("utf-16-le", errors="ignore")
            rec["dates_in_this_file_utf16"] = sorted(set(re.findall(r"\d{1,2}[-/ ][A-Za-z]{3}[-/ ,]+\d{4}", u16)))[:10]
        except Exception:
            pass
        if name.startswith("delivery"):
            da, db = unified.delivery_rows(ba.decode("latin-1")), unified.delivery_rows(txt)
            rec["parsed_rows_identical"] = da.reset_index(drop=True).equals(db.reset_index(drop=True))
            ca, cb = g("history/2021/cm_bhav/*20211103*"), g("history/2021/cm_bhav/*20211104*")
            if ca and cb:
                d = pd.read_csv(io.StringIO(txt), dtype=str, skipinitialspace=True, keep_default_na=False)
                d.columns = [c.strip() for c in d.columns]
                d["CLOSE_PRICE"] = pd.to_numeric(d.CLOSE_PRICE, errors="coerce")
                for tag, cf in (("cm_2021-11-03", ca), ("cm_2021-11-04", cb)):
                    cm = unified.cm_rows(unified.raw(cf))
                    cm["close"] = pd.to_numeric(cm.close, errors="coerce")
                    m = d.merge(cm, left_on=["SYMBOL", "SERIES"], right_on=["symbol", "series"])
                    rec[f"close_matches_{tag}"] = round(float((abs(m.CLOSE_PRICE - m.close) < 0.001).mean()), 4)
        cp[name] = rec
    tot["copied_files"] = cp
    os.makedirs("rsum", exist_ok=True)
    json.dump(tot, open("rsum/summary.json", "w"), indent=1, default=str)
    for k in ("missing", "qty", "qty_days", "pct"):
        fs = [f for f in sorted(glob.glob(f"{local}/{HF}/years/{k}_*.csv")) if os.path.getsize(f) > 5]
        if k == "qty":
            fs = [f for f in fs if "qty_days" not in f]
        if fs:
            pd.concat([pd.read_csv(f, dtype=str) for f in fs]).to_csv(f"rsum/{k}_all.csv", index=False)
    retry(api.create_commit, rid, repo_type="dataset", commit_message="phase 5 delivery recon summary",
          operations=[CommitOperationAdd(path_in_repo=f"{HF}/{n}", path_or_fileobj=f"rsum/{n}") for n in os.listdir("rsum")])
    print(json.dumps(tot, default=str)[:4000])


if __name__ == "__main__":
    {"year": lambda: year(int(sys.argv[2])), "summary": summary}[sys.argv[1]]()
