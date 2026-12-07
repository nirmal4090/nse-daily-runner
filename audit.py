#!/usr/bin/env python3
"""Data-integrity audit of the Hugging Face dataset.

  python audit.py year 2015        # inspect every history file of one year -> audit_parts/<year>_*.csv
  python audit.py combine          # trading calendar, gaps for every dataset, other datasets, summary

Trading calendar = days with an equity bhavcopy, plus days the NIFTY 50 index has a value (niftyindices).
A day in that calendar with no file is a gap. Gap status:
  never_published   NSE answered 404 for the file (checked), or the date is before NSE started the dataset
  covered_elsewhere another saved dataset has the same information (e.g. index closes in index_history/)
  fetchable         not requested yet or failed; a rerun can still get it
  source_missing    (non-NSE-file datasets) the source itself has no row for that session
  not_yet_updated   after the dataset's latest row; the next scheduled refresh adds it
Integrity checks (per file): unreadable/empty, date inside the file differs from the file's date, row count far
below normal (truncated), duplicate contract or symbol rows, no index options, traded contracts with zero/negative
close, negative open interest, settle price missing.
"""
import csv
import glob
import gzip
import io
import json
import os
import shutil
import statistics
import sys
import zipfile
from collections import defaultdict
from datetime import date, datetime

import pandas as pd
from huggingface_hub import hf_hub_download, snapshot_download

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hf_sync  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
PARTS = os.path.join(ROOT, "audit_parts")
OUT = os.path.join(ROOT, "audit")
START = {  # first date NSE published each dataset (before it: never_published)
    "cm_bhav": "2000-01-03", "fo_bhav": "2000-06-12", "delivery": "2002-01-01", "participant_oi": "2012-01-02",
    "participant_vol": "2012-01-02", "indices": "2000-01-03", "fo_ban": "2008-01-01", "fii_stats": "2008-01-01",
}
api = hf_sync.api


def read_bytes(path):
    if path.endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            return z.read(z.namelist()[0])
    if path.endswith(".gz"):
        return gzip.open(path).read()
    return open(path, "rb").read()


def parse_day(s):
    s = str(s).strip()
    for fmt in ("%d-%b-%Y", "%d-%b-%y", "%Y-%m-%d", "%d-%m-%Y", "%d-%B-%Y", "%d%b%Y"):
        try:
            return datetime.strptime(s.title() if "%b" in fmt or "%B" in fmt else s, fmt).date().isoformat()
        except ValueError:
            pass
    return None


def repair_csv(body):
    """NSE files from 2003 sometimes lose a newline, so one line carries two rows. Split them back."""
    lines = body.decode("latin-1").splitlines()
    head = lines[0].split(",")
    n, rows, fixed = len(head), [], 0
    for ln in lines[1:]:
        f = ln.split(",")
        if len(f) <= n:
            rows.append(f + [""] * (n - len(f)))
            continue
        fixed += 1
        w = n - 1 if head[-1].strip() == "" else n
        for i in range(0, len(f), w):
            part = f[i:i + w]
            if any(x.strip() for x in part):
                rows.append((part + [""] * n)[:n])
    df = pd.DataFrame(rows, columns=[h.strip() for h in head])
    for c in df.columns:
        num = pd.to_numeric(df[c], errors="coerce")
        if num.notna().sum() >= 0.9 * df[c].astype(str).str.strip().ne("").sum():
            df[c] = num
    return df, fixed


def check_fo(df, day):
    issues, stats = [], {}
    cols = set(df.columns)
    if "FinInstrmTp" in cols:   # UDiFF
        df = df.rename(columns={"FinInstrmTp": "inst", "TckrSymb": "sym", "XpryDt": "exp", "StrkPric": "strike",
                                "OptnTp": "opt", "ClsPric": "close", "SttlmPric": "settle", "OpnIntrst": "oi",
                                "TtlTradgVol": "vol", "TradDt": "dt"})
        idx_opt = df["inst"].eq("IDO")
    else:
        df = df.rename(columns={"INSTRUMENT": "inst", "SYMBOL": "sym", "EXPIRY_DT": "exp", "STRIKE_PR": "strike",
                                "OPTION_TYP": "opt", "OPTIONTYPE": "opt", "CLOSE": "close", "SETTLE_PR": "settle",
                                "OPEN_INT": "oi", "CONTRACTS": "vol", "TIMESTAMP": "dt"})
        idx_opt = df["inst"].astype(str).str.strip().eq("OPTIDX")
    stats["rows"] = len(df)
    stats["index_option_rows"] = int(idx_opt.sum())
    stats["nifty_option_rows"] = int((idx_opt & df["sym"].astype(str).str.strip().eq("NIFTY")).sum())
    if "dt" in df:
        ds = {parse_day(x) for x in df["dt"].dropna().astype(str).unique()[:5]}
        if ds and day not in ds:
            issues.append(("date_mismatch", f"file says {sorted(d for d in ds if d)}"))
    key = [c for c in ("inst", "sym", "exp", "strike", "opt") if c in df]
    dup = int(df.duplicated(key).sum())
    if dup:
        same = int(df.duplicated().sum())
        if same == dup:
            issues.append(("duplicate_rows_identical", f"{dup} rows repeated exactly (safe to drop)"))
        else:
            issues.append(("duplicate_contracts", f"{dup} rows, {dup - same} with different values"))
    vol = pd.to_numeric(df.get("vol"), errors="coerce").fillna(0)
    close = pd.to_numeric(df.get("close"), errors="coerce")
    bad = int(((vol > 0) & ~(close > 0)).sum())
    if bad:
        issues.append(("traded_with_zero_close", f"{bad} contracts"))
    oi = pd.to_numeric(df.get("oi"), errors="coerce")
    if (oi < 0).any():
        issues.append(("negative_oi", f"{int((oi < 0).sum())} rows"))
    if "settle" in df and pd.to_numeric(df["settle"], errors="coerce").isna().mean() > 0.5:
        issues.append(("settle_missing", "most rows"))
    if day >= "2001-06-04" and stats["nifty_option_rows"] == 0:
        issues.append(("no_nifty_options", "NIFTY index options missing"))
    return issues, stats


def check_cm(df, day):
    issues, stats = [], {}
    if "TckrSymb" in df:
        sym, ser, dt = df["TckrSymb"], df.get("SctySrs"), df.get("TradDt")
    else:
        sym, ser, dt = df["SYMBOL"], df.get("SERIES"), df.get("TIMESTAMP")
    stats["rows"] = len(df)
    if dt is not None:
        ds = {parse_day(x) for x in dt.dropna().astype(str).unique()[:5]}
        if ds and day not in ds:
            issues.append(("date_mismatch", f"file says {sorted(d for d in ds if d)}"))
    keydf = pd.DataFrame({"s": sym.astype(str).str.strip(), "r": ser.astype(str).str.strip() if ser is not None else ""})
    dup = int(keydf.duplicated().sum())
    if dup:
        issues.append(("duplicate_symbols", f"{dup} rows"))
    return issues, stats


def year(y):
    rid = hf_sync.repo_id()
    local = snapshot_download(rid, repo_type="dataset", allow_patterns=[f"history/{y}/**"], token=api.token,
                              local_dir=os.path.join("/tmp", f"h{y}"))
    base = os.path.join(local, "history", str(y))
    man = json.load(open(os.path.join(base, "manifest.json")))
    files = defaultdict(dict)
    for p in glob.glob(os.path.join(base, "*", "*")):
        name = os.path.basename(p)
        ds, rest = name.rsplit("_", 1)
        files[rest[:8]][ds] = p
    status_rows, issue_rows, stat_rows = [], [], []
    for day, st in sorted(man.items()):
        if st.get("_holiday"):
            status_rows.append((day, "_holiday", "HOLIDAY"))
            continue
        key = day.replace("-", "")
        for ds, s in st.items():
            status_rows.append((day, ds, s))
        for ds, p in files.get(key, {}).items():
            try:
                body = read_bytes(p)
            except Exception as e:
                issue_rows.append((day, ds, "unreadable", type(e).__name__))
                continue
            if len(body) < 20:
                issue_rows.append((day, ds, "empty_file", f"{len(body)} bytes"))
                continue
            stat = {"date": day, "dataset": ds, "bytes": len(body)}
            if ds in ("cm_bhav", "fo_bhav"):
                try:
                    try:
                        df = pd.read_csv(io.BytesIO(body), low_memory=False)
                    except pd.errors.ParserError:
                        df, fixed = repair_csv(body)
                        issue_rows.append((day, ds, "malformed_rows_repaired",
                                           f"{fixed} lines held two rows joined together; split back"))
                    df.columns = [c.strip() for c in df.columns]
                    iss, st2 = (check_fo if ds == "fo_bhav" else check_cm)(df, day)
                    stat.update(st2)
                    issue_rows += [(day, ds, a, b) for a, b in iss]
                except Exception as e:
                    issue_rows.append((day, ds, "unparseable", f"{type(e).__name__}: {e}"[:120]))
            stat_rows.append(stat)
    os.makedirs(PARTS, exist_ok=True)
    pd.DataFrame(status_rows, columns=["date", "dataset", "status"]).to_csv(f"{PARTS}/{y}_status.csv", index=False)
    pd.DataFrame(issue_rows, columns=["date", "dataset", "issue", "detail"]).to_csv(f"{PARTS}/{y}_issues.csv", index=False)
    pd.DataFrame(stat_rows).to_csv(f"{PARTS}/{y}_stats.csv", index=False)
    shutil.rmtree(local, ignore_errors=True)
    print(f"{y}: {len(man)} weekdays, {len(issue_rows)} issues")


def combine():
    rid = hf_sync.repo_id()
    get = lambda p: hf_hub_download(rid, p, repo_type="dataset", token=api.token)
    allf = set(api.list_repo_files(rid, repo_type="dataset"))
    have_years = sorted(int(os.path.basename(f)[:4]) for f in glob.glob(f"{PARTS}/*_status.csv"))
    missing_years = [y for y in range(2000, date.today().year + 1) if y not in have_years]
    if missing_years:
        print(f"WARNING: no audit part for years {missing_years}; their files show as gaps", flush=True)
    st = pd.concat([pd.read_csv(f) for f in glob.glob(f"{PARTS}/*_status.csv")])
    iss = pd.concat([pd.read_csv(f) for f in glob.glob(f"{PARTS}/*_issues.csv")])
    stats = pd.concat([pd.read_csv(f) for f in glob.glob(f"{PARTS}/*_stats.csv")])
    # Daily collector days (data/YYYY/MM/DD/status.json) after the history range
    daily = {}
    for f in sorted(x for x in allf if x.startswith("data/") and x.endswith("/status.json")):
        d = "-".join(f.split("/")[1:4])
        s = json.load(open(get(f)))
        if not s.get("_holiday"):
            daily[d] = {k.split(".")[0]: v.get("status") for k, v in s.items() if isinstance(v, dict)}
    nifty = pd.read_csv(get("index_history/NIFTY_50.csv"))
    nifty_days = set(nifty["date"])
    cm_days = set(st[(st.dataset == "cm_bhav") & (st.status == "OK")].date) | \
        {d for d, s in daily.items() if s.get("cm_bhav") == "OK"}
    cal = sorted(cm_days | {d for d in nifty_days if d >= "2000-01-03"})
    last = max(cal)
    gaps, cal_issues = [], []
    for d in sorted(nifty_days - cm_days):
        if d >= "2000-01-03":
            cal_issues.append((d, "calendar", "index_traded_no_equity_bhav", "NIFTY 50 has a value but no equity bhavcopy"))
    for d in sorted(cm_days - nifty_days):
        cal_issues.append((d, "calendar", "equity_bhav_no_index_value", "possible special session; check"))
    hist = {(r.date, r.dataset): r.status for r in st.itertuples()}
    idx_hist_days = nifty_days
    datasets = list(START) 
    for ds in datasets:
        for d in cal:
            if d < START[ds]:
                continue
            s = hist.get((d, ds)) or daily.get(d, {}).get(ds)
            if s == "OK":
                continue
            if s == "NO_FILE":
                status = "covered_elsewhere" if ds == "indices" and d in idx_hist_days else "never_published"
            elif s is None and d in daily or s is None and (d, "cm_bhav") in hist:
                status = "fetchable"   # day collected but this dataset never requested
            elif s is None:
                status = "fetchable"
            else:
                status = "fetchable"   # FAILED
            gaps.append((ds, d, s or "NOT_REQUESTED", status))
    # Other datasets against the calendar
    def series_gaps(name, days, start):
        last_have = max(days) if days else ""
        for d in cal:
            if d >= start and d not in days:
                gaps.append((name, d, "MISSING", "not_yet_updated" if d > last_have else "source_missing"))
    vix = pd.read_csv(get("index_history/INDIA_VIX.csv"))
    series_gaps("india_vix", set(vix.date), "2009-03-02")
    if vix.date.duplicated().any():
        cal_issues.append(("", "india_vix", "duplicate_dates", str(int(vix.date.duplicated().sum()))))
    for f in sorted(x for x in allf if x.startswith("index_history/") and x.endswith(".csv")
                    and "summary" not in x and "VIX" not in x):
        df = pd.read_csv(get(f))
        if df.empty:
            continue
        nm = os.path.basename(f)[:-4]
        series_gaps(f"index:{nm}", set(df.date), max(df.date.min(), "2000-01-03"))
        if df.date.duplicated().any():
            cal_issues.append(("", f"index:{nm}", "duplicate_dates", str(int(df.date.duplicated().sum()))))
        c = pd.to_numeric(df.close, errors="coerce")
        if (c <= 0).any() or c.isna().any():
            cal_issues.append(("", f"index:{nm}", "missing_or_zero_close", str(int(((c <= 0) | c.isna()).sum()))))
    fpi = pd.concat([pd.read_csv(get(f)) for f in sorted(x for x in allf if x.startswith("fpi/") and x.endswith(".csv"))
                     if os.path.getsize(get(f)) > 100])
    series_gaps("nsdl_fpi", set(fpi.date), "2000-01-03")
    mc = pd.read_csv(get("moneycontrol/fii_dii.csv"))
    series_gaps("moneycontrol_fii", set(mc[mc.fii_cash.notna()].date), "2006-04-05")
    series_gaps("moneycontrol_dii", set(mc[mc.dii_cash.notna()].date), "2007-04-16")
    # Truncation: rows far below the rolling median for that dataset
    for ds in ("cm_bhav", "fo_bhav"):
        s = stats[stats.dataset == ds].sort_values("date").copy()
        s["med"] = s["rows"].rolling(21, center=True, min_periods=5).median()
        for r in s[s["rows"] < 0.5 * s["med"]].itertuples():
            cal_issues.append((r.date, ds, "row_count_low", f"{int(r.rows)} rows vs ~{int(r.med)} normally"))
    # Write outputs
    os.makedirs(OUT, exist_ok=True)
    g = pd.DataFrame(gaps, columns=["dataset", "date", "recorded_status", "gap_type"]).sort_values(["dataset", "date"])
    g.to_csv(f"{OUT}/gaps.csv", index=False)
    i = pd.concat([iss, pd.DataFrame(cal_issues, columns=["date", "dataset", "issue", "detail"])])
    i.sort_values(["dataset", "date"]).to_csv(f"{OUT}/integrity_issues.csv", index=False)
    stats.sort_values(["dataset", "date"]).to_csv(f"{OUT}/file_stats.csv", index=False)
    lines = [f"# Data audit ({date.today()})", "",
             f"Years audited: {have_years[0]}-{have_years[-1]}" + (f" (MISSING: {missing_years})" if missing_years else " (all)") + ".", "",
             f"Trading calendar: {len(cal)} sessions, {cal[0]} to {last} (equity bhavcopy days plus NIFTY 50 index days).", "",
             "## Gaps by dataset", "", "| Dataset | From | Sessions expected | Have | never_published | covered_elsewhere | fetchable | source_missing | not_yet_updated |",
             "|---|---|---|---|---|---|---|---|---|"]
    starts = {**START, "india_vix": "2009-03-02", "nsdl_fpi": "2000-01-03", "moneycontrol_fii": "2006-04-05",
              "moneycontrol_dii": "2007-04-16"}
    for ds in sorted(g.dataset.unique().tolist() + [d for d in starts if d not in set(g.dataset)]):
        start = starts.get(ds)
        if ds.startswith("index:"):
            f = f"index_history/{ds[6:]}.csv"
            start = pd.read_csv(get(f)).date.min() if f in allf else cal[0]
        exp = sum(1 for d in cal if d >= (start or cal[0]))
        sub = g[g.dataset == ds]
        cnt = sub.gap_type.value_counts()
        lines.append(f"| {ds} | {start} | {exp} | {exp - len(sub)} | {cnt.get('never_published', 0)} | "
                     f"{cnt.get('covered_elsewhere', 0)} | {cnt.get('fetchable', 0)} | {cnt.get('source_missing', 0)} | {cnt.get('not_yet_updated', 0)} |")
    lines += ["", "## Integrity issues", "", "| Dataset | Issue | Count | First dates |", "|---|---|---|---|"]
    for (ds, issue), sub in i.groupby(["dataset", "issue"]):
        lines.append(f"| {ds} | {issue} | {len(sub)} | {', '.join(map(str, sorted(sub.date.astype(str))[:4]))} |")
    lines += ["", "Full lists: `audit/gaps.csv`, `audit/integrity_issues.csv`, `audit/file_stats.csv`."]
    open(f"{OUT}/SUMMARY.md", "w").write("\n".join(lines) + "\n")
    api.upload_folder(repo_id=rid, repo_type="dataset", folder_path=OUT, path_in_repo="audit",
                      commit_message=f"audit {date.today()}")
    print("\n".join(lines))


if __name__ == "__main__":
    if sys.argv[1] == "year":
        year(int(sys.argv[2]))
    else:
        combine()
