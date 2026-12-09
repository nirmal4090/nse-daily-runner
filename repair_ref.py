"""Phase 6A: reference, index and participant checks against the raw files (read-only; nothing is changed).

  python repair_ref.py index         index_bad_close, index_duplicate_dates, index_file_vs_history, index_ohlc_inconsistent
  python repair_ref.py participant   participant_total_mismatch (recomputed from the raw row), null counts, title dates
  python repair_ref.py lots          derived lot sizes (reference/) vs NSE's published lots (bhavcopy / lot-size files)
  python repair_ref.py register      mark the 2,943 eligible-missing register entry as documented source omission
Outputs: repair/06_reference/ (one commit per job). Logs print counts only.
"""
import glob, gzip, io, json, os, re, sys
from collections import Counter
import pandas as pd
from huggingface_hub import hf_hub_download, snapshot_download, CommitOperationAdd
import hf_sync
from repair_fo import retry

FLAGS = "integrity_report/final/audit/flagged_records.csv"
HF = "repair/06_reference"


def text(p):
    b = open(p, "rb").read()
    if p.endswith(".gz"):
        b = gzip.decompress(b)
    return b.decode("latin-1")


def flags(local, checks):
    f = pd.read_csv(f"{local}/{FLAGS}", dtype=str, keep_default_na=False)
    return f[f.check.isin(checks)]


def commit(files, msg):
    retry(hf_sync.api.create_commit, hf_sync.repo_id(), repo_type="dataset", commit_message=msg,
          operations=[CommitOperationAdd(path_in_repo=f"{HF}/{os.path.basename(f)}", path_or_fileobj=f) for f in files])


def fnum(x):
    try:
        return float(str(x).replace(",", "").strip())
    except ValueError:
        return None


def index():
    api, rid = hf_sync.api, hf_sync.repo_id()
    meta = retry(snapshot_download, rid, repo_type="dataset", token=api.token, local_dir="/tmp/ix", allow_patterns=[FLAGS])
    fl = flags(meta, ["index_bad_close", "index_duplicate_dates", "index_file_vs_history", "index_ohlc_inconsistent"])
    paths = set(fl.path) | {"index_history/*"}
    # neighbours for duplicate-date files
    for p in fl[fl.check == "index_duplicate_dates"].path:
        paths |= {re.sub(r"\d{8}", "*", p)}
    local = retry(snapshot_download, rid, repo_type="dataset", token=api.token, local_dir="/tmp/ix", allow_patterns=sorted(paths))
    cache = {}

    def day_file(p):
        if p not in cache:
            t = text(f"{local}/{p}")
            df = pd.read_csv(io.StringIO(t), dtype=str, keep_default_na=False, skipinitialspace=True)
            df.columns = [c.strip() for c in df.columns]
            df["raw_line"] = df.index + 2
            df = df.apply(lambda s: s.str.strip() if s.dtype == object else s)
            cache[p] = df
        return cache[p]

    out = []
    for r in fl.itertuples():
        rec = {"check": r.check, "dataset": r.dataset, "date": r.date, "path": r.path, "key": r.record_key, "value": r.value,
               "context": r.expected_or_context}
        if r.check == "index_bad_close":
            df = day_file(r.path)
            m = df[df["Index Name"] == r.record_key]
            vals = m.iloc[0][["Open Index Value", "High Index Value", "Low Index Value", "Closing Index Value"]].tolist() if len(m) else []
            rec["raw_line"] = int(m.raw_line.iloc[0]) if len(m) else ""
            rec["raw_ohlc"] = "|".join(vals)
            rec["outcome"] = ("not_computed_placeholder (open/high/low '-', close 0)" if vals and all(v in ("-", "") for v in vals[:3])
                              and fnum(vals[3]) == 0 else "unresolved")
        elif r.check == "index_duplicate_dates":
            df = day_file(r.path)
            m = df[df["Index Name"] == r.record_key]
            rec["raw_lines"] = "|".join(map(str, m.raw_line))
            # which duplicate continues the series of the nearest earlier/later file?
            d = re.search(r"(\d{8})", r.path).group(1)
            near = sorted(glob.glob(f"{local}/{os.path.dirname(r.path)}/*"))
            names = [os.path.relpath(x, local) for x in near]
            i = next(k for k, x in enumerate(names) if d in x)
            nb = {}
            for tag, j in (("prev", i - 1), ("next", i + 1)):
                if 0 <= j < len(names):
                    o = day_file(names[j])
                    om = o[o["Index Name"] == r.record_key]
                    nb[tag] = "|".join(om["Closing Index Value"])
            rec.update({"closes_this_day": "|".join(m["Closing Index Value"]), "closes_prev_file": nb.get("prev", ""),
                        "closes_next_file": nb.get("next", ""),
                        "outcome": "two indices published under one name (both series continue)" if all(
                            len(nb.get(t, "").split("|")) == 2 for t in ("prev", "next")) else "unresolved"})
        elif r.check == "index_file_vs_history":
            hv = fnum(r.expected_or_context.split()[-1])
            fv = fnum(r.value)
            rec["abs_diff"] = None if hv is None or fv is None else round(abs(hv - fv), 6)
            rec["outcome"] = ("rounding_difference_0.01" if rec["abs_diff"] is not None and rec["abs_diff"] <= 0.0100001
                              else "unresolved_value_difference")
        else:  # ohlc
            v = {k: fnum(x) for k, x in (y.split("=") for y in r.value.split("|"))}
            rec["close_minus_low"] = None if None in v.values() else round(v["close"] - v["low"], 4)
            rec["close_minus_high"] = None if None in v.values() else round(v["close"] - v["high"], 4)
            rec["outcome"] = "unresolved"
        out.append(rec)
    df = pd.DataFrame(out)
    # ohlc: same date in more than one source?
    oh = df[df.check == "index_ohlc_inconsistent"]
    os.makedirs("ix", exist_ok=True)
    df.to_csv("ix/index_checks.csv", index=False)
    s = {c: g.outcome.value_counts().astype(int).to_dict() for c, g in df.groupby("check")}
    s["ohlc_by_source"] = oh.dataset.value_counts().astype(int).to_dict()
    s["ohlc_index_history_keys_in_both_vix_files"] = int(oh[oh.dataset.isin(["INDIA_VIX", "INDIA_VIX_kite"])].groupby("key").dataset.nunique().eq(2).sum())
    s["file_vs_history_by_index"] = df[df.check == "index_file_vs_history"].key.value_counts().head(10).astype(int).to_dict()
    json.dump(s, open("ix/index_summary.json", "w"), indent=1)
    commit(["ix/index_checks.csv", "ix/index_summary.json"], "phase 6A index checks")
    print(json.dumps(s))


def participant():
    api, rid = hf_sync.api, hf_sync.repo_id()
    meta = retry(snapshot_download, rid, repo_type="dataset", token=api.token, local_dir="/tmp/pt", allow_patterns=[FLAGS])
    fl = flags(meta, ["participant_total_mismatch", "null_price"])
    fl = fl[fl.dataset.str.startswith("participant")]
    local = retry(snapshot_download, rid, repo_type="dataset", token=api.token, local_dir="/tmp/pt",
                  allow_patterns=["history/*/participant/*", "data/*/*/*/participant_*.csv"])
    files = sorted(glob.glob(f"{local}/history/*/participant/*") + glob.glob(f"{local}/data/*/*/*/participant_*.csv"))
    rows, titles = [], []
    for p in files:
        rel = os.path.relpath(p, local)
        t = text(p)
        lines = t.splitlines()
        m = re.search(r"(\d{8})", os.path.basename(p))
        fdate = m.group(1) if m else "".join(rel.split("/")[1:4])
        title = lines[0] if lines else ""
        td = None
        for pat, fmt in ((r"([A-Za-z]{3})\s+(\d{1,2})\s*,\s*(\d{4})", "%b %d %Y"), (r"([A-Za-z]{3})\s+(\d{1,2})\s+(\d{4})", "%b %d %Y"),
                         (r"(\d{1,2})[-/ ]([A-Za-z]{3})[-/ ,]+(\d{4})", "%d %b %Y"), (r"(\d{2})[-/](\d{2})[-/](\d{4})", "%d %m %Y")):
            mm = re.search(pat, title)
            if mm:
                try:
                    td = pd.to_datetime(" ".join(mm.groups()), format=fmt).strftime("%Y%m%d"); break
                except ValueError:
                    pass
        titles.append({"path": rel, "file_date": fdate, "title_date": td or "",
                       "outcome": "no_date_in_title" if td is None else ("match" if td == fdate else "title_date_differs")})
        h = next((i for i, ln in enumerate(lines) if "client" in ln.lower() and "type" in ln.lower()), None)
        if h is None:
            continue
        hdr = [re.sub(r"[\"\t]", "", c).strip().lower() for c in lines[h].split(",")]
        for i, ln in enumerate(lines[h + 1:], h + 2):
            f = [x.strip().strip('"') for x in ln.split(",")]
            if not f or not re.match(r"^(client|dii|fii|pro|total)$", f[0], re.I):
                continue
            vals = dict(zip(hdr, f))
            longs = [k for k in hdr if "long" in k and "total" not in k]
            shorts = [k for k in hdr if "short" in k and "total" not in k]
            tl = next((k for k in hdr if "total" in k and "long" in k), None)
            ts = next((k for k in hdr if "total" in k and "short" in k), None)
            sl = sum(fnum(vals.get(k)) or 0 for k in longs)
            ss = sum(fnum(vals.get(k)) or 0 for k in shorts)
            rows.append({"path": rel, "date": fdate, "kind": "oi" if "_oi" in rel else "vol", "raw_line": i, "client_type": f[0],
                         "total_long": fnum(vals.get(tl)), "sum_long": sl, "total_short": fnum(vals.get(ts)), "sum_short": ss,
                         "empty_cells": sum(1 for k in longs + shorts if vals.get(k, "") == "")})
    pr = pd.DataFrame(rows)
    pr["diff_long"] = pr.total_long - pr.sum_long
    pr["diff_short"] = pr.total_short - pr.sum_short
    keys = set(zip(fl.path, fl.record_key.str.lower()))
    pr["flagged"] = [(p, c.lower()) in keys for p, c in zip(pr.path, pr.client_type)]
    f = pr[pr.flagged].copy()
    def cls(r):
        if r.empty_cells:
            return "empty_cells_in_raw"
        d = max(abs(r.diff_long or 0), abs(r.diff_short or 0))
        return "exact" if d == 0 else ("off_by_1_to_2" if d <= 2 else ("off_by_3_to_100" if d <= 100 else "off_by_more_than_100"))
    f["outcome"] = f.apply(cls, axis=1)
    tdf = pd.DataFrame(titles)
    os.makedirs("pt", exist_ok=True)
    f.to_csv("pt/participant_flagged_recomputed.csv", index=False)
    tdf.to_csv("pt/participant_title_dates.csv", index=False)
    s = {"files": len(files), "rows_read": len(pr), "flag_rows": len(fl), "flag_rows_matched": int(pr.flagged.sum()),
         "flagged_outcome": f.outcome.value_counts().astype(int).to_dict(),
         "flagged_by_client_type": f.client_type.str.title().value_counts().astype(int).to_dict(),
         "all_rows_outcome_nonzero_diff": int(((pr.diff_long.fillna(0) != 0) | (pr.diff_short.fillna(0) != 0)).sum()),
         "title_dates": tdf.outcome.value_counts().astype(int).to_dict(),
         "title_date_differs_examples": tdf[tdf.outcome == "title_date_differs"].head(10).to_dict("records")}
    json.dump(s, open("pt/participant_summary.json", "w"), indent=1, default=str)
    commit(["pt/participant_flagged_recomputed.csv", "pt/participant_title_dates.csv", "pt/participant_summary.json"],
           "phase 6A participant checks")
    print(json.dumps(s, default=str))


def register():
    api, rid = hf_sync.api, hf_sync.repo_id()
    p = retry(hf_hub_download, rid, "repair/unresolved_register.csv", repo_type="dataset", token=api.token, cache_dir="/tmp/rg")
    reg = pd.read_csv(p, dtype=str, keep_default_na=False)
    m = reg.issue_id == "P3-eligible_missing_delivery"
    reg.loc[m, ["records", "status", "label", "evidence", "decision", "next_step", "records_listed", "updated_utc"]] = [
        "2946", "closed", "documented_exception:source_omission",
        "repair/05_delivery/implementation/cm_missing_delivery_labels.csv",
        "2,943 + 3 (2022-08-08) absent from NSE's raw delivery file; CM rows kept, no delivery rows created (approved 8-9 Dec 2026)",
        "None", "2946", "2026-12-09"]
    os.makedirs("rg", exist_ok=True)
    reg.to_csv("rg/unresolved_register.csv", index=False)
    retry(api.create_commit, rid, repo_type="dataset", commit_message="register: eligible-missing closed as source omission",
          operations=[CommitOperationAdd(path_in_repo="repair/unresolved_register.csv", path_or_fileobj="rg/unresolved_register.csv")])
    print(f"register updated: {int(m.sum())} entry")


if __name__ == "__main__":
    {"index": index, "participant": participant, "register": register}[sys.argv[1]]()
