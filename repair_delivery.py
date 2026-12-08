"""Phase 5.1 / 5.2: delivery reader regression test and early-2002 format diagnosis (read-only).

  python repair_delivery.py year 2021   every raw delivery file of the year: old vs new reader, cell by cell,
                                        plus the MTO line formats found and what the reader returns
  python repair_delivery.py summary     combine years
Raw files and delivery_unified are not changed. Outputs: repair/05_delivery/reader_tests/ (one commit per job).
Logs print counts only.
"""
import glob, hashlib, io, json, os, sys
from collections import Counter
import pandas as pd
from huggingface_hub import snapshot_download, CommitOperationAdd
import hf_sync
import unified
from repair_fo import retry

HF = "repair/05_delivery/reader_tests"


def old_csv(text):
    return pd.read_csv(io.StringIO(text), dtype=str, skipinitialspace=True)


def rows_with(reader, text):
    keep = unified.csv
    unified.csv = reader
    try:
        return unified.delivery_rows(text)
    finally:
        unified.csv = keep


def mto_shapes(text):
    """Counts of record-type-20 lines by field count, and the 4-field lines (symbol, series, one quantity)."""
    shapes, four = Counter(), []
    for i, ln in enumerate(text.splitlines(), 1):
        f = [x.strip() for x in ln.split(",")]
        if f and f[0] == "20":
            shapes[len(f)] += 1
            if len(f) == 4:
                four.append((i, f[1], f[2], f[3]))
    return shapes, four


def year(y):
    api, rid = hf_sync.api, hf_sync.repo_id()
    local = retry(snapshot_download, rid, repo_type="dataset", token=api.token, local_dir=f"/tmp/d{y}",
                  allow_patterns=[f"history/{y}/delivery/*", f"data/{y}/*/*/delivery.csv.gz", f"cm_unified/cm_{y}.parquet",
                                  f"delivery_unified/delivery_{y}.parquet"])
    cmp = f"{local}/cm_unified/cm_{y}.parquet"
    cm = pd.read_parquet(cmp, columns=["date", "symbol", "series", "volume"]) if os.path.exists(cmp) else None
    if cm is not None:
        cm["date"] = cm.date.astype(str)
    dup = f"{local}/delivery_unified/delivery_{y}.parquet"
    du = pd.read_parquet(dup, columns=["date"]).date.astype(str).value_counts() if os.path.exists(dup) else pd.Series(dtype=int)
    files, cells, four_rows = [], [], []
    other = 0
    for ymd, p, _ in unified.jobs_for("delivery", local, y):
        d = f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:]}"
        b = open(p, "rb").read()
        text = unified.raw(p)
        rel = os.path.relpath(p, local)
        fmt = "sec_bhavdata_full" if text.lstrip().startswith("SYMBOL") else "mto"
        rec = {"date": d, "source_file": rel, "sha256": hashlib.sha256(b).hexdigest(), "format": fmt,
               "rows_in_delivery_unified": int(du.get(d, 0))}
        try:
            o, n = rows_with(old_csv, text), rows_with(unified.csv, text)
        except Exception as e:
            rec.update({"error": f"{type(e).__name__}"}); files.append(rec); continue
        rec.update({"rows_old_reader": len(o), "rows_new_reader": len(n), "same_shape": o.shape == n.shape})
        if o.shape == n.shape:
            om, nm = o.isna(), n.isna()
            became = om & ~nm
            od = (~om & ~nm & (o != n)) | ((om ^ nm) & ~became)
            other += int(od.values.sum())
            rec["other_differences"] = int(od.values.sum())
            for c in n.columns:
                for r in n.index[became[c]]:
                    cells.append({"date": d, "source_file": rel, "row": int(r) + 2, "symbol": n.at[r, "symbol"], "column": c,
                                  "old_value": "<missing>", "new_value": n.at[r, c]})
            rec["cells_restored"] = int(became.values.sum())
        if fmt == "mto":
            shapes, four = mto_shapes(text)
            rec["type20_lines_by_field_count"] = "|".join(f"{k}:{v}" for k, v in sorted(shapes.items()))
            rec["type20_lines_not_returned"] = sum(shapes.values()) - len(n)
            if four:
                f4 = pd.DataFrame(four, columns=["line", "symbol", "series", "quantity"])
                f4["quantity"] = pd.to_numeric(f4.quantity, errors="coerce")
                if cm is not None:
                    c = cm[cm.date == d]
                    f4 = f4.merge(c[["symbol", "series", "volume"]], on=["symbol", "series"], how="left")
                else:
                    f4["volume"] = None
                f4.insert(0, "date", d); f4.insert(1, "source_file", rel)
                four_rows.append(f4)
                rec["four_field_lines"] = len(f4)
        files.append(rec)
    os.makedirs("dr", exist_ok=True)
    fd = pd.DataFrame(files)
    fd.to_csv(f"dr/files_{y}.csv", index=False)
    pd.DataFrame(cells, columns=["date", "source_file", "row", "symbol", "column", "old_value", "new_value"]).to_csv(f"dr/cells_{y}.csv", index=False)
    f4 = pd.concat(four_rows, ignore_index=True) if four_rows else pd.DataFrame()
    s = {"year": y, "files": len(fd), "shape_mismatch": int((fd.get("same_shape") == False).sum()) if len(fd) else 0,
         "errors": int(fd.get("error", pd.Series(dtype=str)).notna().sum()), "cells_restored": len(cells),
         "other_differences": other,
         "by_column_value": {f"{c}|{v}": int(k) for (c, v), k in pd.DataFrame(cells).groupby(["column", "new_value"]).size().items()} if cells else {},
         "mto_files_with_unreturned_lines": int((fd.get("type20_lines_not_returned", pd.Series(dtype=float)).fillna(0) > 0).sum()),
         "dates_with_no_rows_in_delivery_unified": int((fd.rows_in_delivery_unified == 0).sum()) if len(fd) else 0}
    if len(f4):
        f4.to_csv(f"dr/four_field_{y}.csv", index=False)
        m = f4.dropna(subset=["volume", "quantity"])
        s["four_field"] = {"files": int(f4.source_file.nunique()), "lines": len(f4), "matched_to_cm": len(m),
                           "qty_equals_cm_volume": int((m.quantity == m.volume).sum()),
                           "qty_less_than_cm_volume": int((m.quantity < m.volume).sum()),
                           "qty_greater_than_cm_volume": int((m.quantity > m.volume).sum()),
                           "not_in_cm_that_day": int(f4.volume.isna().sum())}
    json.dump(s, open(f"dr/summary_{y}.json", "w"), indent=1)
    ops = [CommitOperationAdd(path_in_repo=f"{HF}/years/{os.path.basename(f)}", path_or_fileobj=f)
           for f in glob.glob(f"dr/*_{y}.*")]
    retry(api.create_commit, rid, repo_type="dataset", operations=ops, commit_message=f"phase 5 delivery reader test {y}")
    print(json.dumps({k: v for k, v in s.items() if k != "by_column_value"}))


def summary():
    api, rid = hf_sync.api, hf_sync.repo_id()
    local = retry(snapshot_download, rid, repo_type="dataset", token=api.token, local_dir="/tmp/ds", allow_patterns=[f"{HF}/years/*"])
    ss = [json.load(open(f)) for f in sorted(glob.glob(f"{local}/{HF}/years/summary_*.json"))]
    tot = {"years": [s["year"] for s in ss]}
    for k in ("files", "shape_mismatch", "errors", "cells_restored", "other_differences", "mto_files_with_unreturned_lines",
              "dates_with_no_rows_in_delivery_unified"):
        tot[k] = sum(s.get(k, 0) for s in ss)
    bcv = Counter()
    for s in ss:
        bcv.update(s["by_column_value"])
    tot["by_column_value"] = dict(bcv)
    tot["cells_restored_by_year"] = {s["year"]: s["cells_restored"] for s in ss if s["cells_restored"]}
    tot["four_field"] = {s["year"]: s["four_field"] for s in ss if "four_field" in s}
    os.makedirs("dsum", exist_ok=True)
    json.dump(tot, open("dsum/summary_all.json", "w"), indent=1)
    retry(api.create_commit, rid, repo_type="dataset", commit_message="phase 5 delivery reader test summary",
          operations=[CommitOperationAdd(path_in_repo=f"{HF}/summary_all.json", path_or_fileobj="dsum/summary_all.json")])
    print(json.dumps(tot))


if __name__ == "__main__":
    {"year": lambda: year(int(sys.argv[2])), "summary": summary}[sys.argv[1]]()
