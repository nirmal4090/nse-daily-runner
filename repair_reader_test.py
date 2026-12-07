"""Phase 3A regression test: old CSV reader vs keep_default_na=False reader, cell by cell, on every raw CM file.

  python repair_reader_test.py unit          synthetic values (NA, EQ, empty, -, null, ...)
  python repair_reader_test.py year 2020     every raw cm_bhav file of the year
  python repair_reader_test.py summary       combine the year results on HF

Read-only on the raw files. Results go to repair/03_cm/reader_tests/ in the dataset; logs print counts only.
"""
import hashlib, io, json, os, sys, time, glob
import pandas as pd
import hf_sync
import unified

OUT = "reader_tests"
HF_DIR = "repair/03_cm/reader_tests"


def old_reader(text):
    return pd.read_csv(io.StringIO(text), dtype=str, skipinitialspace=True)


def new_reader(text):
    return pd.read_csv(io.StringIO(text), dtype=str, skipinitialspace=True, keep_default_na=False, na_values=[""])


def unit():
    vals = ["NA", "EQ", "", "-", "null", "NULL", "N/A", "nan", "NaN", "#N/A", "None", "n/a", " NA"]
    text = "SYMBOL,SERIES,OPEN\n" + "".join(f"S{i},{v},1\n" for i, v in enumerate(vals))
    o, n = old_reader(text), new_reader(text)
    rows = []
    for i, v in enumerate(vals):
        ov, nv = o.SERIES[i], n.SERIES[i]
        expect_missing = v.strip() == ""
        ok = (pd.isna(nv) if expect_missing else nv == v.strip())
        rows.append({"raw_value": repr(v), "old_reader": "<missing>" if pd.isna(ov) else ov,
                     "new_reader": "<missing>" if pd.isna(nv) else nv,
                     "expected": "<missing>" if expect_missing else v.strip(), "pass": bool(ok)})
    df = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(f"{OUT}/unit_test.csv", index=False)
    upload(f"{OUT}/unit_test.csv", "unit_test.csv")
    print(f"unit: {int(df['pass'].sum())}/{len(df)} pass")
    if not df["pass"].all():
        sys.exit(1)


def upload(local, name):
    hf_sync.api.upload_file(path_or_fileobj=local, path_in_repo=f"{HF_DIR}/{name}", repo_id=hf_sync.repo_id(),
                            repo_type="dataset", commit_message=f"phase 3A reader test {name}")


def year(y):
    from huggingface_hub import snapshot_download
    rid = hf_sync.repo_id()
    pats = [f"history/{y}/cm_bhav/*", f"data/{y}/*/*/cm_bhav.csv.gz"]
    for i in range(6):
        try:
            local = snapshot_download(rid, repo_type="dataset", token=hf_sync.api.token, local_dir=f"/tmp/rt{y}",
                                      allow_patterns=pats)
            break
        except Exception as e:
            if "429" not in str(e) or i == 5:
                raise
            time.sleep(90 * (i + 1))
    jobs = unified.jobs_for("cm", local, y)
    changed, files, other = [], [], 0
    for ymd, p, _ in jobs:
        b = open(p, "rb").read()
        text = unified.raw(p)
        o, n = old_reader(text), new_reader(text)
        o.columns = n.columns = [c.strip() for c in n.columns]
        same_shape = o.shape == n.shape
        diff_cells = 0
        if same_shape:
            om, nm = o.isna(), n.isna()
            became = ~nm & om                      # missing before, value now
            other_diff = (~om & ~nm & (o != n)) | ((om ^ nm) & ~became)
            other += int(other_diff.values.sum())
            sym = "TckrSymb" if "TckrSymb" in n.columns else "SYMBOL"
            for c in n.columns:
                for r in n.index[became[c]]:
                    changed.append({"date": ymd, "source_file": os.path.relpath(p, local), "row": int(r) + 2,
                                    "symbol": n.at[r, sym] if sym in n.columns else "", "column": c,
                                    "old_value": "<missing>", "new_value": n.at[r, c]})
                    diff_cells += 1
        files.append({"date": ymd, "source_file": os.path.relpath(p, local), "sha256": hashlib.sha256(b).hexdigest(),
                      "rows_old": len(o), "rows_new": len(n), "same_shape": same_shape, "cells_restored": diff_cells})
    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame(changed, columns=["date", "source_file", "row", "symbol", "column", "old_value", "new_value"]).to_csv(
        f"{OUT}/cells_{y}.csv", index=False)
    pd.DataFrame(files).to_csv(f"{OUT}/files_{y}.csv", index=False)
    json.dump({"year": y, "files": len(files), "shape_mismatch": sum(not f["same_shape"] for f in files),
               "cells_restored": len(changed), "other_differences": other,
               "by_column_value": {f"{c}|{v}": int(k) for (c, v), k in
                                   pd.DataFrame(changed).groupby(["column", "new_value"]).size().items()} if changed else {}},
              open(f"{OUT}/summary_{y}.json", "w"), indent=1)
    for n_ in (f"cells_{y}.csv", f"files_{y}.csv", f"summary_{y}.json"):
        upload(f"{OUT}/{n_}", f"years/{n_}")
    print(f"{y}: {len(files)} files, {len(changed)} cells restored, {other} other differences, "
          f"{sum(not f['same_shape'] for f in files)} shape mismatches")


def summary():
    from huggingface_hub import snapshot_download
    local = snapshot_download(hf_sync.repo_id(), repo_type="dataset", token=hf_sync.api.token, local_dir="/tmp/rts",
                              allow_patterns=[f"{HF_DIR}/years/summary_*.json"])
    tot = {"files": 0, "cells_restored": 0, "other_differences": 0, "shape_mismatch": 0, "by_column_value": {}}
    years = []
    for f in sorted(glob.glob(f"{local}/{HF_DIR}/years/summary_*.json")):
        s = json.load(open(f)); years.append(s["year"])
        for k in ("files", "cells_restored", "other_differences", "shape_mismatch"):
            tot[k] += s[k]
        for k, v in s["by_column_value"].items():
            tot["by_column_value"][k] = tot["by_column_value"].get(k, 0) + v
    tot["years"] = years
    os.makedirs(OUT, exist_ok=True)
    json.dump(tot, open(f"{OUT}/summary_all.json", "w"), indent=1)
    upload(f"{OUT}/summary_all.json", "summary_all.json")
    print(f"all: {len(years)} years, {tot['files']} files, {tot['cells_restored']} cells restored, "
          f"{tot['other_differences']} other differences, {tot['shape_mismatch']} shape mismatches")


if __name__ == "__main__":
    {"unit": unit, "year": lambda: year(int(sys.argv[2])), "summary": summary}[sys.argv[1]]()
