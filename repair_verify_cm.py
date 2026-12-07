"""Phase 3A verification after the cm_unified rebuild (read-only).

For every year: rows and series=="NA" rows before (pinned inventory revision) and after (main), SHA-256 of the new
parquet, and the correction-log row count. Writes repair/03_cm/verification/ in the dataset; prints totals only.
"""
import hashlib, json, os, sys
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
import hf_sync

BEFORE = "d5c22031a140edb14213af717228d7d30f60fd6c"


def get(path, rev):
    try:
        return hf_hub_download(hf_sync.repo_id(), path, repo_type="dataset", revision=rev, token=hf_sync.api.token,
                               cache_dir="/tmp/v")
    except Exception:
        return None


def main():
    rid, rows = hf_sync.repo_id(), []
    for y in range(2000, 2027):
        b, a = get(f"cm_unified/cm_{y}.parquet", BEFORE), get(f"cm_unified/cm_{y}.parquet", "main")
        log = get(f"repair/03_output/correction_log/cm_series_NA_{y}.csv", "main")
        tb = pq.read_table(b, columns=["series"]).to_pandas() if b else None
        ta = pq.read_table(a, columns=["series"]).to_pandas() if a else None
        rows.append({"year": y,
                     "rows_before": len(tb) if tb is not None else None, "rows_after": len(ta) if ta is not None else None,
                     "series_missing_before": int(tb.series.isna().sum()) if tb is not None else None,
                     "series_missing_after": int(ta.series.isna().sum()) if ta is not None else None,
                     "series_NA_before": int((tb.series == "NA").sum()) if tb is not None else None,
                     "series_NA_after": int((ta.series == "NA").sum()) if ta is not None else None,
                     "correction_log_rows": len(pd.read_csv(log)) if log else 0,
                     "sha256_before": hashlib.sha256(open(b, "rb").read()).hexdigest() if b else "",
                     "sha256_after": hashlib.sha256(open(a, "rb").read()).hexdigest() if a else ""})
    df = pd.DataFrame(rows)
    tot = {k: int(df[k].fillna(0).sum()) for k in ["rows_before", "rows_after", "series_missing_before",
                                                   "series_missing_after", "series_NA_before", "series_NA_after",
                                                   "correction_log_rows"]}
    tot["rows_unchanged_every_year"] = bool((df.rows_before == df.rows_after).all())
    tot["files_changed"] = int((df.sha256_before != df.sha256_after).sum())
    os.makedirs("ver", exist_ok=True)
    df.to_csv("ver/cm_before_after.csv", index=False)
    json.dump(tot, open("ver/summary.json", "w"), indent=1)
    hf_sync.api.upload_folder(repo_id=rid, repo_type="dataset", folder_path="ver", path_in_repo="repair/03_cm/verification",
                              commit_message="phase 3A verification")
    print(json.dumps(tot))


if __name__ == "__main__":
    main()
