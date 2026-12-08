"""Log the replacement of the 2026-12-08 bulk/block deal test-run files (read-only on data).

Records: old test-run checksum (from the preserved copy), new file checksum, the dates written inside the new file
(NSE's own publication date), the commit and time that replaced it, and a validation result. Also saves a reader
provenance note for Phase 3A. One commit. Prints counts only.
"""
import csv, hashlib, io, os
import pandas as pd
from huggingface_hub import hf_hub_download, CommitOperationAdd
import hf_sync

DEST = "repair/07_critical/2026-12-08_testrun"


def main():
    api, rid = hf_sync.api, hf_sync.repo_id()
    log = []
    for name in ("bulk_deals.csv", "block_deals.csv"):
        path = f"data/2026/12/08/{name}"
        old = open(hf_hub_download(rid, f"{DEST}/{name}", repo_type="dataset", token=api.token), "rb").read()
        new = open(hf_hub_download(rid, path, repo_type="dataset", token=api.token), "rb").read()
        prev = open(hf_hub_download(rid, path.replace("/08/", "/07/"), repo_type="dataset", token=api.token), "rb").read()
        commits = [c for c in api.list_repo_commits(rid, repo_type="dataset")][:400]
        # last commit that changed this path: walk newest first and compare blob ids
        changed_at, changed_commit = "", ""
        cur = None
        for c in commits:
            try:
                info = api.get_paths_info(rid, [path], repo_type="dataset", revision=c.commit_id)
            except Exception:
                continue
            oid = info[0].blob_id if info else None
            if cur is None:
                cur = oid
            elif oid != cur:
                break
            changed_at, changed_commit = c.created_at.isoformat(), c.commit_id
        df = pd.read_csv(io.BytesIO(new), dtype=str)
        dcol = next((c for c in df.columns if c.strip().lower() == "date"), None)
        dates = sorted(set(df[dcol].str.strip())) if dcol and len(df) else []
        ok_date = all(pd.to_datetime(d, dayfirst=True).date().isoformat() == "2026-12-08" for d in dates) if dates else None
        log.append({"file": path, "old_testrun_sha256": hashlib.sha256(old).hexdigest(),
                    "new_sha256": hashlib.sha256(new).hexdigest(), "new_rows": len(df),
                    "dates_inside_new_file": "|".join(dates), "replaced_in_commit": changed_commit,
                    "replaced_at_utc": changed_at,
                    "new_differs_from_testrun": new != old, "new_identical_to_2026-12-07": new == prev,
                    "validation": ("pass: every row dated 08-Dec-2026" if ok_date else
                                   "empty list for 8 Dec (no deals published)" if not len(df) else "FAIL: dates do not match")})
    os.makedirs("rl", exist_ok=True)
    with open("rl/replacement_log.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(log[0])); w.writeheader(); w.writerows(log)
    with open("rl/READER_PROVENANCE.md", "w") as fh:
        fh.write("# Phase 3A reader provenance\n\nCode: github.com/nirmal4090/nse-daily-runner\n\n"
                 "- Old reader: `pd.read_csv(io.StringIO(text), dtype=str, skipinitialspace=True)` (unified.py before commit 5568ec8)\n"
                 "- New reader: same plus `keep_default_na=False, na_values=['']` (unified.py from commit 5568ec8, re-applied after the test)\n"
                 "- Regression test: repair_reader_test.py; results in repair/03_cm/reader_tests/ (unit_test.csv, years/, summary_all.json)\n"
                 "- Verification: repair_verify_cm.py; results in repair/03_cm/verification/\n")
    api.create_commit(rid, repo_type="dataset", commit_message="repair: log 2026-12-08 replacement; reader provenance",
                      operations=[CommitOperationAdd(path_in_repo=f"{DEST}/replacement_log.csv", path_or_fileobj="rl/replacement_log.csv"),
                                  CommitOperationAdd(path_in_repo="repair/03_cm/reader_tests/READER_PROVENANCE.md",
                                                     path_or_fileobj="rl/READER_PROVENANCE.md")])
    print("replacement: " + "; ".join(f"{r['file'].split('/')[-1]} rows={r['new_rows']} differs={r['new_differs_from_testrun']} {r['validation']}" for r in log))


if __name__ == "__main__":
    main()
