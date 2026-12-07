"""Preserve the 2026-12-08 bulk/block deal files saved by the post-midnight test run, before any overwrite.

Copies them (byte for byte) to repair/07_critical/2026-12-08_testrun/ with a log of SHA-256, source revision and reason.
The originals stay where they are. Prints counts only.
"""
import csv, hashlib, os, time
from huggingface_hub import hf_hub_download, CommitOperationAdd
import hf_sync

FILES = ["data/2026/12/08/bulk_deals.csv", "data/2026/12/08/block_deals.csv"]
DEST = "repair/07_critical/2026-12-08_testrun"


def main():
    api, rid = hf_sync.api, hf_sync.repo_id()
    rev = api.dataset_info(rid).sha
    ops, log = [], []
    for f in FILES:
        p = hf_hub_download(rid, f, repo_type="dataset", revision=rev, token=api.token)
        b = open(p, "rb").read()
        prev = hf_hub_download(rid, f.replace("/08/", "/07/"), repo_type="dataset", revision=rev, token=api.token)
        ops.append(CommitOperationAdd(path_in_repo=f"{DEST}/{os.path.basename(f)}", path_or_fileobj=b))
        log.append({"original_path": f, "sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b), "revision": rev,
                    "identical_to_2026-12-07": open(prev, "rb").read() == b,
                    "reason": "saved by a manual test run at 00:06 IST on 8 Dec: NSE's latest list (7 Dec) stored under 8 Dec",
                    "action": "preserved copy; original left in place until the real 8 Dec list is verified",
                    "preserved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    os.makedirs("pr", exist_ok=True)
    with open("pr/log.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(log[0])); w.writeheader(); w.writerows(log)
    ops.append(CommitOperationAdd(path_in_repo=f"{DEST}/log.csv", path_or_fileobj="pr/log.csv"))
    api.create_commit(rid, repo_type="dataset", operations=ops, commit_message="repair: preserve 2026-12-08 test-run files")
    print(f"preserved {len(FILES)} files, identical to 7 Dec: {sum(r['identical_to_2026-12-07'] for r in log)}")


if __name__ == "__main__":
    main()
