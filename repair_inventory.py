"""Phase 1 of the repair roadmap: inventory every original file, pinned to one dataset revision.

Hugging Face keeps every revision, so the originals are already immutable at that commit; this records
path, size, SHA-256 and the revision so any file can be checked after repairs. Writes repair/01_inventory/
in the dataset. Prints counts only.
"""
import csv, hashlib, os, sys, time
from huggingface_hub import hf_hub_download
import hf_sync

ROOTS = ("history/", "history_raw/", "data/", "index_history/", "mac/", "fpi/", "moneycontrol/", "rates/", "inputs/")


def main():
    api, rid = hf_sync.api, hf_sync.repo_id()
    rev = api.dataset_info(rid).sha
    rows, fetched = [], 0
    for e in api.list_repo_tree(rid, repo_type="dataset", recursive=True, expand=True, revision=rev):
        if not hasattr(e, "size") or not e.path.startswith(ROOTS):
            continue
        sha = e.lfs.sha256 if getattr(e, "lfs", None) else None
        if sha is None:
            p = hf_hub_download(rid, e.path, repo_type="dataset", revision=rev, token=api.token, cache_dir="/tmp/inv")
            sha = hashlib.sha256(open(p, "rb").read()).hexdigest()
            os.remove(p); fetched += 1
        parts = e.path.split("/")
        rows.append({"path": e.path, "area": parts[0], "bytes": e.size, "sha256": sha, "git_blob_id": e.blob_id,
                     "revision": rev, "last_commit": getattr(e.last_commit, "oid", "") if e.last_commit else ""})
    os.makedirs("inv", exist_ok=True)
    with open("inv/manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    by = {}
    for r in rows:
        a = by.setdefault(r["area"], [0, 0]); a[0] += 1; a[1] += r["bytes"]
    with open("inv/README.md", "w") as f:
        f.write(f"# Original file inventory\n\nRevision `{rev}` ({time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}).\n"
                f"Any original can be re-read exactly with `revision='{rev}'`. Check a file by comparing its SHA-256.\n\n"
                "| Area | Files | Bytes |\n|---|---|---|\n" + "".join(f"| {k} | {v[0]:,} | {v[1]:,} |\n" for k, v in sorted(by.items())))
    api.upload_folder(repo_id=rid, repo_type="dataset", folder_path="inv", path_in_repo="repair/01_inventory",
                      commit_message="repair: original file inventory")
    print(f"inventory: {len(rows)} files, {fetched} hashed by download, revision {rev[:10]}")


if __name__ == "__main__":
    main()
