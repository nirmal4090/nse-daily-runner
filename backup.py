#!/usr/bin/env python3
"""Copy the whole HF dataset to a second private HF dataset, then check every file matches.

  python backup.py run      # download nse-daily, upload to nse-daily-backup (only changed files are sent), verify
  python backup.py verify   # compare file lists and hashes only

Files deleted from the main dataset are kept in the backup (a backup should not lose data because the source did).
BACKUP_MANIFEST.json in the backup records the source commit, time and counts.
"""
import json, os, shutil, sys
from datetime import datetime, timezone

from huggingface_hub import snapshot_download

import hf_sync

api = hf_sync.api
SRC = hf_sync.repo_id()
DST = os.environ.get("BACKUP_REPO") or SRC + "-backup"
TMP = "backup_tmp"


def tree(rid):
    out = {}
    for f in api.list_repo_tree(rid, repo_type="dataset", recursive=True, expand=False):
        if getattr(f, "size", None) is None:
            continue
        lfs = getattr(f, "lfs", None)
        out[f.path] = (f.size, (lfs.sha256 if lfs else None) or getattr(f, "blob_id", None))
    return out


def verify():
    s, d = tree(SRC), tree(DST)
    missing = [p for p in s if p not in d]
    differ = [p for p in s if p in d and s[p] != d[p] and p != "README.md"]
    only_backup = [p for p in d if p not in s and p != "BACKUP_MANIFEST.json"]
    print(f"source {len(s):,} files {sum(v[0] for v in s.values())/1e9:.3f} GB; backup {len(d):,} files")
    print(f"missing in backup: {len(missing)}; different: {len(differ)}; kept in backup only (deleted at source): {len(only_backup)}")
    for p in (missing + differ)[:20]:
        print("  ", p)
    return not missing and not differ, len(s)


def run():
    api.create_repo(DST, repo_type="dataset", private=True, exist_ok=True)
    info = api.repo_info(SRC, repo_type="dataset")
    if not api.repo_info(DST, repo_type="dataset").private:
        sys.exit("backup repo is not private; stopping")
    shutil.rmtree(TMP, ignore_errors=True)
    path = snapshot_download(SRC, repo_type="dataset", revision=info.sha, local_dir=TMP, token=api.token, max_workers=8)
    shutil.rmtree(os.path.join(path, ".cache"), ignore_errors=True)
    from huggingface_hub import CommitOperationAdd
    s, d = tree(SRC), tree(DST)
    todo = [p for p in s if d.get(p) != s[p]]          # new or changed files only
    print(f"{len(todo):,} files to send of {len(s):,}")
    for i in range(0, len(todo), 1000):
        batch = todo[i:i + 1000]
        api.create_commit(repo_id=DST, repo_type="dataset", commit_message=f"backup batch {i // 1000 + 1}",
                          operations=[CommitOperationAdd(path_in_repo=p, path_or_fileobj=os.path.join(path, p)) for p in batch])
        print(f"  sent {i + len(batch):,}")
    ok, n = verify()
    man = {"source": SRC, "source_commit": info.sha, "backed_up_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "files": n, "verified": ok}
    api.upload_file(path_or_fileobj=json.dumps(man, indent=1).encode(), path_in_repo="BACKUP_MANIFEST.json", repo_id=DST,
                    repo_type="dataset", commit_message=f"backup of {info.sha[:8]}")
    print(json.dumps(man))
    shutil.rmtree(TMP, ignore_errors=True)
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    {"run": run, "verify": lambda: sys.exit(0 if verify()[0] else 1)}[sys.argv[1]]()
