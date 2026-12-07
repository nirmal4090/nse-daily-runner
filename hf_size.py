"""Read-only: size of the HF dataset by top-level folder, plus the newest commit."""
import collections, os
import hf_sync
rid = hf_sync.repo_id()
tot = collections.Counter(); n = collections.Counter(); lfs = 0
for f in hf_sync.api.list_repo_tree(rid, repo_type="dataset", recursive=True, expand=False):
    if getattr(f, "size", None) is None:
        continue
    top = f.path.split("/")[0] if "/" in f.path else "(root)"
    tot[top] += f.size; n[top] += 1
    lfs += f.size if getattr(f, "lfs", None) else 0
for k, v in sorted(tot.items(), key=lambda x: -x[1]):
    print(f"{k:28s} {v/1e9:8.3f} GB  {n[k]:7d} files")
print(f"TOTAL {sum(tot.values())/1e9:.3f} GB, {sum(n.values())} files, LFS {lfs/1e9:.3f} GB")
c = hf_sync.api.list_repo_commits(rid, repo_type="dataset")
print("commits:", len(c), "latest:", c[0].created_at, c[0].title)
