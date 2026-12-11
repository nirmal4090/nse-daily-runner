"""Run one task of an OLD runner commit (a git worktree) without writing to HF: create_commit is captured, not sent.
argv: worktree task scratch_dir hf_revision
pin: dataset_info() returns the locked revision (the old pin read HF head at that time).
open_items: evidence files are read at the locked revision (the old code read head; repair/ evidence is unchanged since)."""
import importlib.util, json, os, sys

wt, task, scratch, rev = sys.argv[1:5]
sys.path.insert(0, wt)
os.makedirs(scratch, exist_ok=True)
os.chdir(scratch)
import hf_sync  # the worktree's own copy

captured = []


def fake_commit(*a, **k):
    captured.append({"message": k.get("commit_message"), "paths": [o.path_in_repo for o in (k.get("operations") or [])]})


hf_sync.api.create_commit = fake_commit
if task == "pin":
    class _Info:
        sha = rev
    hf_sync.api.dataset_info = lambda *a, **k: _Info
spec = importlib.util.spec_from_file_location("repair_7_old", os.path.join(wt, "repair_7.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
if task == "open_items" and os.environ.get("DRYRUN_SELF") != "1":   # 7-1.2 open_items pins its own evidence revision
    _orig = m.hf_hub_download

    def _at_rev(*a, **k):
        k.setdefault("revision", rev)
        return _orig(*a, **k)
    m.hf_hub_download = _at_rev
getattr(m, task)()
json.dump(captured, open(os.path.join(scratch, "captured_commits.json"), "w"), indent=1)
