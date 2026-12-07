#!/usr/bin/env python3
"""Private input files that must not live in this public repo are kept on the HF dataset under inputs/.

  python inputs.py pull            # inputs/** on HF -> ./ (e.g. rates_input/rf_auctions.csv)
  python inputs.py push <path>...  # upload local files to inputs/<path> on HF
  python inputs.py integrity-push <local_dir> <hf_dir>   # stage audit parts on HF (instead of public artifacts)
  python inputs.py integrity-pull <hf_dir> <local_dir>
"""
import os
import shutil
import sys

from huggingface_hub import snapshot_download

import hf_sync


def main():
    cmd, args = sys.argv[1], sys.argv[2:]
    rid = hf_sync.repo_id()
    if cmd == "pull":
        tmp = snapshot_download(rid, repo_type="dataset", token=hf_sync.api.token, allow_patterns=["inputs/**"],
                                local_dir="/tmp/inputs_dl")
        src = os.path.join(tmp, "inputs")
        n = 0
        for root, _, files in os.walk(src):
            for f in files:
                rel = os.path.relpath(os.path.join(root, f), src)
                os.makedirs(os.path.dirname(rel) or ".", exist_ok=True)
                shutil.copy(os.path.join(root, f), rel)
                n += 1
        print(f"pulled {n} input file(s)")
    elif cmd == "push":
        for p in args:
            hf_sync.api.upload_file(path_or_fileobj=p, path_in_repo=f"inputs/{p}", repo_id=rid, repo_type="dataset",
                                    commit_message=f"input {p}")
            print("pushed input", p)
    elif cmd == "integrity-push":
        hf_sync.api.upload_folder(repo_id=rid, repo_type="dataset", folder_path=args[0], path_in_repo=args[1],
                                  commit_message=f"integrity audit: {args[1]}")
        print("staged", args[0], "->", args[1])
    elif cmd == "integrity-pull":
        tmp = snapshot_download(rid, repo_type="dataset", token=hf_sync.api.token, allow_patterns=[f"{args[0]}/**"],
                                local_dir="/tmp/integrity_dl")
        if os.path.exists(args[1]):
            shutil.rmtree(args[1])
        shutil.copytree(os.path.join(tmp, args[0]), args[1])
        print("pulled", args[0])


if __name__ == "__main__":
    main()
