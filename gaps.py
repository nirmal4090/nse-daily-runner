#!/usr/bin/env python3
"""List every NO_FILE / FAILED in the history manifests (holidays excluded): writes gaps.csv and prints a summary."""
import collections
import csv
import json
import os
import sys

from huggingface_hub import hf_hub_download

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hf_sync  # noqa: E402

rid = hf_sync.repo_id()
files = hf_sync.api.list_repo_files(rid, repo_type="dataset")
rows = []
for f in sorted(x for x in files if x.startswith("history/") and x.endswith("/manifest.json")):
    man = json.load(open(hf_hub_download(rid, f, repo_type="dataset", token=hf_sync.api.token)))
    for day, st in man.items():
        if st.get("_holiday"):
            continue
        for name, status in st.items():
            if status != "OK":
                rows.append((day, name, status))
with open("gaps.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["date", "file", "status"])
    w.writerows(rows)
by = collections.defaultdict(list)
for day, name, status in rows:
    by[(name, day[:4], status)].append(day)
for (name, year, status), days in sorted(by.items()):
    print(f"GAP {name} {year} {status} {len(days)} {' '.join(days[:6])}")
