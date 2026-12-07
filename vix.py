#!/usr/bin/env python3
"""One India VIX series, 2009 to the newest day: the Kite history (seed) plus NSE's daily index files.
Writes views/INDIA_VIX.csv (date, open, high, low, close, source) and uploads it to index_history/INDIA_VIX.csv."""
import csv
import gzip
import io
import os
import re
import sys
from datetime import datetime

from huggingface_hub import hf_hub_download

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hf_sync  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
rid = hf_sync.repo_id()
get = lambda p: hf_hub_download(rid, p, repo_type="dataset", token=hf_sync.api.token)
files = hf_sync.api.list_repo_files(rid, repo_type="dataset")
rows = {}
seed = os.path.join(ROOT, "seed", "INDIA_VIX_kite.csv")
if not os.path.exists(seed):   # kept on the private HF dataset, not in this public repo
    from huggingface_hub import hf_hub_download as _dl
    import hf_sync as _h
    seed = _dl(_h.repo_id(), "index_history/INDIA_VIX_kite.csv", repo_type="dataset", token=_h.api.token)
for r in csv.DictReader(open(seed)):
    rows[r["date"]] = {k: r[k] for k in ("date", "open", "high", "low", "close")} | {"source": "kite"}
last_kite = max(rows)


def nse_rows(text):
    for r in csv.DictReader(io.StringIO(text)):
        if r.get("Index Name", "").strip().lower() == "india vix":
            d = datetime.strptime(r["Index Date"].strip(), "%d-%m-%Y").date().isoformat()
            yield d, {"date": d, "open": r["Open Index Value"], "high": r["High Index Value"],
                      "low": r["Low Index Value"], "close": r["Closing Index Value"], "source": "nse_daily"}


cands = []
for f in files:
    m = re.search(r"history/\d{4}/indices/indices_(\d{8})\.csv\.gz$", f) or re.search(r"data/(\d{4})/(\d{2})/(\d{2})/indices\.csv$", f)
    if m:
        d = "".join(m.groups())
        d = f"{d[:4]}-{d[4:6]}-{d[6:]}"
        if d > last_kite:
            cands.append(f)
for f in cands:
    p = get(f)
    text = gzip.open(p, "rt").read() if f.endswith(".gz") else open(p).read()
    for d, r in nse_rows(text):
        rows.setdefault(d, r)
os.makedirs(os.path.join(ROOT, "views"), exist_ok=True)
out = os.path.join(ROOT, "views", "INDIA_VIX.csv")
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["date", "open", "high", "low", "close", "source"])
    w.writeheader()
    for d in sorted(rows):
        w.writerow(rows[d])
hf_sync.api.upload_file(path_or_fileobj=out, path_in_repo="index_history/INDIA_VIX.csv", repo_id=rid,
                        repo_type="dataset", commit_message="India VIX combined series")
print(f"INDIA VIX: {len(rows)} days {min(rows)} to {max(rows)} ({len(cands)} NSE files after {last_kite})")
