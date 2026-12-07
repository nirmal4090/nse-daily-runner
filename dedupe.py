#!/usr/bin/env python3
"""Find and remove duplicates in the Hugging Face dataset.

  python dedupe.py scan     # report: files with identical content, the same day stored twice, repeated rows
  python dedupe.py fix      # clean the bhavcopy files the audit flagged (repeated rows, joined rows)

fix keeps every original under history_raw/<same path> before replacing it, and writes dedupe/CHANGES.csv.
Cleaning works on the text lines, so the cleaned file has exactly NSE's format, minus the bad lines.
"""
import csv
import gzip
import io
import os
import sys
import zipfile
from collections import defaultdict
from datetime import date

from huggingface_hub import CommitOperationAdd, CommitOperationCopy, CommitOperationDelete, hf_hub_download
import json

import hf_sync

api = hf_sync.api
OUT = "dedupe"


def tree(rid):
    return [f for f in api.list_repo_tree(rid, repo_type="dataset", recursive=True, expand=True)
            if hasattr(f, "size")]


def scan():
    rid = hf_sync.repo_id()
    files = tree(rid)
    os.makedirs(OUT, exist_ok=True)
    rows = []
    # 1. identical content (same hash) at different paths
    by_hash = defaultdict(list)
    for f in files:
        h = (f.lfs.sha256 if getattr(f, "lfs", None) else None) or f.blob_id
        if f.size > 200 and not f.path.startswith(("history_raw/", "audit/", "latest/")):
            by_hash[h].append(f.path)
    for h, paths in by_hash.items():
        if len(paths) > 1:
            for p in sorted(paths)[1:]:
                rows.append(("identical_content", p, f"same bytes as {sorted(paths)[0]}"))
    # 2. same dataset and day in history/ and data/
    hist = {}
    for f in files:
        parts = f.path.split("/")
        if parts[0] == "history" and len(parts) == 4:
            ds, ymd = parts[3].split(".")[0].rsplit("_", 1)
            hist[(ds, ymd)] = f.path
    for f in files:
        parts = f.path.split("/")
        if parts[0] == "data" and len(parts) == 5:
            ds = parts[4].split(".")[0]
            k = (ds, "".join(parts[1:4]))
            if k in hist:
                rows.append(("same_day_twice", f.path, f"also in {hist[k]}"))
    with open(f"{OUT}/scan.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["kind", "path", "detail"])
        w.writerows(rows)
    print(f"{len(files)} files; {len(rows)} duplicates")
    for k in ("identical_content", "same_day_twice"):
        sub = [r for r in rows if r[0] == k]
        print(k, len(sub), *[f"\n  {r[1]}  ({r[2]})" for r in sub[:15]])
    api.upload_folder(repo_id=rid, repo_type="dataset", folder_path=OUT, path_in_repo="dedupe",
                      commit_message="dedupe scan")


def clean_text(body: bytes):
    """Return (cleaned bytes, repeated lines dropped, joined lines split)."""
    text = body.decode("latin-1")
    nl = "\r\n" if "\r\n" in text else "\n"
    lines = text.splitlines()
    head = lines[0].split(",")
    n = len(head)
    w = n - 1 if head[-1].strip() == "" else n
    out, seen, dropped, split = [lines[0]], set(), 0, 0
    for ln in lines[1:]:
        if not ln.strip():
            continue
        f = ln.split(",")
        pieces = [ln]
        if len(f) > n:
            split += 1
            pieces = []
            for i in range(0, len(f), w):
                part = f[i:i + w]
                if any(x.strip() for x in part):
                    pieces.append(",".join(part) + ("," if w == n - 1 else ""))
        for p in pieces:
            key = p.rstrip(",").strip()
            if key in seen:
                dropped += 1
                continue
            seen.add(key)
            out.append(p)
    return (nl.join(out) + nl).encode("latin-1"), dropped, split


def fix():
    rid = hf_sync.repo_id()
    issues = list(csv.DictReader(open(hf_hub_download(rid, "audit/integrity_issues.csv", repo_type="dataset",
                                                      token=api.token))))
    targets = sorted({(r["date"], r["dataset"]) for r in issues
                      if r["issue"] in ("duplicate_rows_identical", "malformed_rows_repaired")})
    paths = {f.path for f in tree(rid) if f.path.startswith("history/")}
    ops, changes = [], []
    for day, ds in targets:
        ymd = day.replace("-", "")
        cands = [p for p in paths if p.startswith(f"history/{day[:4]}/{ds}/") and f"_{ymd}." in p]
        if not cands:
            print("not found", day, ds)
            continue
        p = cands[0]
        if f"history_raw/{p}" in paths:
            print("already cleaned", p)
            continue
        local = hf_hub_download(rid, p, repo_type="dataset", token=api.token)
        if p.endswith(".zip"):
            with zipfile.ZipFile(local) as z:
                inner = z.namelist()[0]
                body = z.read(inner)
        else:
            inner, body = None, gzip.open(local).read() if p.endswith(".gz") else open(local, "rb").read()
        new, dropped, split = clean_text(body)
        before = len(body.splitlines()) - 1
        after = len(new.splitlines()) - 1
        buf = io.BytesIO()
        if inner:
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
                z.writestr(inner, new)
        elif p.endswith(".gz"):
            with gzip.GzipFile(fileobj=buf, mode="wb", compresslevel=9) as g:
                g.write(new)
        else:
            buf.write(new)
        ops.append(CommitOperationCopy(src_path_in_repo=p, path_in_repo=f"history_raw/{p}"))
        ops.append(CommitOperationAdd(path_in_repo=p, path_or_fileobj=buf.getvalue()))
        changes.append((day, ds, p, before, after, dropped, split, f"history_raw/{p}"))
        print(f"{p}: {before} -> {after} rows ({dropped} repeated dropped, {split} joined lines split)")
    # Same day in history/ and data/: keep the daily copy (data/), delete the history copy, mark the manifest
    files = tree(rid)
    data_days = {"".join(f.path.split("/")[1:4]) for f in files
                 if f.path.startswith("data/") and f.path.endswith("/status.json")}
    manifests = {}
    for f in files:
        parts = f.path.split("/")
        if parts[0] == "history" and len(parts) == 4:
            ymd = parts[3].split(".")[0].rsplit("_", 1)[1]
            if ymd in data_days:
                y = parts[1]
                if y not in manifests:
                    manifests[y] = json.load(open(hf_hub_download(rid, f"history/{y}/manifest.json",
                                                                   repo_type="dataset", token=api.token)))
                day = f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:]}"
                manifests[y][day] = {"_in_data": True}
                ops.append(CommitOperationDelete(path_in_repo=f.path))
                changes.append((day, parts[2], f.path, "", "", "", "", f"deleted; same day kept in data/{ymd[:4]}/{ymd[4:6]}/{ymd[6:]}/"))
                print("delete duplicate", f.path)
    for y, man in manifests.items():
        ops.append(CommitOperationAdd(path_in_repo=f"history/{y}/manifest.json",
                                      path_or_fileobj=json.dumps(man, indent=0, sort_keys=True).encode()))
    if not ops:
        print("nothing to do")
        return
    os.makedirs(OUT, exist_ok=True)
    cpath = f"{OUT}/CHANGES.csv"
    with open(cpath, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["date", "dataset", "path", "rows_before", "rows_after", "repeated_rows_dropped",
                    "joined_lines_split", "original_kept_at_or_note"])
        w.writerows(changes)
    ops.append(CommitOperationAdd(path_in_repo="dedupe/CHANGES.csv", path_or_fileobj=cpath))
    api.create_commit(rid, repo_type="dataset", operations=ops,
                      commit_message=f"Clean {len(changes)} bhavcopy files: drop repeated rows, split joined rows "
                                     f"(originals in history_raw/) {date.today()}")
    print(f"cleaned {len(changes)} files")


if __name__ == "__main__":
    {"scan": scan, "fix": fix}[sys.argv[1]]()
