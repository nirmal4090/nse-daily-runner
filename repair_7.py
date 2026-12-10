"""Phase 7: research loader, point-in-time references, open-items register.
Never writes raw files, L1 unified files or any repair/0* output. Outputs: research/<RESEARCH_VERSION>/ (one HF commit per job).
Logs print counts only.

  python repair_7.py open_items   research_open_items register: curated items (research/open_items_spec.py) + counts, dates,
                                  symbols and hashes computed from the evidence files; legacy-register and Phase 2 reconciliation
"""
import csv, hashlib, json, os, re, sys, time
from collections import Counter
import pandas as pd
from huggingface_hub import hf_hub_download, CommitOperationAdd
import hf_sync
from repair_fo import retry

RESEARCH_VERSION = "7-1"
HFOUT = f"research/{RESEARCH_VERSION}"
OUT = "r7"
STATUSES = {"OPEN", "UNDER_REVIEW", "ACCEPTED_LIMITATION", "RESOLVED", "RESEARCH_BLOCKED", "SUPERSEDED"}
MATERIALITY = {"CRITICAL", "HIGH", "MEDIUM", "LOW", "INFORMATIONAL"}
FIELDS = ["issue_id", "phase_origin", "dataset", "issue_category", "description", "root_cause", "affected_date_start",
          "affected_date_end", "affected_symbols", "affected_symbol_count", "affected_contracts", "affected_fields",
          "affected_record_count", "count_basis", "source_evidence", "source_file_references", "source_hashes", "current_status",
          "materiality", "materiality_reason", "affected_research_types", "required_loader_action", "exclusion_policy",
          "resolution_criteria", "resolution_evidence", "legacy_issue_ids", "phase2_checks", "count_check", "created_at",
          "updated_at", "reviewed_by", "review_date"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def get(path, cache={}):
    if path not in cache:
        cache[path] = retry(hf_hub_download, hf_sync.repo_id(), path, repo_type="dataset", token=hf_sync.api.token, cache_dir="/tmp/r7")
    return cache[path]


def read(path, cache={}):
    if path not in cache:
        cache[path] = pd.read_csv(get(path), dtype=str, keep_default_na=False)
    return cache[path]


def norm_date(v):
    v = str(v).strip()
    if re.fullmatch(r"\d{8}", v):
        return f"{v[:4]}-{v[4:6]}-{v[6:]}"
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}.*", v):
        return v[:10]
    if re.fullmatch(r"\d{4}", v):
        return v
    return ""


def select(df, where):
    m = pd.Series(True, index=df.index)
    for col, val in where.items():
        if col not in df.columns:
            raise KeyError(f"column {col} missing")
        s = df[col]
        if isinstance(val, list):
            m &= s.isin(val)
        elif isinstance(val, str) and val.startswith("~"):
            m &= s.str.contains(val[1:], regex=True)
        else:
            m &= s == val
    return df[m]


def build_item(it, now):
    row = {k: None for k in FIELDS}
    for k in ("issue_id", "phase_origin", "dataset", "issue_category", "description", "root_cause", "affected_fields",
              "current_status", "materiality", "materiality_reason", "required_loader_action", "exclusion_policy",
              "resolution_criteria", "resolution_evidence", "created_at", "reviewed_by", "review_date"):
        row[k] = it.get(k)
    row["affected_research_types"] = ";".join(it.get("affected_research_types", []))
    row["legacy_issue_ids"] = ";".join(it.get("legacy", []))
    row["phase2_checks"] = ";".join(it.get("p2", []))
    row["updated_at"] = now
    refs, hashes, dates, syms, contracts, count, problems = [], [], [], set(), set(), 0, []
    for s in it.get("sel", []):
        refs.append(s["file"])
        try:
            df = read(s["file"])
            hashes.append(f"{s['file']}={sha(get(s['file']))}")
            sub = select(df, s.get("where", {}))
        except Exception as e:  # recorded, never hidden
            problems.append(f"{s['file']}: {type(e).__name__} {e}")
            continue
        cc = s.get("count_col")
        if cc:
            cols = cc if isinstance(cc, list) else [cc]
            count += int(sum(pd.to_numeric(sub[c], errors="coerce").fillna(0).sum() for c in cols))
        else:
            count += len(sub)
        if s.get("date") in sub.columns:
            dates += [d for d in (norm_date(v) for v in sub[s["date"]]) if d]
        if s.get("symbol") in sub.columns:
            syms |= {v.split("|")[0] for v in sub[s["symbol"]] if v}
        if s.get("contract") and s.get("symbol") in sub.columns and all(c in sub.columns for c in s["contract"]):
            contracts |= set(sub[[s["symbol"]] + s["contract"]].astype(str).agg("|".join, axis=1))
    if it.get("affected_symbols_fixed"):
        syms |= set(it["affected_symbols_fixed"].split(";"))
    row["affected_date_start"] = it.get("affected_date_start") or (min(dates) if dates else None)
    row["affected_date_end"] = it.get("affected_date_end") or (max(dates) if dates else None)
    row["affected_symbol_count"] = len(syms) if syms else None
    row["affected_symbols"] = (";".join(sorted(syms)) if len(syms) <= 25 else f"{len(syms)} symbols; full list in source_file_references") if syms else None
    row["affected_contracts"] = (f"{len(contracts)} contracts; full list in source_file_references" if contracts else None)
    if "fixed_count" in it:
        row["affected_record_count"], row["count_basis"] = it["fixed_count"], f"fixed: {it.get('count_source')}"
        if it.get("sel"):
            row["count_basis"] += f"; selector count {count}"
    elif it.get("sel") and not problems:
        row["affected_record_count"], row["count_basis"] = count, "computed from source_file_references" + (f" (unit: {it['count_unit']})" if it.get("count_unit") else "")
    exp = it.get("expect")
    if problems:
        row["count_check"] = "ERROR: " + " | ".join(problems)
    elif exp is None:
        row["count_check"] = "no_expected_count"
    else:
        row["count_check"] = "match" if row["affected_record_count"] == exp else f"MISMATCH expected {exp} got {row['affected_record_count']}"
    ev = [it.get("resolution_evidence")] + refs
    row["source_evidence"] = it.get("source_evidence") or "; ".join(x for x in ev if x)
    row["source_file_references"] = ";".join(refs) or None
    row["source_hashes"] = ";".join(hashes) or None
    return row


def write_register(rows, path):
    """Deterministic CSV: fixed column order, integers without decimals, empty string for unknown (never a filled value)."""
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else str(r[k])) for k in FIELDS})


def open_items():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from research.open_items_spec import ITEMS
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    ids = [i["issue_id"] for i in ITEMS]
    assert len(ids) == len(set(ids)), "duplicate issue_id"
    for i in ITEMS:
        assert i["current_status"] in STATUSES and i["materiality"] in MATERIALITY, i["issue_id"]
        assert i.get("materiality_reason"), i["issue_id"]
    rows = [build_item(i, now) for i in ITEMS]

    # legacy register: every entry must be carried by at least one item
    reg = read("repair/unresolved_register.csv")
    leg = []
    for r in reg.itertuples(index=False):
        if not r.issue_id:
            continue
        m = [i["issue_id"] for i in ITEMS if r.issue_id in i.get("legacy", [])]
        leg.append({"legacy_issue_id": r.issue_id, "legacy_status": r.status, "legacy_records": r.records, "legacy_label": r.label,
                    "mapped_to": ";".join(m), "new_status": ";".join(sorted({x["current_status"] for x in ITEMS if x["issue_id"] in m})),
                    "mapped": bool(m)})
    # Phase 2 checks: every check must be dispositioned by at least one item
    p2 = read("integrity_report/final/audit/integrity_issues.csv")
    p2rows = []
    for chk, g in p2.groupby("check"):
        m = [i["issue_id"] for i in ITEMS if chk in i.get("p2", [])]
        p2rows.append({"check": chk, "issue_rows": len(g), "records": int(pd.to_numeric(g.records_affected, errors="coerce").fillna(0).sum()),
                       "severities": ";".join(sorted(set(g.severity))), "mapped_to": ";".join(m), "mapped": bool(m)})

    os.makedirs(f"{OUT}/open_items", exist_ok=True)
    write_register(rows, f"{OUT}/open_items/research_open_items.csv")
    pd.DataFrame(leg).to_csv(f"{OUT}/open_items/reconciliation_legacy_register.csv", index=False)
    pd.DataFrame(p2rows).to_csv(f"{OUT}/open_items/reconciliation_phase2_checks.csv", index=False)
    df = pd.DataFrame(rows)
    summ = {
        "research_version": RESEARCH_VERSION, "built_utc": now, "runner_commit": os.environ.get("GITHUB_SHA", ""),
        "items": len(rows),
        "by_status": dict(Counter(df.current_status)), "by_materiality": dict(Counter(df.materiality)),
        "by_dataset": dict(Counter(df.dataset)),
        "by_status_materiality": {f"{a}|{b}": int(n) for (a, b), n in df.groupby(["current_status", "materiality"]).size().items()},
        "count_checks": dict(Counter(c.split(" ")[0].rstrip(":") for c in df.count_check)),
        "count_check_detail": {r["issue_id"]: r["count_check"] for r in rows if r["count_check"] not in ("match", "no_expected_count")},
        "legacy_entries": len(leg), "legacy_unmapped": [x["legacy_issue_id"] for x in leg if not x["mapped"]],
        "phase2_checks": len(p2rows), "phase2_unmapped": [x["check"] for x in p2rows if not x["mapped"]],
        "spec_sha256": sha(os.path.join(os.path.dirname(os.path.abspath(__file__)), "research", "open_items_spec.py")),
        "code_sha256": sha(os.path.abspath(__file__)),
    }
    json.dump(summ, open(f"{OUT}/open_items/summary.json", "w"), indent=1)
    files = [f"{OUT}/open_items/{f}" for f in ("research_open_items.csv", "reconciliation_legacy_register.csv", "reconciliation_phase2_checks.csv", "summary.json")]
    retry(hf_sync.api.create_commit, hf_sync.repo_id(), repo_type="dataset", commit_message=f"phase 7 ({RESEARCH_VERSION}): research_open_items register",
          operations=[CommitOperationAdd(path_in_repo=f"{HFOUT}/{os.path.relpath(f, OUT)}", path_or_fileobj=f) for f in files])
    print(json.dumps({k: summ[k] for k in ("items", "by_status", "by_materiality", "count_checks", "legacy_entries", "phase2_checks")}))
    print(json.dumps({"legacy_unmapped": len(summ["legacy_unmapped"]), "phase2_unmapped": len(summ["phase2_unmapped"]), "count_problems": len(summ["count_check_detail"])}))


# ---------------------------------------------------------------------------------------------------------------- 7A
def _fetcher(rev):
    def fetch(path, revision=rev):
        return retry(hf_hub_download, hf_sync.repo_id(), path, repo_type="dataset", token=hf_sync.api.token,
                     revision=revision, cache_dir="/tmp/r7c")
    return fetch


def _commit(files, msg):
    retry(hf_sync.api.create_commit, hf_sync.repo_id(), repo_type="dataset", commit_message=msg,
          operations=[CommitOperationAdd(path_in_repo=f"{HFOUT}/{os.path.relpath(f, OUT)}", path_or_fileobj=f) for f in files])


def pin():
    """Change control first: pin the HF revision and every approved input (hash, rows, schema, dates) plus the cutoff."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from research import config as C
    from research import lockfile as LF
    api, rid = hf_sync.api, hf_sync.repo_id()
    rev = api.dataset_info(rid).sha
    fetch = _fetcher(rev)
    files, problems, through = {}, [], {}
    for ds, spec in C.DATASETS.items():
        if ds == "index_history":
            names = [os.path.basename(f.path)[:-4] for f in api.list_repo_tree(rid, "index_history", repo_type="dataset", revision=rev)
                     if f.path.endswith(".csv") and not f.path.endswith("summary.csv")]
            for n in sorted(names):
                p = spec["pattern"].format(name=n)
                d = LF.describe_index_csv(fetch(p))
                d["dataset"] = ds
                files[p] = d
            through[ds] = files[spec["pattern"].format(name="NIFTY_50")]["date_max"]
            continue
        for y in spec["years"]:
            p = spec["pattern"].format(year=y)
            d = LF.describe_parquet(fetch(p), spec["key"], spec["date_col"])
            d["dataset"], d["year"] = ds, y
            missing = [c for c in spec["required"] if c not in d["schema"]]
            if missing:
                problems.append(f"{p}: required columns missing {missing}")
            if d.get("duplicate_keys"):
                problems.append(f"{p}: {d['duplicate_keys']} duplicate keys on {spec['key']}")
            files[p] = d
        through[ds] = max(v["date_max"] for v in files.values() if v.get("dataset") == ds)
        if spec.get("meta"):
            files[spec["meta"]] = dict(LF.describe_json(fetch(spec["meta"])), dataset=ds)
    for name, p in C.REFERENCE_FILES.items():
        d = LF.describe_csv(fetch(p), {"lot_sizes": "to_date", "expiries": "last_seen", "fo_coverage": "date"}.get(name, "date"))
        d["dataset"], d["name"] = "reference", name
        files[p] = d
    through["lot_sizes_labelled"] = files[C.REFERENCE_FILES["lot_sizes"]].get("date_max")
    through["expiries_labelled_last_seen"] = files[C.REFERENCE_FILES["expiries"]].get("date_max")
    cutoff = min(v for v in through.values() if v)
    # derived-series freshness at pin time
    meta = json.load(open(fetch(C.DATASETS["cm_adjusted"]["meta"])))
    for y, b in meta["built_from_cm_unified"].items():
        if files.get(f"cm_unified/cm_{y}.parquet", {}).get("sha256") != b["cm_unified_sha256"]:
            problems.append(f"cm_adjusted {y} stale vs cm_unified at {rev[:12]}")
    if meta.get("factors_sha256") != files[C.REFERENCE_FILES["adjustment_factors"]]["sha256"]:
        problems.append("cm_adjusted built from another factor table")
    lock = {"research_version": C.RESEARCH_VERSION, "hf_revision": rev, "runner_commit": os.environ.get("GITHUB_SHA", ""),
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "cutoff_date": cutoff,
            "cutoff_rule": "minimum over approved datasets of the last session each one covers (frozen research snapshot)",
            "data_through": through, "adjustment_version": C.ADJUSTMENT_VERSION, "parser_version": C.PARSER_VERSION,
            "files": files, "problems": problems}
    os.makedirs(f"{OUT}/manifests", exist_ok=True)
    body = json.dumps(lock, indent=1, sort_keys=True)
    lock["lock_sha256"] = hashlib.sha256(body.encode()).hexdigest()
    json.dump(lock, open(f"{OUT}/manifests/input_lock.json", "w"), indent=1, sort_keys=True)
    _commit([f"{OUT}/manifests/input_lock.json"], f"phase 7 ({C.RESEARCH_VERSION}): input lock at {rev[:12]}")
    print(json.dumps({"hf_revision": rev, "cutoff": cutoff, "files": len(files), "problems": len(problems), "data_through": through}))
    if problems:
        sys.exit(1)


def load_lock():
    p = retry(hf_hub_download, hf_sync.repo_id(), f"{HFOUT}/manifests/input_lock.json", repo_type="dataset", token=hf_sync.api.token, cache_dir="/tmp/r7l", force_download=True)
    return json.load(open(p))


if __name__ == "__main__":
    {"open_items": open_items, "pin": pin}[sys.argv[1]]()
