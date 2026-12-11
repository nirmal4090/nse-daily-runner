"""Phase 7: research loader, point-in-time references, open-items register.
Never writes raw files, L1 unified files or any repair/0* output. Outputs: research/<RESEARCH_VERSION>/ (one HF commit per job).
Logs print counts only.

  python repair_7.py open_items   research_open_items register: curated items (research/open_items_spec.py) + counts, dates,
                                  symbols and hashes computed from the evidence files; legacy-register and Phase 2 reconciliation
"""
import csv, hashlib, json, os, re, shutil, sys, time
from collections import Counter
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download, CommitOperationAdd
import hf_sync
from repair_fo import retry

RESEARCH_VERSION = "7-1.2"
BASE_VERSION = "7-1.1"
HFOUT = f"research/{RESEARCH_VERSION}"
OUT = "r7"
STATUSES = {"OPEN", "UNDER_REVIEW", "ACCEPTED_LIMITATION", "RESOLVED", "RESEARCH_BLOCKED", "SUPERSEDED"}
MATERIALITY = {"CRITICAL", "HIGH", "MEDIUM", "LOW", "INFORMATIONAL"}
FIELDS = ["issue_id", "phase_origin", "dataset", "issue_category", "description", "root_cause", "affected_date_start",
          "affected_date_end", "affected_symbols", "affected_symbol_count", "affected_contracts", "affected_fields",
          "affected_record_count", "count_basis", "source_evidence", "source_file_references", "source_hashes", "current_status",
          "materiality", "materiality_reason", "affected_research_types", "required_loader_action", "exclusion_policy",
          "resolution_criteria", "resolution_evidence", "legacy_issue_ids", "phase2_checks", "count_check", "created_at",
          "updated_at", "reviewed_by", "review_date", "owner_next_action"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


EVIDENCE_REV = {"rev": None}   # 7-1.1: register evidence is read at the base lock's HF revision (reproducible)


def get(path, cache={}):
    if path not in cache:
        cache[path] = retry(hf_hub_download, hf_sync.repo_id(), path, repo_type="dataset", token=hf_sync.api.token, cache_dir="/tmp/r7",
                            revision=EVIDENCE_REV["rev"])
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
    st_ = it.get("current_status")
    row["owner_next_action"] = it.get("next_action") or (
        "None." if st_ in ("RESOLVED", "SUPERSEDED") else
        "Owner: Nirmal (reviewer). Next: none unless a new authoritative source appears." if st_ == "ACCEPTED_LIMITATION" else
        "Owner: Nirmal (reviewer). Next: obtain evidence meeting the resolution criteria.")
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
    from research.open_items_spec import ITEMS, REGISTER_UPDATED
    now = REGISTER_UPDATED          # deterministic: the register version's date, not the build time
    EVIDENCE_REV["rev"] = load_lock(BASE_VERSION)["hf_revision"]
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
        "research_version": RESEARCH_VERSION, "register_updated": now, "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "runner_commit": os.environ.get("GITHUB_SHA", ""),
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


def _rcsv(path):
    """Read a pinned CSV as strings with the encoding the lock would detect."""
    from research import lockfile as LF
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding=LF.encoding_of(path))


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


def load_lock(version=None):
    p = retry(hf_hub_download, hf_sync.repo_id(), f"research/{version or RESEARCH_VERSION}/manifests/input_lock.json", repo_type="dataset",
              token=hf_sync.api.token, cache_dir="/tmp/r7l", force_download=True)
    return json.load(open(p))


ADDED_REFERENCES = ("open_items", "nse_suspended_list", "lot_nse_comparisons", "lot_nse_snapshots")   # 7-1.2 additions to the base lock


def pin_derived():
    """Derived input lock = the base version's lock unchanged (same HF revision, cutoff, files, hashes) plus the new register
    and the 7-1.2 review evidence files, each pinned at the revision of its own last commit (per-file `revision`).
    No market-data input changes; any changed base entry fails the job."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from research import config as C
    from research import lockfile as LF
    base = load_lock(BASE_VERSION)
    body = json.dumps({k: v for k, v in base.items() if k != "lock_sha256"}, indent=1, sort_keys=True)
    assert base["lock_sha256"] == hashlib.sha256(body.encode()).hexdigest(), "base lock seal broken"
    api, rid = hf_sync.api, hf_sync.repo_id()
    lock = {k: v for k, v in base.items() if k not in ("lock_sha256",)}
    lock["files"] = dict(base["files"])
    added = {}
    for name in ADDED_REFERENCES:
        p = C.REFERENCE_FILES[name]
        info = api.get_paths_info(rid, [p], repo_type="dataset", expand=True)
        rev = info[0].last_commit.oid
        d = LF.describe_csv(_fetcher(rev)(p), "date")
        d.update(dataset="reference", name=name, revision=rev)
        lock["files"][p] = d
        added[name] = rev[:12]
    lock.update(research_version=C.RESEARCH_VERSION, base_research_version=BASE_VERSION, base_lock_sha256=base["lock_sha256"],
                runner_commit=os.environ.get("GITHUB_SHA", ""), created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                derivation=f"{BASE_VERSION} lock unchanged + {C.RESEARCH_VERSION} register + review evidence files, each at its own revision")
    keep_same = [k for k in base["files"] if k != C.REFERENCE_FILES["open_items"].replace(C.RESEARCH_VERSION, BASE_VERSION)]
    changed = [k for k in keep_same if base["files"][k] != lock["files"][k]]
    problems = list(base.get("problems", []))
    if changed:
        problems.append(f"base entries changed: {changed}")
    lock["problems"] = problems
    lock["lock_sha256"] = hashlib.sha256(json.dumps(lock, indent=1, sort_keys=True).encode()).hexdigest()
    os.makedirs(f"{OUT}/manifests", exist_ok=True)
    json.dump(lock, open(f"{OUT}/manifests/input_lock.json", "w"), indent=1, sort_keys=True)
    _commit([f"{OUT}/manifests/input_lock.json"], f"phase 7 ({C.RESEARCH_VERSION}): input lock derived from {BASE_VERSION} lock {base['lock_sha256'][:12]}")
    print(json.dumps({"files": len(lock["files"]), "base_files": len(base["files"]), "base_entries_changed": len(changed),
                      "added_revisions": added, "problems": len(problems)}))
    if problems:
        sys.exit(1)


BUILD_ACK = "Reference build covers the full history; the pre-2005 corporate-action limitation is labelled on every affected row (OI-CA-001)"


def _loader(lock, extra=()):
    from research import loader as L
    ov = [L.Override("restriction:OI-CA-001", BUILD_ACK, "phase7-build-job")] + list(extra)
    return L.ResearchLoader(lock, _fetcher(lock["hf_revision"]), overrides=ov, run_id=f"build-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}")


def _sessions(ld):
    from research import config as C
    ds = set()
    for y in C.DATASETS["cm"]["years"]:
        ds |= set(ld._parquet("cm", y, ["date"]).date)
    return sorted(ds)


def _write(df, rel):
    p = f"{OUT}/{rel}"
    os.makedirs(os.path.dirname(p), exist_ok=True)
    if rel.endswith(".parquet"):
        df.to_parquet(p, index=False)
    else:
        df.to_csv(p, index=False, lineterminator="\n")
    return p


def build():
    """7B-7F reference layer from the locked inputs. One HF commit."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from research import config as C, pit
    lock = load_lock()
    ld = _loader(lock)
    rep, files = {"hf_revision": lock["hf_revision"], "cutoff": lock["cutoff_date"], "lock_sha256": lock["lock_sha256"]}, []
    sessions = _sessions(ld)
    rep["sessions"] = len(sessions)
    _write(pd.DataFrame({"session": sessions}), "universe/trading_sessions.csv")
    files.append(f"{OUT}/universe/trading_sessions.csv")

    # ---------------- CM observations (raw, before quarantine) for universe and security master
    obs = pd.concat([ld._parquet("cm", y, ["date", "symbol", "series", "isin"]) for y in C.DATASETS["cm"]["years"]], ignore_index=True)
    allser = obs.groupby("series").size()
    rep["cm_rows_by_series_top"] = {k: int(v) for k, v in allser.sort_values(ascending=False).head(15).items()}
    obs_k1 = obs[obs.series.isin(list(C.DEFAULT_SERIES) + ["SM", "ST"])][["date", "symbol", "series"]]   # 7-1.2: K1 table covers SME series too
    obs = obs[obs.series.isin(C.DEFAULT_SERIES)]
    q = ld.table("cm_spike_quarantine")
    rr = ld.table("register_records")
    rr = rr[rr.issue_id == "P3-unresolved_cm_ohlc"]
    quarantined = set(zip(q.date, q.symbol, q.series)) | {(d, k.split("|")[0], k.split("|")[1]) for d, k in zip(rr.date, rr.contract_or_key)}

    # ---------------- 7E security master
    cont = ld.table("symbol_continuity")
    cms = obs.groupby("symbol").date.agg(first_date="min", last_date="max").reset_index()
    sm = pit.security_master(cont, cms)
    sp = pit.symbol_spells(cont, sm)
    isins = obs[obs["isin"].fillna("").astype(str) != ""].groupby("symbol")["isin"].agg(lambda s: "|".join(sorted(set(s))))
    sm["isins_observed"] = sm.symbol.map(isins)
    files += [_write(sm, "security_master/security_master.csv"), _write(sp, "security_master/symbol_spells.csv")]
    rep["security_master"] = {"symbols": len(sm), "securities": int(sm.security_id.nunique()),
                              "by_mapping_status": {k: int(v) for k, v in sm.mapping_status.value_counts().items()},
                              "linked_pairs_in_continuity": int(cont.status.str.startswith("linked").sum()),
                              "ambiguous_pairs": int(cont.status.str.startswith("ambiguous").sum())}

    # ---------------- 7B CM universe
    dl = ld.table("nse_delisted")
    delisted = dict(zip(dl.Symbol.str.strip(), dl["Delisted Date"].str.strip()))
    renamed = set(cont[cont.status.str.startswith("linked")].old_symbol)
    spells, daily = pit.cm_universe(obs[["date", "symbol", "series"]], sessions, quarantined, delisted, renamed)
    files += [_write(spells, "universe/cm_universe_spells.csv"), _write(daily, "universe/cm_universe_nontraded_days.parquet")]
    # daily counts: observed trading universe vs eligible historical universe (in life)
    traded = obs.groupby("date").size()
    inlife = pd.Series(0, index=sessions)
    s_idx = {d: i for i, d in enumerate(sessions)}
    diff = np.zeros(len(sessions) + 1, dtype=int)
    for r in spells.itertuples():
        diff[s_idx[r.first_observed]] += 1
        diff[s_idx[r.last_observed] + 1] -= 1
    inlife[:] = np.cumsum(diff)[:-1]
    st = daily.groupby(["date", "status"]).size().unstack(fill_value=0)
    cnt = pd.DataFrame({"session": sessions, "observed_rows": traded.reindex(sessions).fillna(0).astype(int).values,
                        "eligible_in_life": inlife.values})
    for c in st.columns:
        cnt[c] = st[c].reindex(sessions).fillna(0).astype(int).values
    files.append(_write(cnt, "universe/cm_universe_daily_counts.csv"))
    rep["universe"] = {"symbol_series": len(spells), "end_reason": {k: int(v) for k, v in spells.end_reason.value_counts().items()},
                       "nontraded_status": {k: int(v) for k, v in daily.status.value_counts().items()},
                       "symbols_in_delisted_list_observed": int(spells.symbol.isin(delisted).sum())}

    # ---------------- 7-1.2 universe evidence (statuses unchanged; evidence attached only)
    unk = daily[daily.status == "absent_unknown_reason"][["date", "symbol", "series"]]
    dpres = []
    for y in C.DATASETS["delivery"]["years"]:
        if y > int(lock["cutoff_date"][:4]):
            continue
        d_ = ld._parquet("delivery", y, ["date", "symbol", "series"])
        d_ = d_.assign(date=d_.date.astype(str).str[:10])
        dpres.append(d_.merge(unk[unk.date.str[:4] == str(y)], on=["date", "symbol", "series"], how="inner"))
    dpres = pd.concat(dpres, ignore_index=True) if dpres else pd.DataFrame(columns=["date", "symbol", "series"])
    sl = ld.table("nse_suspended_list")
    sl.columns = [c.strip() for c in sl.columns]
    sus = pd.DataFrame({"symbol": sl.Symbol.str.strip(),
                        "suspension_date": pd.to_datetime(sl["Date of Suspension"].str.strip(), format="%d-%b-%y", errors="coerce").dt.strftime("%Y-%m-%d")})
    aev, sev = pit.absence_evidence(unk, sus.dropna(), dpres, spells)
    files += [_write(aev, "universe/absence_evidence.csv"), _write(sev[sev.end_evidence != ""], "universe/spell_end_evidence.csv")]
    rep["universe_evidence"] = {"absent_unknown_reason": len(unk), "rows_with_evidence": len(aev),
                                "by_evidence_class": {k: int(v) for k, v in aev.evidence_class.value_counts().items()},
                                "spells_with_end_evidence": int((sev.end_evidence != "").sum()),
                                "suspension_list_rows": len(sl), "suspension_dates_parsed": int(sus.suspension_date.notna().sum()),
                                "status_changes": 0}

    # ---------------- 7B index membership
    mem = ld.table("nifty50_membership")
    mt = pit.membership_table(mem, sessions)
    files.append(_write(mt, "membership/index_membership.csv"))
    dm = []
    for d in sessions:
        if d < mt.membership_start_date.min():
            continue
        for s_ in sorted(pit.members_on(mt, d)):
            dm.append((d, "NIFTY 50", s_))
    dm = pd.DataFrame(dm, columns=["date", "index_name", "symbol"])
    files.append(_write(dm, "membership/nifty50_daily_members.parquet"))
    sizes = dm.groupby("date").size()
    rep["membership"] = {"spells": len(mt), "symbols": int(mt.symbol.nunique()), "daily_size": {k: int(v) for k, v in sizes.value_counts().items()},
                         "verification_status": {k: int(v) for k, v in mt.verification_status.value_counts().items()}}
    idx_names = sorted(p.split("/")[-1][:-4] for p in lock["files"] if p.startswith("index_history/") and p.endswith(".csv"))
    cov = []
    for n in idx_names:
        f = lock["files"][f"index_history/{n}.csv"]
        nm = n.replace("_", " ")
        cov.append({"index_name": nm, "levels_from": f["date_min"], "levels_to": f["date_max"],
                    "membership_history": "reconstructed 2000-01-03 to cutoff (press releases)" if n == "NIFTY_50" else "not reconstructed",
                    "membership_research_status": "APPROVED_WITH_WARNINGS" if n == "NIFTY_50" else "BLOCKED (OI-IDX-007)",
                    "current_list_use_for_past": "never"})
    files.append(_write(pd.DataFrame(cov), "membership/index_coverage_matrix.csv"))

    # ---------------- 7C K1 return-level exclusion table (full history; the loader applies the same rule on every returns() call)
    obs_q = obs_k1[[(d, sy, se) not in quarantined for d, sy, se in zip(obs_k1.date, obs_k1.symbol, obs_k1.series)]]
    k1ev = ld.return_exclusion_events()
    k1 = pit.return_exclusion_table(k1ev, obs_q, sessions, dict(zip(sm.symbol, sm.security_id)))
    files.append(_write(k1, "returns/return_exclusions.csv"))
    rep["k1_return_exclusions"] = {"rule_version": pit.K1_RULE_VERSION, "events": len(k1ev),
                                   "events_by_issue": {k: int(v) for k, v in k1ev.issue_id.value_counts().sort_index().items()},
                                   "rows": len(k1), "applies": int(k1.applies.sum()),
                                   "applies_by_issue": {k: int(v) for k, v in k1[k1.applies].issue_id.value_counts().sort_index().items()},
                                   "not_applied_reasons": {k: int(v) for k, v in k1[~k1.applies].not_applied_reason.value_counts().items()},
                                   "mapping_unestablished": int((k1ev.mapping_status == "mapping_unestablished").sum()),
                                   "mapping_status": {k: int(v) for k, v in k1ev.mapping_status.value_counts().items()},
                                   "series_in_table": {k: int(v) for k, v in k1.series.astype(str).value_counts().items()},
                                   "rule": pit.K1_RULE}
    # ---------------- K1-1 vs K1-2 reconciliation on the same locked inputs (K1-1 kept for comparison only)
    fa_, cand_, cont_ = ld.table("adjustment_factors"), ld.table("candidate_unrecorded_ca"), ld.table("symbol_continuity")
    fpath_, cpath_ = C.REFERENCE_FILES["adjustment_factors"], C.REFERENCE_FILES["candidate_unrecorded_ca"]
    k1ev_1 = pit.return_exclusion_events(fa_, cand_, cont_, ld.lock["files"][fpath_]["sha256"], ld.lock["files"][cpath_]["sha256"],
                                         fpath_, cpath_, rule="K1-1", isin_obs=ld.k1_isin_observations())
    k1_1 = pit.return_exclusion_table(k1ev_1, obs_q, sessions, dict(zip(sm.symbol, sm.security_id)))
    key_ = ["event_id", "series", "previous_observation_date", "return_end_date"]
    rec_ = k1_1[key_ + ["symbol", "applies", "mapping_status"]].merge(
        k1[key_ + ["symbol", "applies", "mapping_status", "mapping_evidence", "event_symbol", "event_date", "issue_id", "exclusion_id"]],
        on=key_ + ["symbol"], how="outer", suffixes=("_k1_1", "_k1_2"), indicator=True)
    a1_ = rec_.applies_k1_1.fillna(False).astype(bool)
    a2_ = rec_.applies_k1_2.fillna(False).astype(bool)
    rec_["change"] = np.select([a2_ & ~a1_, a1_ & ~a2_, a1_ & a2_], ["newly_excluded_under_K1-2", "excluded_only_under_K1-1", "excluded_under_both"],
                               "excluded_under_neither")
    files.append(_write(rec_.drop(columns="_merge"), "returns/k1_rule_reconciliation.csv"))
    sv = k1ev[k1ev.mapping_status.str.startswith(("shared_isin", "mapping_unestablished")) & (k1ev.symbol != k1ev.event_symbol)]
    files.append(_write(sv, "returns/k1_shared_isin_validity.csv"))
    rep["k1_rule_reconciliation"] = {"rows": len(rec_), "by_change": {k: int(v) for k, v in rec_.change.value_counts().items()},
                                     "newly_excluded": rec_[rec_.change == "newly_excluded_under_K1-2"].exclusion_id.tolist(),
                                     "shared_isin_status": {k: int(v) for k, v in sv.mapping_status.value_counts().items()}}

    # ---------------- 7-1.2 factor links outside approved continuity (OI-CA-014); factors unchanged
    ufl = pit.unapproved_factor_links(ld.table("adjustment_factors"), cont)
    xs = set(ufl.extra_symbol)
    adj_x = []
    for y in C.DATASETS["cm_adjusted"]["years"]:
        a_ = ld._parquet("cm_adjusted", y, ["date", "symbol", "series", "adj_factor"])
        adj_x.append(a_[a_.symbol.isin(xs)])
    adj_x = pd.concat(adj_x, ignore_index=True)
    adj_x["date"] = adj_x.date.astype(str).str[:10]
    before, after = [], []
    for r_ in ufl.to_dict("records"):
        g_ = adj_x[adj_x.symbol == r_["extra_symbol"]]
        exs_ = str(r_["ex_session"] or r_["ex_date"])
        before.append(int((g_.date < exs_).sum()))
        after.append(int((g_.date >= exs_).sum()))
    ufl["extra_symbol_rows_before_ex_session"] = before
    ufl["extra_symbol_rows_on_or_after_ex_session"] = after
    ufl["factor_scales_extra_symbol_rows"] = (ufl.applied == "True") & (ufl.extra_symbol_rows_before_ex_session > 0)
    ufl["extra_symbol_trades_across_ex_session"] = (ufl.extra_symbol_rows_before_ex_session > 0) & (ufl.extra_symbol_rows_on_or_after_ex_session > 0)
    files.append(_write(ufl, "corporate_actions/factor_links_outside_continuity.csv"))
    rep["factor_links_outside_continuity"] = {"pairs": len(ufl), "events": int(ufl[["event_symbol", "ex_date"]].drop_duplicates().shape[0]),
                                              "pairs_applied": int((ufl.applied == "True").sum()), "extra_symbols": len(xs),
                                              "rows_scaled": int(ufl[ufl.factor_scales_extra_symbol_rows].extra_symbol_rows_before_ex_session.sum()),
                                              "pairs_trading_across_ex_session": int(ufl.extra_symbol_trades_across_ex_session.sum()),
                                              "distinct_rows_with_factor_from_unapproved_link": int(sum(
                                                  (adj_x[adj_x.symbol == x_].date < max(str(e_ or "") for e_ in g_.ex_session)).sum()
                                                  for x_, g_ in ufl[ufl.applied == "True"].groupby("extra_symbol"))),
                                              "factors_changed": 0}

    # ---------------- 7D corporate-action events
    cls = ld.table("ca_classification")
    fa = ld.table("adjustment_factors")
    info = hf_sync.api.get_paths_info(hf_sync.repo_id(), ["repair/06b_audit/sources/nse_corporate_actions/all.csv"], repo_type="dataset",
                                      revision=lock["hf_revision"], expand=True)
    retr = str(info[0].last_commit.date)[:10] if info and info[0].last_commit else None
    ev = pit.ca_events(cls, fa, retr)
    files.append(_write(ev, "ca_events/ca_events.csv"))
    rep["ca_events"] = {"records": len(ev), "stage1_in_scope": int(ev.stage1_in_scope.sum()),
                        "stage1_status": {k: int(v) for k, v in ev.stage1_status.value_counts(dropna=False).items() if k is not None},
                        "with_announcement_date": int(ev.announcement_date.notna().sum()), "source_retrieval_date": retr,
                        "ex_date_unparsed": int(ev.ex_date.isna().sum())}

    # ---------------- 7F F&O reference
    exp = ld.table("expiries")
    et = pit.expiry_table(exp, ld.table("early_ended_contracts"))
    files.append(_write(et, "fo_reference/expiries.csv"))
    lots = ld.table("lot_sizes")
    lots = lots.assign(lot_size_status=lots.verification_status.map(pit.LOT_STATUS).fillna("unresolved"))
    files.append(_write(lots, "fo_reference/lot_sizes.csv"))
    ldisc = pit.lot_discrepancies(ld.table("lot_nse_comparisons"), ld.table("lot_nse_snapshots"), lots)
    files.append(_write(ldisc, "fo_reference/lot_discrepancies.csv"))
    rep["lot_discrepancies"] = {"rows": len(ldisc), "contracts": int(ldisc[["symbol", "contract_month"]].drop_duplicates().shape[0]),
                                "symbols": int(ldisc.symbol.nunique()), "by_cause": {k: int(v) for k, v in ldisc.cause.value_counts().items()},
                                "archive_content_date_uncertain": int(ldisc.archive_content_date_uncertain.sum()), "stored_values_changed": 0}
    futd, cm_rows = [], []
    for y in C.DATASETS["fo"]["years"]:
        f = ld.fo(f"{y}-01-01", min(f"{y}-12-31", lock["cutoff_date"]), columns=["date", "instrument", "symbol", "expiry", "strike", "option_type", "contracts", "label"])
        if f.empty:
            continue
        f["expiry"] = f.expiry.astype(str).str[:10]
        futd.append(f[f.instrument == "FUTSTK"][["date", "symbol"]].drop_duplicates())
        f["traded"] = pd.to_numeric(f.contracts, errors="coerce").fillna(0) > 0
        g = f.groupby(["instrument", "symbol", "expiry", "strike", "option_type"], dropna=False).agg(
            first_seen=("date", "min"), last_seen=("date", "max"), sessions=("date", "nunique"),
            sessions_traded=("traded", "sum")).reset_index()
        g["year_file"] = y
        cm_rows.append(g)
        del f
    cmaster = pd.concat(cm_rows, ignore_index=True)
    cmaster = cmaster.groupby(["instrument", "symbol", "expiry", "strike", "option_type"], dropna=False).agg(
        first_seen=("first_seen", "min"), last_seen=("last_seen", "max"), sessions=("sessions", "sum"),
        sessions_traded=("sessions_traded", "sum")).reset_index()
    cmaster = cmaster.merge(et[["symbol", "expiry", "expiry_category", "kind"]].drop_duplicates(["symbol", "expiry"]), on=["symbol", "expiry"], how="left")
    cmaster["expiry_category"] = cmaster.expiry_category.fillna("unresolved")
    files.append(_write(cmaster, "fo_reference/contract_master.parquet"))
    el = pit.eligibility_spells(pd.concat(futd, ignore_index=True), sessions)
    files.append(_write(el, "fo_reference/stock_eligibility_spells.csv"))
    rep["fo_reference"] = {"contracts": len(cmaster), "by_instrument": {k: int(v) for k, v in cmaster.instrument.value_counts().items()},
                           "expiry_category": {k: int(v) for k, v in et.expiry_category.value_counts().items()},
                           "lot_status": {k: int(v) for k, v in lots.lot_size_status.value_counts().items()},
                           "eligibility": {"symbols": int(el.symbol.nunique()), "spells": len(el), "current_at_cutoff": int((el.last_session == sessions[-1]).sum())}}

    # ---------------- 7C price coverage (prices are served by the loader; not duplicated on HF)
    pc = []
    for y in C.DATASETS["cm"]["years"]:
        px = ld.cm(f"{y}-01-01", min(f"{y}-12-31", lock["cutoff_date"]))
        pc.append({"year": y, "rows": len(px), "rows_factor_not_1": int((px.adjustment_factor != 1).sum()),
                   **{f"coverage:{k}": int(v) for k, v in px.adjustment_coverage_status.value_counts().items()},
                   "rows_with_quality_flags": int((px.quality_flags != "").sum())})
        del px
    files.append(_write(pd.DataFrame(pc), "prices/price_coverage_by_year.csv"))
    rep["loader_manifest"] = ld.manifest()
    rep["outputs"] = {os.path.relpath(f, OUT): sha(f) for f in files}
    os.makedirs(f"{OUT}/reports", exist_ok=True)
    json.dump(rep, open(f"{OUT}/reports/build_report.json", "w"), indent=1, default=str)
    files.append(f"{OUT}/reports/build_report.json")
    _commit(files, f"phase 7 ({RESEARCH_VERSION}): reference layer 7B-7F from lock {lock['lock_sha256'][:12]}")
    print(json.dumps({k: v for k, v in rep.items() if k not in ("loader_manifest", "outputs", "cm_rows_by_series_top")}, default=str)[:3000])


# ---------------------------------------------------------------------------------------------------------------- 7G
class T:
    """Test recorder: name, category, expected, actual, passed, evidence, severity."""
    def __init__(self):
        self.rows = []

    def add(self, name, cat, expected, actual, passed, evidence, severity="HIGH"):
        self.rows.append({"name": name, "category": cat, "expected": str(expected), "actual": str(actual), "passed": bool(passed),
                          "evidence": evidence, "severity": severity})

    def expect_raise(self, name, cat, exc, fn, evidence, severity="CRITICAL"):
        try:
            fn()
            self.add(name, cat, f"raises {exc.__name__}", "no error", False, evidence, severity)
        except exc as e:
            self.add(name, cat, f"raises {exc.__name__}", type(e).__name__, True, evidence, severity)
        except Exception as e:
            self.add(name, cat, f"raises {exc.__name__}", f"{type(e).__name__}: {str(e)[:160]}", False, evidence, severity)


def validate7():
    """7G executable tests on the locked real data + independent validation (own readers: pyarrow / csv, not the loader)."""
    import pyarrow.parquet as pq, shutil, copy
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from research import config as C, pit, loader as L, restrictions as R
    lock = load_lock()
    rev, cutoff = lock["hf_revision"], lock["cutoff_date"]
    fetch = _fetcher(rev)
    t = T()
    out = lambda rel: retry(hf_hub_download, hf_sync.repo_id(), f"{HFOUT}/{rel}", repo_type="dataset", token=hf_sync.api.token, cache_dir="/tmp/r7o", force_download=True)
    rd = lambda rel: pd.read_csv(out(rel), dtype=str, keep_default_na=False)

    # ---------------- loader integrity (on real files)
    body = json.dumps({k: v for k, v in lock.items() if k != "lock_sha256"}, indent=1, sort_keys=True)
    t.add("L1 input lock seal", "loader", "lock_sha256 matches content", "match" if hashlib.sha256(body.encode()).hexdigest() == lock["lock_sha256"] else "differs",
          hashlib.sha256(body.encode()).hexdigest() == lock["lock_sha256"], "research/7-1/manifests/input_lock.json")
    bad = []
    for p_, m in lock["files"].items():
        if sha(fetch(p_, m.get("revision", rev))) != m["sha256"]:   # per-file revision (7-1.1 register)
            bad.append(p_)
    t.add("L2 every locked file re-hashed", "loader", f"{len(lock['files'])} match", f"{len(lock['files']) - len(bad)} match, {len(bad)} differ", not bad, f"independent sha256 of every file at {rev[:12]}", "CRITICAL")
    tmp = "/tmp/r7tamper"
    os.makedirs(tmp, exist_ok=True)

    def tamper_fetch(path, revision=rev):
        src = fetch(path)
        if path == "cm_unified/cm_2010.parquet":
            dst = f"{tmp}/cm_2010.parquet"
            shutil.copyfile(src, dst)  # copyfile: do not inherit the cache blob's read-only mode
            with open(dst, "r+b") as fh:
                fh.seek(100)
                b_ = fh.read(1)
                fh.seek(100)
                fh.write(bytes([b_[0] ^ 1]))
            return dst
        return src
    ack = [L.Override("restriction:OI-CA-001", "validation", "phase7-validate")]
    try:
        _ok = L.ResearchLoader(lock, fetch).cm("2010-01-04", "2010-01-08")
        t.add("L0 untampered locked window loads", "loader", "rows > 0, dates inside window", len(_ok),
              len(_ok) > 0 and _ok.date.min() >= "2010-01-04" and _ok.date.max() <= "2010-01-08", "cm 2010-01-04..08 through the loader", "CRITICAL")
    except Exception as e:
        t.add("L0 untampered locked window loads", "loader", "rows > 0", f"{type(e).__name__}: {str(e)[:160]}", False, "cm 2010-01-04..08 through the loader", "CRITICAL")
    t.expect_raise("L3 one flipped byte is refused", "loader", L.HashMismatch, lambda: L.ResearchLoader(lock, tamper_fetch).cm("2010-01-01", "2010-01-10"), "copy of cm_2010.parquet with 1 bit changed")
    t.expect_raise("L4 L1 file refused for research", "loader", L.RefusedPath, lambda: L.ResearchLoader(lock, fetch).read_path("fo_unified/fo_2020.parquet"), "fo_unified contains quarantined rows")
    t.expect_raise("L5 request after cutoff refused", "loader", L.AfterCutoff, lambda: L.ResearchLoader(lock, fetch).cm("2026-01-01", "2026-12-31"), f"cutoff {cutoff}")
    lk = copy.deepcopy(lock)
    lk["files"]["cm_unified/cm_2026.parquet"]["sha256"] = "0" * 64
    lk = {k: v for k, v in lk.items() if k != "lock_sha256"}
    lk["lock_sha256"] = hashlib.sha256(json.dumps(lk, indent=1, sort_keys=True).encode()).hexdigest()
    t.expect_raise("L6 stale cm_adjusted refused", "loader", L.StaleDerived,
                   lambda: L.ResearchLoader(lk, fetch).cm("2026-01-01", "2026-01-10"), "lock names a different cm_unified 2026 hash than cm_adjusted was built from")
    t.expect_raise("L7 pre-2005 window needs acknowledgement", "loader", L.Restricted, lambda: L.ResearchLoader(lock, fetch).cm("2004-01-01", "2004-02-01"), "OI-CA-001")
    t.expect_raise("L8 integrity override refused", "loader", L.LoaderError, lambda: L.ResearchLoader(lock, fetch, overrides=[L.Override("hash_mismatch", "x", "y")]), "NON_OVERRIDABLE")

    # ---------------- independent recomputation: CA factors and raw = cm_unified (pyarrow reader, not the loader)
    fa = _rcsv(fetch(C.REFERENCE_FILES["adjustment_factors"]))
    st = fa.status.str.split("|").str[0]
    t.add("C1 factor table counts unchanged from 6C-2", "corporate_actions", "applied 1367, boundary 24, held 1",
          f"applied {int((fa.applied == 'True').sum())}, boundary {int((st == 'not_applied:boundary_inconsistent').sum())}, held {int(st.str.startswith('not_applied:held').sum())}",
          (fa.applied == "True").sum() == 1367 and (st == "not_applied:boundary_inconsistent").sum() == 24 and st.str.startswith("not_applied:held").sum() == 1,
          C.REFERENCE_FILES["adjustment_factors"], "CRITICAL")
    t.add("C2 factor table version", "corporate_actions", "6C-2 / stage1-parser-v2 only", f"{sorted(set(fa.version))} / {sorted(set(fa.parser_version))}",
          set(fa.version) == {"6C-2"} and set(fa.parser_version) == {"stage1-parser-v2"}, "adjustment_factors.csv", "CRITICAL")
    neq = fa[fa.status.str.contains("non_equity|debenture_or_preference")]
    t.add("C3 no factor from non-equity bonus", "corporate_actions", 0, int((neq.applied == "True").sum()), (neq.applied == "True").sum() == 0, "adjustment_factors.csv", "HIGH")
    worst, nrows, raw_bad = 0.0, 0, 0
    for y in C.YEARS:
        a = pq.read_table(fetch(C.DATASETS["cm_adjusted"]["pattern"].format(year=y)), columns=["date", "symbol", "series", "close", "adj_factor", "adj_close"]).to_pandas()
        u = pq.read_table(fetch(C.DATASETS["cm"]["pattern"].format(year=y)), columns=["date", "symbol", "series", "close"]).to_pandas()
        a["date"], u["date"] = a.date.astype(str).str[:10], u.date.astype(str).str[:10]
        f = pit.factor_product(fa, a[["symbol", "date"]])
        worst = max(worst, float(np.nanmax(np.abs(f - a.adj_factor.values))) if len(a) else 0.0)
        m = a.merge(u, on=["date", "symbol", "series"], how="outer", suffixes=("", "_u"), indicator=True)
        raw_bad += int((m._merge != "both").sum() + (~((m.close == m.close_u) | (m.close.isna() & m.close_u.isna()))).sum())
        nrows += len(a)
    t.add("C4 independent factor recomputation = cm_adjusted adj_factor", "corporate_actions", "max |diff| < 1e-12", f"{worst:.2e} over {nrows} rows", worst < 1e-12, "pit.factor_product vs cm_adjusted", "CRITICAL")
    t.add("C5 cm_adjusted raw close = cm_unified close", "corporate_actions", "0 differences", raw_bad, raw_bad == 0, "all 27 years, keys and close", "CRITICAL")

    # ---------------- point-in-time
    mt = rd("membership/index_membership.csv")
    nc = _rcsv(fetch(C.REFERENCE_FILES["nifty50_changes"]))
    inc = nc[nc.information_available_session != ""]
    first_sess = rd("universe/trading_sessions.csv").session.min()
    pre = inc[inc.effective_date < first_sess]
    inc_c = inc[inc.effective_date >= first_sess]
    late = inc_c[inc_c.information_available_session > inc_c.effective_date]
    t.add("P1 index changes known no later than effective date", "point_in_time", 0, len(late), late.empty,
          f"nifty50_changes_resolved.csv; {len(inc_c)} changes effective on or after the first CM session {first_sess}", "CRITICAL")
    pre_ok = bool((pre.information_available_session == first_sess).all()) and bool((pre.available_on_or_before_effective == "False").all())
    t.add("P1c changes effective before CM coverage are clamped, flagged, and only shape the starting membership", "point_in_time",
          "availability = first session and flagged False", f"{len(pre)} changes ({pre.effective_date.min() if len(pre) else '-'} to {pre.effective_date.max() if len(pre) else '-'})",
          pre_ok, "effective before any tradable session in the data, so no backtest can act on them early", "MEDIUM")
    early = inc[inc.information_available_session <= inc.announcement_date]
    t.add("P1b availability is after the announcement day", "point_in_time", 0, len(early), early.empty, "next-session rule", "HIGH")
    dm = pd.read_parquet(out("membership/nifty50_daily_members.parquet"))
    sizes = dm.groupby("date").size()
    t.add("P2 Nifty 50 size every session", "point_in_time", "50 (51 on documented temporary-inclusion days)", dict(sizes.value_counts()), set(sizes.unique()) <= {50, 51}, "nifty50_daily_members.parquet", "HIGH")
    cur = _rcsv(fetch("repair/06b_audit/probe/niftyindices_nifty50_current.csv"))
    symcol = [c for c in cur.columns if c.strip().lower() == "symbol"][0]
    last = set(dm[dm.date == dm.date.max()].symbol)
    t.add("P2b membership never uses the current list for the past", "point_in_time", "past sessions differ from today's list",
          f"sessions whose members equal today's list: {int((dm.groupby('date').symbol.agg(lambda s: set(s) == set(cur[symcol].str.strip()))).sum())} of {sizes.size}",
          dm.groupby("date").symbol.agg(lambda s: set(s) == set(cur[symcol].str.strip())).mean() < 0.5, "daily members vs niftyindices current list", "HIGH")
    ev = rd("ca_events/ca_events.csv")
    leaks = 0
    for d in ["2005-06-30", "2010-03-31", "2015-09-30", "2020-12-31", cutoff]:
        leaks += int((pit.events_known_as_of(ev, d).ex_date > d).sum())
    t.add("P3 CA as-of query returns no event after the date", "point_in_time", 0, leaks, leaks == 0, "5 query dates", "CRITICAL")
    t.add("P3b no CA announcement timestamps invented", "point_in_time", 0, int((ev.announcement_date != "").sum() + (ev.available_timestamp != "").sum()),
          (ev.announcement_date == "").all() and (ev.available_timestamp == "").all(), "ca_events.csv", "HIGH")
    ld = L.ResearchLoader(lock, fetch, overrides=ack, run_id="validate7")
    px = ld.cm("2015-01-01", "2015-06-30")
    t.add("P4 price query has no row after its end date", "point_in_time", 0, int((px.date > "2015-06-30").sum()), (px.date <= "2015-06-30").all(), "loader.cm", "CRITICAL")
    t.add("P4b adjusted series labelled retrospective Stage 1", "point_in_time", "adjustment_version 6C-2 on every row", sorted(set(px.adjustment_version)), set(px.adjustment_version) == {"6C-2"}, "loader.cm", "HIGH")
    lots = rd("fo_reference/lot_sizes.csv")
    t.add("P5 lot status verified only where NSE published", "point_in_time", "verified_published iff method=published",
          int(((lots.lot_size_status == "verified_published") != (lots.method == "published")).sum()), ((lots.lot_size_status == "verified_published") == (lots.method == "published")).all(), "lot_sizes.csv", "HIGH")
    bad_rng = int((lots.from_date > lots.to_date).sum())
    t.add("P5b lot ranges are well formed (lot in force = range containing the date)", "point_in_time", 0, bad_rng, bad_rng == 0, "lot_sizes.csv", "MEDIUM")
    el = rd("fo_reference/stock_eligibility_spells.csv")
    t.add("P6 eligibility usable only from first observed session", "point_in_time", "available_for_signal_from == first_session",
          int((el.available_for_signal_from != el.first_session).sum()), (el.available_for_signal_from == el.first_session).all(), "stock_eligibility_spells.csv", "HIGH")
    sp = rd("security_master/symbol_spells.csv")
    cont = _rcsv(fetch(C.REFERENCE_FILES["symbol_continuity"]))
    sess_all = rd("universe/trading_sessions.csv").session.tolist()
    s_pos = {d: i for i, d in enumerate(sess_all)}
    fut = 0
    for r in sp.itertuples():
        i = s_pos.get(r.valid_from)
        if i:
            if pit.resolve(sp, r.symbol, sess_all[i - 1]) == r.security_id:
                fut += 1
    t.add("P7 resolver never maps a symbol to its security before the symbol's first valid session", "point_in_time", 0, fut, fut == 0, f"{len(sp)} symbol spells", "HIGH")

    # ---------------- survivorship
    spells = rd("universe/cm_universe_spells.csv")
    eqlist = _rcsv(fetch("repair/06b_audit/probe/nse_equity_list.csv"))
    current = set(eqlist.iloc[:, 0].str.strip())
    d0 = "2005-01-03"
    life = spells[(spells.first_observed <= d0) & (spells.last_observed >= d0)]
    gone = sorted(set(life.symbol) - current)
    t.add("S1 past universe includes securities absent from today's list", "survivorship", "> 0", len(gone), len(gone) > 0, f"in-life symbols on {d0} not in current NSE equity list", "CRITICAL")
    dl_ = _rcsv(fetch(C.REFERENCE_FILES["nse_delisted"]))
    dsyms = set(dl_.Symbol.str.strip()) & set(spells.symbol)
    tagged = set(spells[spells.end_reason == "nse_delisted_list"].symbol)
    t.add("S2 delisted securities kept and tagged", "survivorship", f"{len(dsyms)} observed delisted symbols kept", len(dsyms & set(spells.symbol)),
          dsyms <= set(spells.symbol) and len(dsyms - tagged - set(cont.old_symbol)) == 0, "nse_delisted.csv", "HIGH")
    removed = set(mt.symbol) - set(cur[symcol].str.strip())
    t.add("S3 Nifty 50 history includes removed members", "survivorship", "> 0", len(removed), len(removed) > 0, "index_membership.csv vs current list", "HIGH")
    sm = rd("security_master/security_master.csv")
    sid = dict(zip(sm.symbol, sm.security_id))
    both = [(r.old_symbol, r.new_symbol) for r in cont[cont.status.str.startswith("linked")].itertuples() if r.old_symbol in sid and r.new_symbol in sid]
    split_ = sum(sid[a] != sid[b] for a, b in both)
    t.add("S4 renamed securities keep one security_id", "survivorship", 0, f"{split_} of {len(both)} linked pairs split", split_ == 0, "security_master.csv", "HIGH")
    exited = el.groupby("symbol").last_session.max()
    t.add("S5 F&O history includes exited stocks", "survivorship", "> 0", int((exited < cutoff).sum()), (exited < cutoff).sum() > 0, "stock_eligibility_spells.csv", "HIGH")
    obs_n = set()
    for y in C.YEARS:
        u = pq.read_table(fetch(C.DATASETS["cm"]["pattern"].format(year=y)), columns=["date", "symbol", "series"]).to_pandas()
        u = u[u.series.isin(C.DEFAULT_SERIES) & (u.date.astype(str).str[:10] <= cutoff)]
        obs_n |= set(zip(u.symbol, u.series))
    t.add("S6 no security silently dropped from the universe", "survivorship", len(obs_n), len(spells), len(obs_n) == len(spells) and set(zip(spells.symbol, spells.series)) == obs_n,
          "every CM EQ/BE/BZ symbol-series has a spell", "CRITICAL")

    # ---------------- snapshot freshness up to the cutoff, and quarantine disjointness
    for ds, l1 in (("fo", "fo_unified/fo_2026.parquet"), ("delivery", "delivery_unified/delivery_2026.parquet")):
        a = pq.read_table(fetch(C.DATASETS[ds]["pattern"].format(year=2026)), columns=["date"]).to_pandas()
        b = pq.read_table(retry(hf_hub_download, hf_sync.repo_id(), l1, repo_type="dataset", token=hf_sync.api.token, revision=rev, cache_dir="/tmp/r7c"), columns=["date"]).to_pandas()
        na, nb = int((a.date.astype(str).str[:10] <= cutoff).sum()), int((b.date.astype(str).str[:10] <= cutoff).sum())
        t.add(f"D1 {ds} clean 2026 not stale up to cutoff", "loader", f"{nb} (L1 rows to cutoff)", na, na == nb, f"{l1} vs clean, dates <= {cutoff}", "HIGH")
    fq = _rcsv(fetch(C.REFERENCE_FILES["fo_quarantine"]))
    hit = 0
    for y in sorted(set(fq.date.str[:4].astype(int))):
        c = pq.read_table(fetch(C.DATASETS["fo"]["pattern"].format(year=y)), columns=["date", "instrument", "symbol", "expiry", "strike", "option_type", "raw_line", "source_path"]).to_pandas()
        k = set(zip(c.source_path.astype(str), c.raw_line.astype(str)))
        hit += sum((p_, str(int(float(l_)))) in k or (p_, l_) in k for p_, l_ in zip(fq.source_path, fq.raw_line))
    t.add("D2 F&O quarantined rows absent from the approved layer", "loader", 0, hit, hit == 0, "quarantine_log raw lines vs fo_clean raw lines", "CRITICAL")

    # ---------------- research query test (restriction engine + loader + manifest)
    oi = rd("open_items/research_open_items.csv")
    req = dict(research_types=["cross_sectional_equity", "index_membership_universe"], datasets=["cm_adjusted", "nifty50_membership"],
               start="2010-01-01", end="2015-12-31", indices=["NIFTY 50"])
    res = R.evaluate(req, oi)
    q = ld.cm("2010-01-01", "2015-12-31", symbols=sorted(set(dm[(dm.date >= "2010-01-01") & (dm.date <= "2015-12-31")].symbol)))
    sess = sorted(set(dm.date))
    mem_pairs = set(zip(dm.date, dm.symbol))
    q = q[[(d, s) in mem_pairs for d, s in zip(q.date, q.symbol)]]
    r_ = pit.returns(q[q.series == "EQ"], sess)
    t.add("Q1 Nifty 50 2010-2015 adjusted returns query", "research_query", "APPROVED_WITH_WARNINGS, rows returned, every non-usable return explained",
          f"{res['outcome']}; rows {len(q)}; status {dict(r_.return_status.value_counts())}",
          res["outcome"] == "APPROVED_WITH_WARNINGS" and len(q) > 0 and r_.ret.notna().sum() > 0 and r_.return_status.notna().all(), "restriction engine + loader + pit.returns", "HIGH")
    for name, rq, want in (("Q2 Nifty Bank membership universe", dict(req, indices=["NIFTY BANK"]), "BLOCKED"),
                           ("Q3 CA announcement signal", dict(req, research_types=["event_study_corporate_action"], uses_ca_event_signals=True), "BLOCKED"),
                           ("Q4 pre-2005 without acknowledgement", dict(req, start="2002-01-01"), "RESTRICTED"),
                           ("Q5 unaudited dataset", dict(req, datasets=["cm_adjusted", "fpi"]), "RESTRICTED")):
        got = R.evaluate(rq, oi)["outcome"]
        t.add(name, "research_query", want, got, got == want, "restriction engine", "HIGH")

    # ---------------- K1: return-level exclusions on the standard loader path (real data)
    k1 = rd("returns/return_exclusions.csv")
    k1["applies"] = k1.applies == "True"
    # independent count of source events with the csv module (not pit / not the loader)
    def _csv_rows(path_):
        lp_ = fetch(path_)
        enc = "utf-8"
        try:
            open(lp_, encoding="utf-8").read()
        except UnicodeDecodeError:
            enc = "latin-1"
        return list(csv.DictReader(open(lp_, encoding=enc, newline="")))
    fac_rows = _csv_rows(C.REFERENCE_FILES["adjustment_factors"])
    want = {"OI-CA-002": [r_ for r_ in fac_rows if r_["status"].startswith("not_applied:held_pending_review")],
            "OI-CA-003": [r_ for r_ in fac_rows if r_["status"].startswith("not_applied:boundary_inconsistent")],
            "OI-CA-004": [r_ for r_ in fac_rows if re.match(r"not_applied:unparsed:(no_stage1_ratio_in_text|fv_change_values_not_found|spl_abbreviation_without_face_values)", r_["status"])],
            "OI-CA-009": _csv_rows(C.REFERENCE_FILES["candidate_unrecorded_ca"])}
    acc = {}
    for iss, rows_ in want.items():
        keys = {(r_["symbol"], r_.get("ex_date", r_.get("date"))[:10]) for r_ in rows_}
        sub = k1[k1.issue_id == iss]
        got_ = set(zip(sub.event_symbol, sub.source_evidence.str.extract(r"(?:ex_date |\s)(\d{4}-\d{2}-\d{2})")[0]))
        acc[iss] = (len(keys), len(keys - got_))
    t.add("K1-00 every registered event is in the return-exclusion table", "k1", "0 missing per issue",
          {k: f"{v[0]} events, {v[1]} missing" for k, v in acc.items()}, all(v[1] == 0 for v in acc.values()),
          "adjustment_factors.csv and candidate file read with csv module vs returns/return_exclusions.csv", "CRITICAL")
    ldk = L.ResearchLoader(lock, fetch, overrides=ack, run_id="validate7-k1")
    # full agreement: every applicable table row is excluded by loader.returns() for its year, and nothing else is
    ap = k1[k1.applies]
    mism, checked, extra = [], 0, 0
    for y in sorted(set(ap.return_end_date.str[:4])):
        part = ap[ap.return_end_date.str[:4] == y]
        syms = sorted(set(part.symbol))
        start_ = part.previous_observation_date.min()   # long gaps: start where the earliest interval starts
        rr = ldk.returns(start_, min(f"{y}-12-31", cutoff), series=list(C.DEFAULT_SERIES) + ["SM", "ST"], symbols=syms)   # 7-1.2 table covers SM/ST
        rr = rr[rr.date.str[:4] == y]
        hit = set(zip(rr[rr.return_exclusions != ""].symbol, rr[rr.return_exclusions != ""].series, rr[rr.return_exclusions != ""].prev_date, rr[rr.return_exclusions != ""].date))
        tab = set(zip(part.symbol, part.series, part.previous_observation_date, part.return_end_date))
        miss = tab - hit
        mism += [f"missing {x}" for x in sorted(miss)]
        extra += len(hit - tab)
        checked += len(tab)
    t.add("K1-01 loader applies every applicable table exclusion and no other", "k1", f"{len(ap)} applied, 0 missing, 0 extra",
          f"{checked} checked, {len(mism)} missing, {extra} extra", checked == len(ap) and not mism and extra == 0,
          "loader.returns() per year vs returns/return_exclusions.csv; " + "; ".join(mism[:5]), "CRITICAL")
    def _one(iss):
        x = ap[ap.issue_id == iss].sort_values("return_end_date")
        return None if x.empty else x.iloc[0]
    for code, iss, label in (("K1-02", "OI-CA-003", "boundary-rejected event excludes the affected symbol's return"),
                             ("K1-04", "OI-CA-004", "unparsed event excludes the interval containing its ex-date"),
                             ("K1-05", "OI-CA-002", "VEDL 2008 held event excludes the return across 2008-08-08"),
                             ("K1-06", "OI-CA-009", "candidate unrecorded event excludes the registered symbol-series return")):
        e = _one(iss)
        if e is None:
            t.add(f"{code} {label}", "k1", "an applicable event", "none applicable", False, "returns/return_exclusions.csv", "HIGH")
            continue
        l2 = L.ResearchLoader(lock, fetch, overrides=ack, run_id=f"validate7-{code}")
        rr = l2.returns(e.previous_observation_date, e.return_end_date, symbols=[e.symbol])
        row = rr[(rr.series == e.series) & (rr.date == e.return_end_date)]
        okk = len(row) == 1 and iss in row.return_exclusions.iloc[0] and (row.return_status.iloc[0] == f"excluded:{iss}" or not row.return_status.iloc[0].startswith("ok"))
        extra_ok = True
        if iss == "OI-CA-002":
            vd = ap[ap.issue_id == iss]
            extra_ok = set(vd.symbol) <= {"SESAGOA", "SSLT", "VEDL"} and (vd.event_date == "2008-08-08").all()
        if iss == "OI-CA-009":
            other = rr[(rr.date == e.return_end_date) & (rr.series != e.series)]
            extra_ok = (other.return_exclusions.str.contains("OI-CA-009") == False).all()
        t.add(f"{code} {label}", "k1", f"excluded:{iss} on {e.symbol} {e.series} {e.previous_observation_date}..{e.return_end_date}",
              f"{row.return_status.iloc[0] if len(row) else 'no row'} / {row.return_exclusions.iloc[0] if len(row) else ''}",
              okk and extra_ok, e.source_evidence[:160], "HIGH")
        if code == "K1-02":
            # K1-03: an unrelated symbol with a return ending the same day is not excluded
            l3 = L.ResearchLoader(lock, fetch, overrides=ack, run_id="validate7-K1-03")
            aff = set(k1[(k1.event_date > f"{int(e.return_end_date[:4]) - 3}") & (k1.event_date <= e.return_end_date)].symbol)
            day = l3.returns(e.previous_observation_date, e.return_end_date)
            un = day[(day.date == e.return_end_date) & ~day.symbol.isin(aff)]
            t.add("K1-03 the same event does not exclude unrelated symbols", "k1", "0 unrelated returns excluded on the event day",
                  f"{int((un.return_exclusions != '').sum())} of {len(un)}", len(un) > 0 and (un.return_exclusions == "").all(), f"all symbols on {e.return_end_date}", "CRITICAL")
            # K1-07 multi-session; K1-08 prices unchanged; K1-09 run manifest
            v, why = l2.multi_session_return(rr, e.symbol, e.series, e.previous_observation_date, e.return_end_date)
            t.add("K1-07 multi-session return is unusable when a component is excluded", "k1", "None, reason excluded", f"{v} / {why}",
                  v is None and "excluded" in why, e.exclusion_id, "HIGH")
            px = l2.cm(e.previous_observation_date, e.return_end_date, symbols=[e.symbol])
            mm = px.merge(rr, on=["symbol", "series", "date"], suffixes=("", "_r"))
            same_ = len(mm) == len(px) == len(rr) and all(((mm[c] == mm[c + "_r"]) | (mm[c].isna() & mm[c + "_r"].isna())).all()
                                                          for c in ("raw_open", "raw_close", "adjusted_open", "adjusted_close"))
            t.add("K1-08 prices remain available and unchanged", "k1", "returns() rows = cm() rows, prices equal", f"{len(rr)} vs {len(px)} rows, equal={same_}",
                  same_, "loader.cm vs loader.returns", "CRITICAL")
            mf = l2.manifest()
            t.add("K1-09 exclusion appears in the run manifest", "k1", "return_exclusion and multi_session_return_exclusion recorded",
                  {k: v for k, v in mf["exclusions_by_operation"].items() if v},
                  mf["exclusions_by_operation"]["return_exclusion"] >= 1 and mf["exclusions_by_operation"]["multi_session_return_exclusion"] >= 1
                  and any(x["status"] == "applied" and x["event_id"] == e.event_id for x in mf["return_exclusion_log"]), "loader.manifest()", "CRITICAL")
    import inspect
    t.add("K1-10 standard path has no switch to turn exclusions off", "k1", "no exclusion parameter on ResearchLoader.returns",
          list(inspect.signature(L.ResearchLoader.returns).parameters), not any("exclu" in p_ for p_ in inspect.signature(L.ResearchLoader.returns).parameters),
          "research/loader.py", "HIGH")

    # Q1 again on the standard path; before/after per row
    lq = L.ResearchLoader(lock, fetch, overrides=ack, run_id="validate7-Q1b")
    members = sorted(set(dm[(dm.date >= "2010-01-01") & (dm.date <= "2015-12-31")].symbol))
    new = lq.returns("2010-01-01", "2015-12-31", series=("EQ",), symbols=members, universe=mem_pairs)
    oldr = r_.copy()
    k_ = ["symbol", "series", "date"]
    ba = oldr[k_ + ["prev_date", "ret", "return_status"]].merge(new[k_ + ["prev_date", "ret", "return_status", "return_exclusions"]], on=k_, how="outer",
                                                                 suffixes=("_before", "_after"), indicator=True)
    diff = ba[(ba._merge != "both") | (ba.return_status_before != ba.return_status_after) |
              ~(((ba.ret_before - ba.ret_after).abs() < 1e-15) | (ba.ret_before.isna() & ba.ret_after.isna()))].copy()
    def _why(x):
        if x["_merge"] != "both":
            return "UNEXPLAINED: row only on one side"
        if x["return_status_before"] == "ok" and str(x["return_status_after"]).startswith("excluded:") and x["return_exclusions"]:
            return "K1 exclusion " + x["return_exclusions"]
        return "UNEXPLAINED"
    diff["explanation"] = [_why(x) for x in diff.to_dict("records")] if len(diff) else []
    os.makedirs(f"{OUT}/validation", exist_ok=True)
    diff.drop(columns="_merge").sort_values(k_).to_csv(f"{OUT}/validation/k1_q1_before_after.csv", index=False, lineterminator="\n")
    unexpl = int(diff.explanation.str.startswith("UNEXPLAINED").sum()) if len(diff) else 0
    res_new = R.evaluate(req, rd("open_items/research_open_items.csv"))
    promised = {x["issue_id"] for x in res_new["reasons"] if "EXCLUDE_RETURNS" in str(x["action"])}
    applied_iss = {x["issue_id"] for x in lq.manifest()["return_exclusion_log"] if x["status"] == "applied"}
    q1_tab = ap[ap.symbol.isin(members) & (ap.series == "EQ") & (ap.previous_observation_date >= "2010-01-01") & (ap.return_end_date <= "2015-12-31")]
    q1_tab = q1_tab[[(d, s_) in mem_pairs and (p0, s_) in mem_pairs for d, s_, p0 in zip(q1_tab.return_end_date, q1_tab.symbol, q1_tab.previous_observation_date)]]
    got_q1 = set(zip(new[new.return_exclusions != ""].symbol, new[new.return_exclusions != ""].date))
    t.add("Q1b Nifty 50 2010-2015 returns on the standard path, before/after explained", "research_query",
          "every changed return explained by a K1 exclusion",
          f"usable before {int((oldr.return_status == 'ok').sum())}, after {int((new.return_status == 'ok').sum())}; changed {len(diff)}; unexplained {unexpl}",
          unexpl == 0 and len(new) == len(oldr), "validation/k1_q1_before_after.csv", "CRITICAL")
    t.add("K1-11 restriction engine and returned data agree (Q1)", "k1", "applied issues within promised issues; every table row in the Q1 universe applied",
          f"promised {sorted(promised & set(want))}; applied {sorted(applied_iss)}; table rows in universe {len(q1_tab)}, applied {len(set(zip(q1_tab.symbol, q1_tab.return_end_date)) & got_q1)}",
          applied_iss <= promised and set(zip(q1_tab.symbol, q1_tab.return_end_date)) <= got_q1, "restriction engine + loader.returns + return_exclusions.csv", "CRITICAL")
    k1_summary = {"q1_before_usable": int((oldr.return_status == "ok").sum()), "q1_after_usable": int((new.return_status == "ok").sum()),
                  "q1_rows": len(new), "q1_changed": len(diff), "q1_unexplained": unexpl,
                  "q1_status_before": {k: int(v) for k, v in oldr.return_status.value_counts().items()},
                  "q1_status_after": {k: int(v) for k, v in new.return_status.value_counts().items()},
                  "q1_exclusions_by_issue": {k: int(v) for k, v in pd.Series([x["issue_id"] for x in lq.manifest()["return_exclusion_log"] if x["status"] == "applied"]).value_counts().items()},
                  "q1_not_applied": [x for x in lq.manifest()["return_exclusion_log"] if x["status"] != "applied"][:200]}

    v12 = _validate712(t, lock, fetch, ack, k1, rd, L, C, pit)
    df = pd.DataFrame(t.rows)
    os.makedirs(f"{OUT}/validation", exist_ok=True)
    df.to_csv(f"{OUT}/validation/phase7_tests.csv", index=False)
    man = ld.manifest()
    json.dump({"tests": len(df), "passed": int(df.passed.sum()), "failed": df[~df.passed].name.tolist(), "hf_revision": rev, "cutoff": cutoff,
               "lock_sha256": lock["lock_sha256"], "runner_commit": os.environ.get("GITHUB_SHA", ""), "query_manifest": man,
               "query_restriction_result": res, "k1": k1_summary, "v712": v12}, open(f"{OUT}/validation/phase7_tests_summary.json", "w"), indent=1, default=str)
    _commit([f"{OUT}/validation/phase7_tests.csv", f"{OUT}/validation/phase7_tests_summary.json", f"{OUT}/validation/k1_q1_before_after.csv",
             f"{OUT}/validation/k1_table_7-1.1_vs_7-1.2.csv"],
            f"phase 7 ({RESEARCH_VERSION}): executable tests and validation")
    print(json.dumps({"tests": len(df), "passed": int(df.passed.sum()), "failed": df[~df.passed].name.tolist()}))


def _validate712(t, lock, fetch, ack, k1, rd, L, C, pit):
    """7-1.2 real-data tests (V12-xx). Expected values come from the 7-1.1 outputs and the base lock, not from the code under test."""
    from research import open_items_spec as SP, access_policy as AP
    base = load_lock(BASE_VERSION)
    o711 = lambda rel: retry(hf_hub_download, hf_sync.repo_id(), f"research/{BASE_VERSION}/{rel}", repo_type="dataset", token=hf_sync.api.token, cache_dir="/tmp/r7b")
    r711 = lambda rel: pd.read_csv(o711(rel), dtype=str, keep_default_na=False)
    res = {}
    # V12-01 cutoff and base inputs unchanged
    t.add("V12-01 cutoff not advanced", "v712", f"{base['cutoff_date']} (= base) and 2026-12-04", lock["cutoff_date"],
          lock["cutoff_date"] == base["cutoff_date"] == "2026-12-04", "input_lock.json vs base lock", "CRITICAL")
    changed = [k for k in base["files"] if lock["files"].get(k) != base["files"][k]]
    added = sorted(set(lock["files"]) - set(base["files"]))
    t.add("V12-02 every base input unchanged (raw files, factors, continuity, lots)", "v712", f"{len(base['files'])} identical; added = register + 3 evidence files",
          f"{len(changed)} changed; added {added}", not changed and len(added) == 4, "input_lock.json vs base lock", "CRITICAL")
    # V12-03 GATECH / STAMPEDE
    lg = L.ResearchLoader(lock, fetch, overrides=ack, run_id="validate7-V12-03")
    px = lg.cm("2016-07-01", "2023-12-31", symbols=["GATECH", "STAMPEDE"])
    fa = lg.table("adjustment_factors")
    g = fa[(fa.symbol == "GATECH") & (fa.ex_date == "2017-01-10")]
    raw = pd.concat([lg._parquet("cm", y, ["date", "symbol", "series", "close"]) for y in range(2016, 2024)])
    raw = raw[raw.symbol.isin(["GATECH", "STAMPEDE"])]
    mm = px.merge(raw, on=["date", "symbol", "series"])
    ok3 = len(g) == 1 and g.applied.iloc[0] == "False" and (px.adjustment_factor == 1.0).all() and len(mm) == len(px) and (mm.raw_close == mm.close).all()
    t.add("V12-03 GATECH factor not applied; STAMPEDE and GATECH prices unchanged", "v712", "applied False; factor 1 on every row; raw = cm_unified",
          f"applied {g.applied.tolist()}; rows {len(px)}; factor!=1 {int((px.adjustment_factor != 1).sum())}; raw equal {bool((mm.raw_close == mm.close).all())}",
          ok3, "adjustment_factors.csv; cm_adjusted 2016-2023; cm_unified", "CRITICAL")
    rr = lg.returns("2017-01-01", "2017-01-31", symbols=["STAMPEDE"])
    st = rr[(rr.series == "EQ") & (rr.prev_date < "2017-01-10") & (rr.date >= "2017-01-10")]
    ev = lg.return_exclusion_events()
    ms = ev[(ev.event_symbol == "GATECH") & (ev.symbol == "STAMPEDE")].mapping_status.tolist()
    mev = ev[(ev.event_symbol == "GATECH") & (ev.symbol == "STAMPEDE")].mapping_evidence.tolist()
    t.add("V12-04 K1-2 excludes the STAMPEDE return across 2017-01-10 without joining histories", "v712",
          "excluded:OI-CA-003; mapping shared_isin_not_continuous; STAMPEDE CM ISIN = INE224E01028 on both sides of the event; GATECH has no 2017 rows",
          f"{st.return_status.tolist()} {ms} {mev}; GATECH rows in 2017: {int(((px.symbol == 'GATECH') & (px.date < '2018-01-01')).sum())}",
          len(st) == 1 and st.return_status.iloc[0] == "excluded:OI-CA-003" and ms == ["shared_isin_not_continuous"]
          and mev and mev[0].count("INE224E01028") >= 3
          and not ((px.symbol == "GATECH") & (px.date < "2018-01-01")).any(), "loader.returns + return_exclusion_events", "CRITICAL")
    # V12-05 K1 symbol set = factor apply_symbols for every unapplied K1 event
    cont = lg.table("symbol_continuity")
    root = pit.linked_root(cont)
    bad5 = []
    for r_ in fa[fa.status.str.contains("|".join(p_ for _, p_, _ in pit.K1_FACTOR_ISSUES), regex=True)].to_dict("records"):
        want = set(x for x in r_["apply_symbols"].split("|") if x) | {r_["symbol"]}
        got = ev[(ev.event_symbol == r_["symbol"]) & (ev.event_date == (r_["ex_session"] or r_["ex_date"]))]
        if set(got.symbol) != want or (r_["isin"] and (got.mapping_status == "mapping_unestablished").any()):
            bad5.append(f"{r_['symbol']} {r_['ex_date']}")
    t.add("V12-05 return exclusions and factor application use the same symbols", "v712", "0 events where K1 symbols differ from apply_symbols",
          f"{len(bad5)} {bad5[:5]}", not bad5, "adjustment_factors.csv vs return_exclusion_events()", "CRITICAL")
    # V12-06 no K1 exclusion lost vs 7-1.1; every new one explained
    k711 = r711("returns/return_exclusions.csv")
    a11 = set(k711[k711.applies == "True"].exclusion_id)
    k1s = k1.assign(applies=k1.applies.astype(str))
    a12 = set(k1s[k1s.applies == "True"].exclusion_id)
    new_ = k1s[k1s.exclusion_id.isin(a12 - a11)]
    def _why(x):
        if x["series"] in ("SM", "ST"):
            return "7-1.2 table covers SM/ST series (loader already applied them on request)"
        if x["mapping_status"] == "shared_isin_not_continuous":
            return "K1-2: symbol joined to the event by 6C-2 through a shared CM ISIN"
        return "UNEXPLAINED"
    new_ = new_.assign(change="added", explanation=[_why(x) for x in new_.to_dict("records")])
    lost = k711[k711.exclusion_id.isin(a11 - a12)].assign(change="lost", explanation="UNEXPLAINED")
    cmp_tab = pd.concat([new_, lost], ignore_index=True)
    os.makedirs(f"{OUT}/validation", exist_ok=True)
    cmp_tab.to_csv(f"{OUT}/validation/k1_table_7-1.1_vs_7-1.2.csv", index=False, lineterminator="\n")
    unex = int(cmp_tab.explanation.str.startswith("UNEXPLAINED").sum()) if len(cmp_tab) else 0
    t.add("V12-06 no K1 exclusion lost; every added exclusion explained", "v712", "0 lost, 0 unexplained",
          f"7-1.1 applied {len(a11)}, 7-1.2 applied {len(a12)}; added {len(new_)}; lost {len(lost)}; unexplained {unex}",
          len(lost) == 0 and unex == 0, "validation/k1_table_7-1.1_vs_7-1.2.csv", "CRITICAL")
    res["k1_table"] = {"applied_711": len(a11), "applied_712": len(a12), "added": len(new_), "lost": len(lost),
                       "added_by_explanation": {k: int(v) for k, v in new_.explanation.value_counts().items()}}
    # V12-07 SME: every SM/ST candidate applies only on its series; EQ/BE/BZ requests unaffected
    sme = k1s[k1s.series.isin(["SM", "ST"]) & (k1s.applies == "True")]
    bad7 = []
    for e_ in sme.drop_duplicates("exclusion_id").to_dict("records"):   # every SM/ST exclusion (no sample cap)
        l7 = L.ResearchLoader(lock, fetch, overrides=ack, run_id="validate7-V12-07")
        a_ = l7.returns(e_["previous_observation_date"], e_["return_end_date"], series=[e_["series"]], symbols=[e_["symbol"]])
        b_ = l7.returns(e_["previous_observation_date"], e_["return_end_date"], symbols=[e_["symbol"]])
        hit = a_[(a_.date == e_["return_end_date"]) & a_.return_exclusions.str.contains(e_["issue_id"])]
        if len(hit) != 1 or (b_.return_exclusions != "").any():
            bad7.append(e_["exclusion_id"])
    t.add("V12-07 SME (SM/ST) exclusions applied when requested, never to EQ/BE/BZ", "v712", "every SM/ST exclusion checked; 0 problems",
          f"{len(sme)} SM/ST exclusions; checked {len(sme)}; problems {len(bad7)} {bad7[:3]}", len(sme) > 0 and not bad7,
          "returns/return_exclusions.csv SM/ST rows vs loader.returns", "HIGH")
    # V12-08 factor links outside continuity: listed, factors unchanged
    ufl = rd("corporate_actions/factor_links_outside_continuity.csv")
    rec = pit.unapproved_factor_links(fa, cont)
    t.add("V12-08 every factor link outside approved continuity is listed", "v712", f"{len(rec)} pairs (recomputed)",
          f"{len(ufl)} listed; applied {int((ufl.applied == 'True').sum())}", len(ufl) == len(rec) and set(zip(ufl.event_symbol, ufl.extra_symbol)) == set(zip(rec.event_symbol, rec.extra_symbol)),
          "corporate_actions/factor_links_outside_continuity.csv vs pit.unapproved_factor_links", "HIGH")
    # V12-09 lots: stored lot table identical to 7-1.1; 57 discrepancies registered
    ld_ = rd("fo_reference/lot_discrepancies.csv")
    same_lots = sha(o711("fo_reference/lot_sizes.csv")) == sha(retry(hf_hub_download, hf_sync.repo_id(), f"{HFOUT}/fo_reference/lot_sizes.csv", repo_type="dataset", token=hf_sync.api.token, cache_dir="/tmp/r7o", force_download=True))
    cmpn = lg.table("lot_nse_comparisons")
    t.add("V12-09 no lot value replaced; every dated discrepancy registered with a cause", "v712",
          f"lot_sizes.csv identical to 7-1.1; {int((cmpn.result == 'discrepancy').sum())} rows; causes in the allowed set",
          f"identical {same_lots}; {len(ld_)} rows; causes {ld_.cause.value_counts().to_dict()}",
          same_lots and len(ld_) == int((cmpn.result == "discrepancy").sum()) and set(ld_.cause) <= set(pit.LOT_DISCREPANCY_CAUSES), "fo_reference/lot_discrepancies.csv", "CRITICAL")
    res["lots"] = ld_.cause.value_counts().to_dict()
    # V12-10 universe statuses unchanged; evidence only attached
    same_u = sha(o711("universe/cm_universe_nontraded_days.parquet")) == sha(retry(hf_hub_download, hf_sync.repo_id(), f"{HFOUT}/universe/cm_universe_nontraded_days.parquet", repo_type="dataset", token=hf_sync.api.token, cache_dir="/tmp/r7o", force_download=True))
    aev = rd("universe/absence_evidence.csv")
    t.add("V12-10 universe statuses unchanged; evidence attached without reclassification", "v712", "nontraded_days identical to 7-1.1; evidence rows keep absent_unknown_reason",
          f"identical {same_u}; evidence rows {len(aev)}; classifications {sorted(set(aev.classification))}",
          same_u and set(aev.classification) <= {"absent_unknown_reason"}, "universe/absence_evidence.csv", "CRITICAL")
    res["universe_evidence"] = aev.evidence_class.value_counts().to_dict()
    # V12-11 register: every status change documented; nothing removed
    o_old, o_new = r711("open_items/research_open_items.csv"), rd("open_items/research_open_items.csv")
    so, sn = dict(zip(o_old.issue_id, o_old.current_status)), dict(zip(o_new.issue_id, o_new.current_status))
    undoc = [i for i in so if i in sn and so[i] != sn[i] and SP.STATUS_CHANGES.get(i, (None, None))[:2] != (so[i], sn[i])]
    removed = sorted(set(so) - set(sn))
    added_ = sorted(set(sn) - set(so))
    t.add("V12-11 every register status change documented; no item removed", "v712", f"0 undocumented; 0 removed; added {sorted(SP.NEW_ITEMS)}",
          f"undocumented {undoc}; removed {removed}; added {added_}", not undoc and not removed and added_ == sorted(SP.NEW_ITEMS),
          "open_items 7-1.1 vs 7-1.2", "CRITICAL")
    miss = [r_["issue_id"] for r_ in o_new.to_dict("records") if not all(r_.get(k) for k in ("description", "root_cause", "materiality", "current_status",
                                                                                         "exclusion_policy", "resolution_criteria", "owner_next_action"))]
    t.add("V12-12 every register item has the required fields", "v712", "0 incomplete", f"{len(miss)} {miss[:5]}", not miss, "open_items 7-1.2", "HIGH")
    # V12-13 lineage check and access scan
    lr = L.ResearchLoader(lock, fetch, overrides=ack, run_id="validate7-V12-13")
    lr.returns("2015-01-01", "2015-01-31", symbols=["INFY"])
    from research import lineage as LN
    recd = LN.run_record(lr, {"outcome": "APPROVED", "reasons": []}, {"datasets": ["cm_adjusted"]}, os.environ.get("GITHUB_SHA", ""), "V12-13")
    prob = AP.verify_lineage(recd, lock)
    tampered = dict(recd, q1_data_version=dict(recd["q1_data_version"], input_lock_sha256="0" * 64))
    t.add("V12-13 official-run lineage check accepts a real run and rejects a wrong lock", "v712", "0 problems; tampered record rejected",
          f"{prob}; tampered problems {len(AP.verify_lineage(tampered, lock))}", not prob and len(AP.verify_lineage(tampered, lock)) >= 1,
          "research/access_policy.verify_lineage", "HIGH")
    w = {x["issue_id"] for x in lr.manifest()["warnings"]}
    t.add("V12-14 cm()/returns() runs record the OI-PL-007 warning and the K1 rule version", "v712", "OI-PL-007 and K1 in warnings; K1-2 in lineage",
          f"{sorted(w & {'OI-PL-007', 'K1'})}; {recd['q7_point_in_time_rules'].get('k1_rule_version')}",
          {"OI-PL-007", "K1"} <= w and recd["q7_point_in_time_rules"].get("k1_rule_version") == "K1-2", "loader.manifest; lineage.run_record", "HIGH")
    # V12-15 K1-1 preserved and K1-1 vs K1-2 reconciled: K1-1 recomputed on the 7-1.2 inputs gives the 7-1.1 factor-event
    # mappings exactly; every newly excluded return has a historically valid shared ISIN; nothing excluded only under K1-1
    fa_, cand_ = lg.table("adjustment_factors"), lg.table("candidate_unrecorded_ca")
    e1 = pit.return_exclusion_events(fa_, cand_, cont, rule="K1-1", isin_obs=lg.k1_isin_observations())
    old_map = dict(zip(k711.event_id, k711.mapping_status))
    diff1 = [x for x, m in zip(e1.event_id, e1.mapping_status) if x in old_map and old_map[x] != m]
    miss1 = sorted(set(k711.event_id) - set(e1.event_id))
    rec = rd("returns/k1_rule_reconciliation.csv")
    new_ = rec[rec.change == "newly_excluded_under_K1-2"]
    only1 = rec[rec.change == "excluded_only_under_K1-1"]
    bad15 = new_[new_.mapping_status_k1_2 != "shared_isin_not_continuous"]
    t.add("V12-15 K1-1 preserved; every return newly excluded by K1-2 has a historically valid shared ISIN", "v712",
          "K1-1 = 7-1.1 mappings; 0 lost; newly excluded rows all shared_isin_not_continuous",
          f"K1-1 events {len(e1)}, mapping differences vs 7-1.1 {len(diff1)}, missing {len(miss1)}; newly excluded {len(new_)} "
          f"{new_.exclusion_id.tolist()[:5]}; excluded only under K1-1 {len(only1)}; invalid {len(bad15)}",
          not diff1 and not miss1 and len(only1) == 0 and len(bad15) == 0 and len(new_) >= 1,
          "returns/k1_rule_reconciliation.csv; research/7-1.1/returns/return_exclusions.csv", "CRITICAL")
    res["k1_reconciliation"] = {"newly_excluded": new_.exclusion_id.tolist(), "k1_1_mapping_differences": len(diff1)}
    return res


# ---------------------------------------------------------------------------------------------------------------- 7H
def manifest7():
    """Build manifest (every research/7-1 output with hash), determinism re-check, exclusion manifest, example lineage."""
    import platform
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from research import config as C, pit, lineage, restrictions as R
    lock = load_lock()
    rev = lock["hf_revision"]
    api, rid = hf_sync.api, hf_sync.repo_id()
    head = api.dataset_info(rid).sha
    outs = [f for f in api.list_repo_tree(rid, HFOUT, repo_type="dataset", recursive=True, revision=head) if getattr(f, "size", None) is not None]
    get_o = lambda p_: retry(hf_hub_download, rid, p_, repo_type="dataset", token=api.token, revision=head, cache_dir="/tmp/r7m")
    rows = []
    for f in outs:
        if "/manifests/build_manifest" in f.path:
            continue
        lp = get_o(f.path)
        n = None
        if lp.endswith(".csv"):
            n = len(pd.read_csv(lp, dtype=str, keep_default_na=False))
        elif lp.endswith(".parquet"):
            import pyarrow.parquet as pq
            n = pq.ParquetFile(lp).metadata.num_rows
        rows.append({"path": f.path, "sha256": sha(lp), "bytes": os.path.getsize(lp), "rows": n})
    bm = pd.DataFrame(rows).sort_values("path")
    bm["rows"] = bm["rows"].astype("Int64")
    # determinism: rebuild the pure outputs from the locked inputs and compare bytes
    ld = _loader(lock)
    det = {}
    def same(rel, df):
        tmpd = "/tmp/r7det"
        os.makedirs(tmpd, exist_ok=True)
        p_ = f"{tmpd}/{os.path.basename(rel)}"
        df.to_csv(p_, index=False, lineterminator="\n")
        det[rel] = sha(p_) == sha(get_o(f"{HFOUT}/{rel}"))
    sessions = rd_sessions = pd.read_csv(get_o(f"{HFOUT}/universe/trading_sessions.csv"), dtype=str).session.tolist()
    cont = ld.table("symbol_continuity")
    obs = pd.concat([ld._parquet("cm", y, ["date", "symbol", "series"]) for y in C.YEARS], ignore_index=True)
    obs = obs[obs.series.isin(C.DEFAULT_SERIES)]
    cms = obs.groupby("symbol").date.agg(first_date="min", last_date="max").reset_index()
    sm = pit.security_master(cont, cms)
    same("security_master/symbol_spells.csv", pit.symbol_spells(cont, sm))
    same("membership/index_membership.csv", pit.membership_table(ld.table("nifty50_membership"), sessions))
    same("fo_reference/expiries.csv", pit.expiry_table(ld.table("expiries"), ld.table("early_ended_contracts")))
    # exclusion manifest: every record removed or nulled by the approved layer, with reason and issue
    ex = []
    q = ld.table("cm_spike_quarantine")
    ex += [{"dataset": "cm", "key": f"{r.date}|{r.symbol}|{r.series}", "reason": "quarantine:unresolved_one_day_spike", "issue_id": "OI-CM-004", "applied_by": "loader"} for r in q.itertuples()]
    rr = ld.table("register_records")
    ex += [{"dataset": "cm", "key": f"{r.date}|{r.contract_or_key}", "reason": "quarantine:unresolved_cm_ohlc", "issue_id": "OI-CM-005", "applied_by": "loader"} for r in rr[rr.issue_id == "P3-unresolved_cm_ohlc"].itertuples()]
    fq = ld.table("fo_quarantine")
    ex += [{"dataset": "fo", "key": f"{r.date}|{r.instrument}|{r.symbol}|{r.expiry}|{r.strike}|{r.option_type_raw}", "reason": r.quarantine_reason,
            "issue_id": "OI-FO-005" if r.quarantine_reason == "unresolved_expiry_before_trade_date" else "OI-FO-006", "applied_by": "phase4_clean_file"} for r in fq.itertuples()]
    dq = ld.table("delivery_quarantine")
    ex += [{"dataset": "delivery", "key": f"{r.date}|{r.symbol}|{r.series}", "reason": r.quarantine_reason, "issue_id": "OI-DL-002", "applied_by": "phase5_clean_file"} for r in dq.itertuples()]
    ix = ld.table("index_exclusions")
    ex += [{"dataset": "index", "key": f"{r.path}|line {r.raw_line}|{r.date}", "reason": r.label, "issue_id": "OI-IDV-001" if "scale" in r.label else "OI-IDV-002",
            "applied_by": "loader" if r.path.startswith("index_history/") else "phase6a_clean_file"} for r in ix.itertuples()]
    pq_ = ld.table("participant_quarantine")
    ex += [{"dataset": "participant", "key": f"{r.date}|{r.kind}|{r.client_type}|{r.quarantined_fields}", "reason": r.label, "issue_id": "OI-PT-001", "applied_by": "loader"} for r in pq_.itertuples()]
    exm = pd.DataFrame(ex)
    exm["operation"] = np.where(exm.dataset == "cm", "price_row_quarantine", "source_row_exclusion")
    exm.loc[exm.reason.astype(str).str.startswith("field_nulled") | ((exm.dataset == "participant") & ~exm.key.astype(str).str.endswith("|all")), "operation"] = "field_nullification"
    exm["rule"] = "values kept in the source log; record excluded from research outputs; reinstatable with evidence"
    # return-level exclusions (K1): every applicable row of the full-history table
    k1 = pd.read_csv(get_o(f"{HFOUT}/returns/return_exclusions.csv"), dtype=str, keep_default_na=False)
    k1a = k1[k1.applies == "True"]
    exm = pd.concat([exm, pd.DataFrame({"dataset": "cm", "key": k1a.symbol + "|" + k1a.series + "|" + k1a.previous_observation_date + ".." + k1a.return_end_date,
                                        "reason": k1a.exclusion_reason, "issue_id": k1a.issue_id, "applied_by": "loader.returns",
                                        "operation": "return_exclusion", "rule": "rule " + k1a.exclusion_rule_version + "; daily return excluded; prices kept",
                                        "reference": k1a.exclusion_id})], ignore_index=True)
    # research-window restrictions enforced by the loader / restriction engine
    win = [("cm|cm_adjusted|after cutoff", "after_research_cutoff", "OI-PL-001", "loader refuses windows after the cutoff and trims later rows"),
           ("cm|cm_adjusted|2000-01-03..2004-12-31", "incomplete_pre_2005_ca_coverage", "OI-CA-001", "RESTRICTED: needs a documented override"),
           ("delivery|2002-01-01..2002-02-28", "ambiguous_early_2002_quantity_semantics", "OI-DL-001", "BLOCKED by the restriction engine"),
           ("fo lots|..2024-07-05", "derived_unverified_lot_sizes", "OI-FO-001", "RESTRICTED for P&L and position sizing"),
           ("index membership|all indices except NIFTY 50", "membership_not_reconstructed", "OI-IDX-007", "BLOCKED"),
           ("ca events|announcement-time signals", "no_announcement_dates", "OI-CA-007", "BLOCKED")]
    exm = pd.concat([exm, pd.DataFrame([{"dataset": k.split("|")[0], "key": k, "reason": r_, "issue_id": i_, "applied_by": "loader/restriction engine",
                                         "operation": "research_window_restriction", "rule": ru} for k, r_, i_, ru in win])], ignore_index=True)
    # multi-session exclusions are run-specific: listed for the example run below
    os.makedirs(f"{OUT}/manifests", exist_ok=True)
    oi = pd.read_csv(get_o(f"{HFOUT}/open_items/research_open_items.csv"), dtype=str, keep_default_na=False)
    req = dict(research_types=["cross_sectional_equity", "index_membership_universe"], datasets=["cm_adjusted", "nifty50_membership"],
               start="2010-01-01", end="2015-12-31", indices=["NIFTY 50"])
    res = R.evaluate(req, oi)
    ld_run = _loader(lock)  # fresh loader: the lineage record must hold only this run's inputs and exclusions
    dmm = pd.read_parquet(get_o(f"{HFOUT}/membership/nifty50_daily_members.parquet"))
    dmm = dmm[(dmm.date >= "2010-01-01") & (dmm.date <= "2010-12-31")]
    rr_ = ld_run.returns("2010-01-01", "2010-12-31", series=("EQ",), symbols=sorted(set(dmm.symbol)), universe=set(zip(dmm.date, dmm.symbol)))
    ms = []
    for (sy, se), g in rr_.groupby(["symbol", "series"]):
        g = g.sort_values("date")
        for k_ in range(0, len(g) - 5, 5):   # 5-session returns
            v, why = ld_run.multi_session_return(rr_, sy, se, g.date.iloc[k_], g.date.iloc[k_ + 5])
            if v is None and "excluded" in why:
                ms.append({"dataset": "cm", "key": f"{sy}|{se}|{g.date.iloc[k_]}..{g.date.iloc[k_ + 5]}", "reason": "multi_session_component_excluded",
                           "issue_id": why, "applied_by": "loader.multi_session_return (example run)", "operation": "multi_session_return_exclusion",
                           "rule": "a multi-session return is unusable when any component daily return is excluded", "reference": ld_run.run_id})
    exm = pd.concat([exm, pd.DataFrame(ms, columns=exm.columns)], ignore_index=True)
    exm = exm[["operation", "dataset", "key", "reason", "issue_id", "applied_by", "rule", "reference"]].fillna("")
    exm.to_csv(f"{OUT}/manifests/exclusion_manifest.csv", index=False, lineterminator="\n")
    lin = lineage.run_record(ld_run, res, req, os.environ.get("GITHUB_SHA", ""), "example lineage record (7-1.1): Nifty 50 2010 daily and 5-session returns")
    json.dump(lin, open(f"{OUT}/manifests/example_run_lineage.json", "w"), indent=1, default=str)
    # files written in this same commit are hashed from the local copy, not from HF (7-1 hashed the version it was replacing)
    for f_ in ("exclusion_manifest.csv", "example_run_lineage.json"):
        lp, key = f"{OUT}/manifests/{f_}", f"{HFOUT}/manifests/{f_}"
        n_ = len(pd.read_csv(lp, dtype=str, keep_default_na=False)) if f_.endswith(".csv") else None
        bm = pd.concat([bm[bm.path != key], pd.DataFrame([{"path": key, "sha256": sha(lp), "bytes": os.path.getsize(lp), "rows": n_}])])
    bm = bm.sort_values("path").reset_index(drop=True)
    bm["rows"] = bm["rows"].astype("Int64")
    bm.to_csv(f"{OUT}/manifests/build_manifest.csv", index=False, lineterminator="\n")
    from research.open_items_spec import REGISTER_VERSION
    fsha = lambda name: lock["files"][C.REFERENCE_FILES[name]]["sha256"]
    osha = lambda rel: next((r_.sha256 for r_ in bm.itertuples() if r_.path == f"{HFOUT}/{rel}"), None)
    mods = lineage.code_hashes()
    sessions_ = pd.read_csv(get_o(f"{HFOUT}/universe/trading_sessions.csv"), dtype=str).session
    meta = {
        "dataset_version": RESEARCH_VERSION, "base_dataset_version": BASE_VERSION,
        "input_revision": {"default": rev, "per_file_overrides": {p_: m["revision"] for p_, m in lock["files"].items() if m.get("revision")}},
        "input_lock_sha256": lock["lock_sha256"], "base_input_lock_sha256": lock.get("base_lock_sha256"),
        "configuration_version": C.RESEARCH_VERSION, "configuration_sha256": mods.get("config.py"),
        "loader_version": f"{C.RESEARCH_VERSION}/loader.py sha256 {mods.get('loader.py')}",
        "runner_commit": os.environ.get("GITHUB_SHA", ""), "code_repository": "github.com/nirmal4090/nse-daily-runner", "module_hashes": mods,
        "adjustment_version": C.ADJUSTMENT_VERSION, "parser_version": C.PARSER_VERSION,
        "adjustment_factors_sha256": fsha("adjustment_factors"),
        "symbol_mapping_version": {"source": C.REFERENCE_FILES["symbol_continuity"], "sha256": fsha("symbol_continuity"), "phase": "6C-2",
                                   "security_master_sha256": osha("security_master/security_master.csv")},
        "membership_version": {"source": C.REFERENCE_FILES["nifty50_membership"], "sha256": fsha("nifty50_membership"),
                               "changes_sha256": fsha("nifty50_changes"), "table_sha256": osha("membership/index_membership.csv")},
        "fo_reference_version": {"lot_sizes_source_sha256": fsha("lot_sizes"), "expiries_source_sha256": fsha("expiries"),
                                 "contract_master_sha256": osha("fo_reference/contract_master.parquet"), "eligibility_sha256": osha("fo_reference/stock_eligibility_spells.csv")},
        "open_items_register_version": REGISTER_VERSION, "open_items_register_sha256": osha("open_items/research_open_items.csv"),
        "k1_rule_version": __import__("research.pit", fromlist=["K1_RULE_VERSION"]).K1_RULE_VERSION,
        "return_exclusions_sha256": osha("returns/return_exclusions.csv"),
        "cutoff_date": lock["cutoff_date"], "date_range": {"from": sessions_.min(), "to": sessions_.max(), "sessions": int(len(sessions_))},
        "universe_definition": ("CM symbol-series in EQ/BE/BZ; observed universe = rows present on a session; eligible historical universe = "
                                "every symbol-series between its first and last observation, with a status on days without a row; "
                                "Nifty 50 membership from press releases, available from the session after release"),
        "exclusion_manifest_version": RESEARCH_VERSION, "exclusion_manifest_sha256": sha(f"{OUT}/manifests/exclusion_manifest.csv"),
        "exclusion_manifest_by_operation": {k: int(v) for k, v in exm.operation.value_counts().sort_index().items()},
        "validation_report_version": RESEARCH_VERSION, "validation_report_sha256": osha("validation/phase7_tests.csv"),
        "determinism_report_sha256": osha("determinism/determinism_report.csv"),
        "build_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "rebuild_recipe": "repair_7.yml at runner_commit: open_items -> pin_derived -> build -> validate7 -> indep7 -> manifest7; determinism7 self re-runs each task at its own commit",
        "python": platform.python_version(), "pandas": pd.__version__, "pyarrow": __import__("pyarrow").__version__,
        "hf_revision_outputs_read": head, "outputs": len(bm), "determinism_recheck_in_job": det,
        "unavailable_fields": {k: "not produced yet when this manifest was built" for k in ("determinism_report_sha256", "validation_report_sha256")
                               if (k == "determinism_report_sha256" and osha("determinism/determinism_report.csv") is None) or
                                  (k == "validation_report_sha256" and osha("validation/phase7_tests.csv") is None)},
        "version_note": "repair/06c/manifest.json says 6C-1 (bundle constant); the adjustment version in force is 6C-2, read from adjustment_factors.csv and cm_adjusted/summary.json (OI-CA-013)"}
    REQUIRED = ["dataset_version", "input_revision", "input_lock_sha256", "configuration_version", "configuration_sha256", "loader_version", "runner_commit",
                "module_hashes", "adjustment_version", "parser_version", "symbol_mapping_version", "membership_version", "fo_reference_version",
                "open_items_register_version", "open_items_register_sha256", "cutoff_date", "date_range", "universe_definition",
                "exclusion_manifest_version", "exclusion_manifest_sha256", "validation_report_version", "build_timestamp", "rebuild_recipe"]
    missing = [k for k in REQUIRED if meta.get(k) in (None, "", {})]
    meta["schema_check"] = {"required_fields": REQUIRED, "missing_or_empty": missing}
    json.dump(meta, open(f"{OUT}/manifests/build_manifest.json", "w"), indent=1)
    _commit([f"{OUT}/manifests/{f}" for f in ("build_manifest.csv", "build_manifest.json", "exclusion_manifest.csv", "example_run_lineage.json")],
            f"phase 7 ({RESEARCH_VERSION}): build manifest, exclusion manifest, lineage")
    print(json.dumps({"outputs": len(bm), "determinism_in_job": det, "exclusions_by_operation": meta["exclusion_manifest_by_operation"],
                      "schema_missing": missing}))
    if missing:
        sys.exit(1)


# ---------------------------------------------------------------------------------------------------------------- 7-1.1 Task 2
# build_report.json records no commit: the GitHub run whose outputs were published ran at these commits
BUILD_COMMIT = {"research/7-1.1": "7c1fdf5", "research/7-1.2": "50b167e"}   # 7-1.2: run 48816836479


SELF_NOT_BUILD = ("manifests/build_manifest", "validation/old_vs_new", "determinism/", "independent/")
SELF_NOT_BUILD_REASON = ("sealed or produced after the build (manifest7 seal is checked by verify_manifest; comparison, determinism and "
                         "independent-validation records are re-generated by compare712, determinism7 and indep7)")


def determinism7():
    """Re-run every 7-1 task at the runner commit that produced it (dry run: nothing written to HF), from the same locked
    inputs, and compare all published research/7-1 files. Report under research/7-1.1/determinism/."""
    import platform, subprocess
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools"))
    import determinism7 as D
    api, rid = hf_sync.api, hf_sync.repo_id()
    head = api.dataset_info(rid).sha
    self_ = len(sys.argv) > 2 and sys.argv[2] == "self"   # 7-1.2: re-run this version's own tasks
    base = HFOUT if self_ else f"research/{BASE_VERSION}"
    pub = sorted(f.path for f in api.list_repo_tree(rid, base, repo_type="dataset", recursive=True, revision=head) if getattr(f, "size", None) is not None)
    dl = lambda p_: retry(hf_hub_download, rid, p_, repo_type="dataset", token=api.token, revision=head, cache_dir="/tmp/r7det_pub")
    lock = json.load(open(dl(f"{base}/manifests/input_lock.json")))
    rec = {"open_items": json.load(open(dl(f"{base}/open_items/summary.json"))).get("runner_commit"),
           "pin": lock.get("runner_commit"),
           "build": None,
           "validate7": json.load(open(dl(f"{base}/validation/phase7_tests_summary.json"))).get("runner_commit"),
           "manifest7": json.load(open(dl(f"{base}/manifests/build_manifest.json"))).get("runner_commit")}
    # build_report.json records no commit: GitHub run 48647706767 (the build whose outputs were published) ran at 7c1fdf5
    rec["build"] = subprocess.check_output(["git", "rev-parse", BUILD_COMMIT.get(base, "7c1fdf5")], text=True).strip()
    if self_:   # 7-1.2 lock was made by pin_derived (base lock + added files)
        rec["pin_derived"] = rec.pop("pin")
    env_orig = json.load(open(dl(f"{base}/manifests/build_manifest.json")))
    rows, runs = [], []
    produced = {}
    for task in [t_ for t_ in ("open_items", "pin", "pin_derived", "build", "validate7", "manifest7") if t_ in rec]:
        c = rec[task]
        wt, scratch = f"/tmp/wt_{task}", f"/tmp/det_{task}"
        subprocess.run(["git", "worktree", "add", "--detach", wt, c], check=True, capture_output=True)
        t0 = time.time()
        # GITHUB_SHA is set to the commit being re-run: otherwise the dry run would record this job's commit as runner_commit
        pr = subprocess.run([sys.executable, os.path.abspath("tools/dryrun_task.py"), wt, task, scratch, lock["hf_revision"]],
                            capture_output=True, text=True, env={**os.environ, "GITHUB_SHA": c, "DRYRUN_SELF": "1" if self_ else "0"})
        runs.append({"task": task, "runner_commit": c, "exit_code": pr.returncode, "seconds": round(time.time() - t0),
                     "stderr_tail": pr.stderr[-600:] if pr.returncode else ""})
        print(json.dumps({"task": task, "commit": c[:7], "exit": pr.returncode, "seconds": round(time.time() - t0)}))
        for root_, _, fs in os.walk(f"{scratch}/r7"):
            for f in fs:
                rel = os.path.relpath(os.path.join(root_, f), f"{scratch}/r7")
                produced[rel] = (task, os.path.join(root_, f))
    for p_ in pub:
        rel = p_[len(base) + 1:]
        if self_ and rel.startswith(SELF_NOT_BUILD):
            rows.append({"file": rel, "cause": "not a build output: " + SELF_NOT_BUILD_REASON, "byte_identical": None})
            continue
        if rel not in produced:
            rows.append({"file": rel, "cause": "NOT_REBUILT", "byte_identical": False})
            continue
        task, newp = produced[rel]
        r = D.compare(rel, dl(p_), newp)
        if rel == "manifests/build_manifest.csv" and not r["byte_identical"]:
            r.update(D.build_manifest_rows(dl(p_), newp, {q[len(base) + 1:]: D.sha(dl(q)) for q in pub}))
        r["task"], r["runner_commit"] = task, rec[task]
        rows.append(r)
    extra = sorted(set(produced) - {p_[len(base) + 1:] for p_ in pub})
    rep = pd.DataFrame(rows)
    os.makedirs(f"{OUT}/determinism", exist_ok=True)
    rep.to_csv(f"{OUT}/determinism/determinism_report.csv", index=False, lineterminator="\n")
    summ = {"base_version": base, "files_published": len(pub), "files_compared": int((~rep.cause.astype(str).str.startswith(("NOT_REBUILT", "not a build output"))).sum()), "not_build_outputs": int(rep.cause.astype(str).str.startswith("not a build output").sum()),
            "byte_identical": int(rep.byte_identical.fillna(False).astype(bool).sum()),
            "logical_equal": int(rep.get("logical_equal", pd.Series(dtype=bool)).fillna(False).astype(bool).sum()),
            "by_cause": {k: int(v) for k, v in rep.cause.value_counts().items()}, "unexplained": rep[rep.cause.astype(str).str.contains("UNEXPLAINED|NOT_REBUILT")].file.tolist(),
            "rebuilt_not_published": extra, "runs": runs, "commits": rec, "hf_revision_inputs": lock["hf_revision"], "hf_head_at_compare": head,
            "environment_rebuild": {"python": platform.python_version(), "pandas": pd.__version__, "pyarrow": __import__("pyarrow").__version__,
                                    "runner": os.environ.get("RUNNER_OS", ""), "image": os.environ.get("ImageOS", "") + " " + os.environ.get("ImageVersion", "")},
            "environment_original": {k: env_orig.get(k) for k in ("python", "pandas", "pyarrow")},
            "volatile_declared": {**D.VOLATILE_JSON, **{f"{k}:{c}": v for k, cols in D.VOLATILE_COLS.items() for c, v in cols.items()}}}
    json.dump(summ, open(f"{OUT}/determinism/determinism_summary.json", "w"), indent=1)
    _commit([f"{OUT}/determinism/determinism_report.csv", f"{OUT}/determinism/determinism_summary.json"],
            f"phase 7 ({RESEARCH_VERSION}): determinism re-run of all {base} outputs")
    print(json.dumps({k: summ[k] for k in ("files_published", "files_compared", "byte_identical", "logical_equal", "by_cause")}))
    print(json.dumps({"unexplained": len(summ["unexplained"]), "rebuilt_not_published": len(extra)}))


def indep7():
    """Independent validation (Task 4) and VEDL evidence (Task 6). Own readers only; see tools/indep7.py."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools"))
    import indep7 as I
    lock = load_lock()
    fetch = _fetcher(lock["hf_revision"])
    I.fetch_out = lambda rel: retry(hf_hub_download, hf_sync.repo_id(), f"{HFOUT}/{rel}", repo_type="dataset", token=hf_sync.api.token, cache_dir="/tmp/r7o")
    pi = hf_sync.api.get_paths_info(hf_sync.repo_id(), ["repair/06b_audit/probe/nse_fo_mktlots.csv"], repo_type="dataset", expand=True, revision=lock["hf_revision"])
    I.probe_date = pi[0].last_commit.date.strftime("%Y-%m-%d") if pi and pi[0].last_commit else None
    outd = f"{OUT}/independent"
    res = I.run(fetch, lock["hf_revision"], outd)
    files = [os.path.join(outd, f) for f in sorted(os.listdir(outd))]
    _commit(files, f"phase 7 ({RESEARCH_VERSION}): independent validation and VEDL evidence")
    print(json.dumps({"continuity": {k: v for k, v in res["continuity"].items() if k != "ambiguous_same_id_pairs"}, "lots": {k: v for k, v in res["lots"].items() if k != "by_status_result"},
                      "lot_results": res["lots"].get("by_status_result"), "pdfs": res["pdfs"], "vedl": {k: v for k, v in res["vedl"].items() if k != "boundary"}}, default=str)[:3000])


def lotstats():
    """Counts only (public log): how the dated lot comparisons that disagree are distributed."""
    lp = retry(hf_hub_download, hf_sync.repo_id(), f"{HFOUT}/independent/lot_size_vs_nse_files.csv", repo_type="dataset", token=hf_sync.api.token, cache_dir="/tmp/r7l")
    d = pd.read_csv(lp, dtype=str, keep_default_na=False)
    x = d[d.result == "discrepancy"].copy()
    x["ratio"] = (x.nse_lot.astype(float) / x.table_lot.astype(float)).round(3)
    x["kind"] = x.snapshot.str.startswith("repair/").map({True: "probe", False: "archive"})
    x["snap_year"] = x.snapshot_date.str[:4]
    nc = d[d.result == "unavailable_no_table_row_on_snapshot_date"]
    ncd = nc[[str(a) not in str(b).split(";") for a, b in zip(nc.nse_lot, nc.table_lot)]]
    print(json.dumps({"discrepancies": len(x), "by_kind": x.kind.value_counts().to_dict(), "by_snapshot_year": x.snap_year.value_counts().sort_index().to_dict(),
                      "by_ratio": x.ratio.astype(str).value_counts().head(12).to_dict(), "by_status": x.table_status.value_counts().to_dict(),
                      "distinct_symbols": int(x.symbol.nunique()), "distinct_contracts": int(x[["symbol", "month"]].drop_duplicates().shape[0]),
                      "not_comparable": len(nc), "not_comparable_by_kind": nc.snapshot.str.startswith("repair/").map({True: "probe", False: "archive"}).value_counts().to_dict(),
                      "not_comparable_lot_differs": len(ncd), "not_comparable_lot_differs_by_status": ncd.table_status.value_counts().to_dict(),
                      "not_comparable_lot_differs_probe": int(ncd.snapshot.str.startswith("repair/").sum())}))


def verify_manifest():
    """Counts only: every row of the published 7-1.1 build manifest against the sha256 of the file as published now."""
    api, rid = hf_sync.api, hf_sync.repo_id()
    head = api.dataset_info(rid).sha
    get = lambda p_: retry(hf_hub_download, rid, p_, repo_type="dataset", token=api.token, revision=head, cache_dir="/tmp/r7v")
    bm = pd.read_csv(get(f"{HFOUT}/manifests/build_manifest.csv"), dtype=str, keep_default_na=False)
    meta = json.load(open(get(f"{HFOUT}/manifests/build_manifest.json")))
    bad = [r["path"] for r in bm.to_dict("records") if sha(get(r["path"])) != r["sha256"]]
    listed = set(bm.path)
    tree = {f.path for f in api.list_repo_tree(rid, HFOUT, repo_type="dataset", recursive=True, revision=head) if getattr(f, "size", None) is not None}
    exm_ok = sha(get(f"{HFOUT}/manifests/exclusion_manifest.csv")) == meta["exclusion_manifest_sha256"]
    print(json.dumps({"rows": len(bm), "hash_mismatch": len(bad), "mismatch_names": [b.split("/")[-1] for b in bad],
                      "files_not_listed": sorted(p.split(f"{HFOUT}/")[1] for p in tree - listed),
                      "exclusion_manifest_sha_ok": exm_ok, "schema_missing": meta["schema_check"]["missing_or_empty"]}))


REVIEW_DIR = "repair/phase7_1_2_review"


def _indep_runs():
    """Every independent-validation commit for 7-1.2 (newest first) plus the published 7-1.1 run, as (label, version, revision)."""
    api, rid = hf_sync.api, hf_sync.repo_id()
    cs = [c for c in api.list_repo_commits(rid, repo_type="dataset") if (c.title or "").startswith("phase 7 (7-1.2): independent validation")]
    runs = [(f"7-1.2_run{len(cs) - i}_{c.commit_id[:8]}", "7-1.2", c.commit_id) for i, c in enumerate(cs)]
    return runs + [("7-1.1", "7-1.1", api.dataset_info(rid).sha)]


def review72():
    """Phase 7-1.2 review evidence. Reads the 7-1.1 lock and outputs; writes only under repair/phase7_1_2_review/."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools"))
    import review72 as RV
    from research import config as C, pit
    parts = (sys.argv[2] if len(sys.argv) > 2 else "gatech,sme,lots,pit").split(",")
    lock = load_lock("7-1.1")
    fetch = _fetcher(lock["hf_revision"])
    fetch_out = lambda rel: retry(hf_hub_download, hf_sync.repo_id(), f"research/7-1.1/{rel}", repo_type="dataset", token=hf_sync.api.token, cache_dir="/tmp/r7o")
    out = "rv"
    os.makedirs(out, exist_ok=True)
    ld = _loader(lock)
    res = {"lock_sha256": lock["lock_sha256"], "hf_revision": lock["hf_revision"], "runner_commit": os.environ.get("GITHUB_SHA", "")}
    years = C.DATASETS["cm"]["years"]
    import traceback
    jobs = {"gatech": lambda: RV.gatech(ld, fetch, years, out, pit), "sme": lambda: RV.sme(ld, out, fetch_out("returns/return_exclusions.csv")),
            "lots": lambda: RV.lots(fetch_out, out, ld), "pit": lambda: RV.pit_gaps(ld, fetch_out, out),
            "lotsu": lambda: RV.lots_union(lambda path, rev: retry(hf_hub_download, hf_sync.repo_id(), path, repo_type="dataset", token=hf_sync.api.token, cache_dir="/tmp/r7u", revision=rev),
                                           _indep_runs(), out),
            "pit2": lambda: RV.pit_more(ld, fetch_out, out,
                                        lambda f: retry(hf_hub_download, hf_sync.repo_id(), f"{REVIEW_DIR}/{f}", repo_type="dataset", token=hf_sync.api.token, cache_dir="/tmp/r7r"),
                                        [l.strip() for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "special_sessions.txt")) if l.strip() and not l.startswith("#")])}
    for p_ in parts:
        try:
            res[p_] = jobs[p_]()
        except Exception as e:
            res[p_] = {"error": f"{type(e).__name__}", "traceback": traceback.format_exc()[-3000:]}
            print(json.dumps({"part": p_, "error": type(e).__name__}))
            print(traceback.format_exc()[-1500:], file=sys.stderr)
    json.dump(res, open(f"{out}/review_summary_{'_'.join(parts)}.json", "w"), indent=1, default=str)
    files = [os.path.join(out, f) for f in sorted(os.listdir(out))]
    retry(hf_sync.api.create_commit, hf_sync.repo_id(), repo_type="dataset", commit_message=f"phase 7-1.2 review evidence: {','.join(parts)}",
          operations=[CommitOperationAdd(path_in_repo=f"{REVIEW_DIR}/{os.path.basename(f)}", path_or_fileobj=f) for f in files])
    cnt = {}
    for k, v in res.items():
        if isinstance(v, dict):
            cnt[k] = {a: b for a, b in v.items() if isinstance(b, (int, float, bool)) and not isinstance(b, str)}
    print(json.dumps(cnt, default=str)[:3000])


EXPECTED_712_CHANGES = {
    "open_items/research_open_items.csv": "register 7-1.2: OI-PL-005 OPEN->RESOLVED, 5 new items, text/count updates, new owner_next_action column",
    "returns/return_exclusions.csv": "K1-2: historically valid shared-ISIN symbols excluded; table now covers SM/ST series; mapping_status values extended; mapping_evidence column added",
    "reports/build_report.json": "version, lock hash, rule K1-2 and new report sections (universe_evidence, factor_links_outside_continuity, lot_discrepancies)",
    "open_items/summary.json": "register 7-1.2 counts (72 items) and runner commit",
}
NEW_712_FILES = {
    "universe/absence_evidence.csv": "new: corroborating NSE evidence for absent_unknown rows (statuses unchanged)",
    "universe/spell_end_evidence.csv": "new: NSE suspension-list evidence at spell ends (statuses unchanged)",
    "fo_reference/lot_discrepancies.csv": "new: dated lot discrepancies (union of all archive runs) with cause class (lot values unchanged)",
    "corporate_actions/factor_links_outside_continuity.csv": "new: 6C-2 symbols scaled through a shared ISIN only",
    "validation/k1_table_7-1.1_vs_7-1.2.csv": "new: row-level K1 table difference",
    "returns/k1_rule_reconciliation.csv": "new: K1-1 vs K1-2 on the same inputs; every newly excluded return",
    "returns/k1_shared_isin_validity.csv": "new: identity evidence for every shared-ISIN symbol of a K1 factor event",
}
VERSION_FILES = ("manifests/", "validation/", "lineage/", "determinism/", "independent/")
COMPARE_KEYS = {"returns/return_exclusions.csv": ["event_id", "series"], "open_items/research_open_items.csv": ["issue_id"],
                "validation/phase7_tests.csv": ["name"], "manifests/exclusion_manifest.csv": ["dataset", "key", "operation"]}


def compare712():
    """7-1.1 vs 7-1.2 output comparison (file, row and column level) and byte check that research/7-1 and research/7-1.1 are unchanged."""
    api, rid = hf_sync.api, hf_sync.repo_id()
    head = api.dataset_info(rid).sha
    get = lambda p_: retry(hf_hub_download, rid, p_, repo_type="dataset", token=api.token, revision=head, cache_dir="/tmp/r7c")
    tree = lambda d, rev=head: {f.path.split(f"{d}/", 1)[1]: (f.lfs.sha256 if getattr(f, "lfs", None) else f.blob_id)
                                for f in api.list_repo_tree(rid, d, repo_type="dataset", recursive=True, revision=rev) if getattr(f, "size", None) is not None}
    old, new = tree(f"research/{BASE_VERSION}"), tree(HFOUT)
    os.makedirs(f"{OUT}/validation/old_vs_new_rows", exist_ok=True)

    def frame(path):
        lp = get(path)
        if lp.endswith(".csv"):
            return pd.read_csv(lp, dtype=str, keep_default_na=False)
        if lp.endswith(".parquet"):
            return pd.read_parquet(lp).astype(str)
        return None

    rows, files = [], []
    for rel in sorted(set(old) | set(new)):
        r = {"file": rel, "status": "", "old_rows": "", "new_rows": "", "rows_only_old": "", "rows_only_new": "",
             "columns_added": "", "columns_removed": "", "keys_only_old": "", "keys_only_new": "", "columns_changed": "", "explanation": ""}
        if rel not in new:
            r["status"] = "removed"
        elif rel not in old:
            r["status"] = "added"
        else:
            o_sha, n_sha = sha(get(f"research/{BASE_VERSION}/{rel}")), sha(get(f"{HFOUT}/{rel}"))
            r["status"] = "identical" if o_sha == n_sha else "changed"
        if r["status"] in ("changed", "added", "removed") and rel.endswith((".csv", ".parquet")):
            fo = frame(f"research/{BASE_VERSION}/{rel}") if rel in old else None
            fn_ = frame(f"{HFOUT}/{rel}") if rel in new else None
            if fo is not None:
                r["old_rows"] = len(fo)
            if fn_ is not None:
                r["new_rows"] = len(fn_)
            if fo is not None and fn_ is not None:
                r["columns_added"] = "|".join(c for c in fn_.columns if c not in fo.columns)
                r["columns_removed"] = "|".join(c for c in fo.columns if c not in fn_.columns)
                common = [c for c in fo.columns if c in fn_.columns]
                ko = fo[common].apply(lambda x: "\x1f".join(x), axis=1) if len(fo) else pd.Series(dtype=str)
                kn = fn_[common].apply(lambda x: "\x1f".join(x), axis=1) if len(fn_) else pd.Series(dtype=str)
                so, sn = set(ko), set(kn)
                only_o, only_n = fo[~ko.isin(sn).values], fn_[~kn.isin(so).values]
                r["rows_only_old"], r["rows_only_new"] = len(only_o), len(only_n)
                key = COMPARE_KEYS.get(rel)
                if key and all(k in fo.columns and k in fn_.columns for k in key):
                    mo, mn = fo.set_index(key), fn_.set_index(key)
                    both = mo.index.intersection(mn.index)
                    r["keys_only_old"], r["keys_only_new"] = len(mo.index.difference(mn.index)), len(mn.index.difference(mo.index))
                    if mo.index.is_unique and mn.index.is_unique:
                        r["columns_changed"] = "|".join(f"{c}:{int((mo.loc[both, c] != mn.loc[both, c]).sum())}" for c in common
                                                        if c not in key and (mo.loc[both, c] != mn.loc[both, c]).any())
                if len(only_o) or len(only_n) or r["columns_added"] or r["columns_removed"]:
                    d = pd.concat([only_o.assign(_side="only_7-1.1"), only_n.assign(_side="only_7-1.2")], ignore_index=True)
                    fp = f"{OUT}/validation/old_vs_new_rows/{rel.replace('/', '__').rsplit('.', 1)[0]}.csv"
                    d.to_csv(fp, index=False)
                    files.append(fp)
        if r["status"] == "identical":
            r["explanation"] = "unchanged"
        elif rel in EXPECTED_712_CHANGES:
            r["explanation"] = EXPECTED_712_CHANGES[rel]
        elif rel in NEW_712_FILES and r["status"] == "added":
            r["explanation"] = NEW_712_FILES[rel]
        elif rel.startswith(VERSION_FILES):
            r["explanation"] = "version-specific (manifest/validation/lineage records for 7-1.2)"
        else:
            r["explanation"] = "UNEXPLAINED"
        rows.append(r)
    cmp_ = pd.DataFrame(rows)
    files.append(_write(cmp_, "validation/old_vs_new_files.csv"))

    # immutability: research/7-1 and research/7-1.1 at HEAD vs the last commit before any 7-1.2 write
    commits = list(api.list_repo_commits(rid, repo_type="dataset", revision=head))
    idx = max(i for i, c in enumerate(commits) if "7-1.2" in (c.title or ""))
    pre = commits[idx + 1].commit_id
    imm = {}
    for d in ("research/7-1", f"research/{BASE_VERSION}"):
        a, b = tree(d, pre), tree(d)
        imm[d] = {"files_before": len(a), "files_now": len(b), "changed": sum(1 for k in a if k in b and a[k] != b[k]),
                  "removed": len(set(a) - set(b)), "added": len(set(b) - set(a))}
    # 7-1.1 file hashes vs its own build manifest
    bm = pd.read_csv(get(f"research/{BASE_VERSION}/manifests/build_manifest.csv"), dtype=str, keep_default_na=False)
    imm["manifest_7-1.1_hash_mismatch"] = sum(1 for r in bm.to_dict("records") if sha(get(r["path"])) != r["sha256"])
    imm["pre_7-1.2_revision"] = pre
    summ = {"head": head, "by_status": cmp_.status.value_counts().to_dict(),
            "unexplained": cmp_[cmp_.explanation == "UNEXPLAINED"].file.tolist(), "immutability": imm}
    json.dump(summ, open(f"{OUT}/validation/old_vs_new_summary.json", "w"), indent=1, default=str)
    files.append(f"{OUT}/validation/old_vs_new_summary.json")
    _commit(files, "research 7-1.2: old-vs-new comparison and immutability check")
    print(json.dumps({"by_status": summ["by_status"], "unexplained": len(summ["unexplained"]),
                      "immutability": {k: v for k, v in imm.items() if k != "pre_7-1.2_revision"}}, default=str))


if __name__ == "__main__":
    {"open_items": open_items, "pin": pin, "pin_derived": pin_derived, "build": build, "validate7": validate7, "manifest7": manifest7, "determinism7": determinism7, "indep7": indep7, "lotstats": lotstats, "verify_manifest": verify_manifest, "review72": review72, "compare712": compare712,
     **{t: (lambda t=t: getattr(__import__("repair_73"), t)()) for t in ("pin73", "audit73", "determinism73", "compare73", "manifest73", "verify73")}}[sys.argv[1]]()
