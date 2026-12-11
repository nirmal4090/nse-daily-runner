"""Phase 7-1.3: OI-CA-014 shared-ISIN corporate-action link audit (decision preparation only).

Writes only under research/7-1.3/ (one HF commit per job). Never writes raw files, 6C files, research/7-1, 7-1.1 or 7-1.2.
The research loader stays on 7-1.2 (no methodology change in this phase). Logs print counts only.

  python repair_7.py pin73          7-1.3 input lock = 7-1.2 lock unchanged + NSE source files used by the audit (each at its own revision)
  python repair_7.py audit73        the audit (tools/audit73.py) on the locked inputs -> research/7-1.3/oi_ca_014_audit/
  python repair_7.py determinism73  recompute in a fresh process and compare byte-for-byte with what audit73 published
  python repair_7.py compare73      7-1.2 vs 7-1.3 population, immutability of research/7-1..7-1.2, 6C-2 / raw / K1-2 unchanged
  python repair_7.py manifest73     build manifest + reproducibility record of research/7-1.3
  python repair_7.py verify73       every manifest row against the file as published now
"""
import hashlib, json, os, subprocess, sys, time
import pandas as pd
from huggingface_hub import hf_hub_download, CommitOperationAdd
import hf_sync
from repair_fo import retry

VERSION = "7-1.3"
BASE = "7-1.2"
HFOUT = f"research/{VERSION}"
OUT = "r73"
K1_CODE_COMMIT = "3180480"          # runner commit of the final 7-1.2 / K1-2 state: research/ must be unchanged since
ADDED = {
    "nse_ca_all": "repair/06b_audit/sources/nse_corporate_actions/all.csv",
    "nse_symbolchange": "repair/06b_audit/probe/nse_symbolchange.csv",
    "nse_namechange": "repair/06b_audit/probe/nse_namechange.csv",
    "symbol_changes_by_isin": "repair/06b_audit/symbol_changes_by_isin.csv",
    "published_7_1_2_links": "research/7-1.2/corporate_actions/factor_links_outside_continuity.csv",
    "published_7_1_2_review_rows": "repair/phase7_1_2_review/apply_symbols_outside_continuity_affected_rows.csv",
}
AUDIT_DIR = "oi_ca_014_audit"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tools"))


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _dl(path, revision=None, cache="/tmp/r73", force=False):
    return retry(hf_hub_download, hf_sync.repo_id(), path, repo_type="dataset", token=hf_sync.api.token, revision=revision,
                 cache_dir=cache, force_download=force)


def _commit(files, msg, base=OUT):
    retry(hf_sync.api.create_commit, hf_sync.repo_id(), repo_type="dataset", commit_message=msg,
          operations=[CommitOperationAdd(path_in_repo=f"{HFOUT}/{os.path.relpath(f, base)}", path_or_fileobj=f) for f in files])


def _lock(version, force=True):
    lk = json.load(open(_dl(f"research/{version}/manifests/input_lock.json", force=force, cache="/tmp/r73l")))
    body = json.dumps({k: v for k, v in lk.items() if k != "lock_sha256"}, indent=1, sort_keys=True)
    assert lk["lock_sha256"] == hashlib.sha256(body.encode()).hexdigest(), f"{version} lock seal broken"
    return lk


def pin73():
    from research import lockfile as LF
    base = _lock(BASE)
    api, rid = hf_sync.api, hf_sync.repo_id()
    lock = {k: v for k, v in base.items() if k != "lock_sha256"}
    lock["files"] = dict(base["files"])
    added = {}
    for name, p in ADDED.items():
        info = api.get_paths_info(rid, [p], repo_type="dataset", expand=True)
        rev = info[0].last_commit.oid
        lp = _dl(p, rev)
        try:
            d = LF.describe_csv(lp, "date")
        except Exception as e:      # ragged NSE text files: hash and size only
            d = {"sha256": sha(lp), "bytes": os.path.getsize(lp), "rows": None, "schema": {}, "note": f"hashed only ({type(e).__name__})"}
        d.update(dataset="reference", name=name, revision=rev)
        lock["files"][p] = d
        added[name] = rev[:12]
    changed = [k for k in base["files"] if base["files"][k] != lock["files"][k]]
    lock.update(research_version=VERSION, base_research_version=BASE, base_lock_sha256=base["lock_sha256"],
                runner_commit=os.environ.get("GITHUB_SHA", ""), created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                purpose="OI-CA-014 shared-ISIN link audit (decision preparation; no methodology change)",
                derivation=f"{BASE} lock unchanged + NSE source files and 7-1.2 OI-CA-014 tables, each at its own revision")
    lock["problems"] = list(base.get("problems", [])) + ([f"base entries changed: {changed}"] if changed else [])
    lock["lock_sha256"] = hashlib.sha256(json.dumps(lock, indent=1, sort_keys=True).encode()).hexdigest()
    os.makedirs(f"{OUT}/manifests", exist_ok=True)
    json.dump(lock, open(f"{OUT}/manifests/input_lock.json", "w"), indent=1, sort_keys=True)
    _commit([f"{OUT}/manifests/input_lock.json"], f"research {VERSION}: input lock derived from {BASE} lock {base['lock_sha256'][:12]}")
    print(json.dumps({"files": len(lock["files"]), "base_files": len(base["files"]), "base_entries_changed": len(changed),
                      "added_revisions": added, "problems": len(lock["problems"])}))
    if lock["problems"]:
        sys.exit(1)


def _locked_reader(lock, cache):
    """Download a locked file at its pinned revision and refuse it unless the SHA-256 equals the lock."""
    def get(path):
        ent = lock["files"][path]
        lp = _dl(path, ent.get("revision") or lock["hf_revision"], cache=cache)
        if sha(lp) != ent["sha256"]:
            raise SystemExit(f"hash mismatch against the {VERSION} lock: {path}")
        return lp
    return get


def _rcsv(p):
    from research import lockfile as LF
    return pd.read_csv(p, dtype=str, keep_default_na=False, encoding=LF.encoding_of(p))


def compute(cache="/tmp/r73a"):
    """Run the audit on the 7-1.3 locked inputs. Returns ({relative path: bytes}, summary, input record)."""
    import audit73 as A
    from research import config as C
    lock = _lock(VERSION)
    get = _locked_reader(lock, cache)
    R = C.REFERENCE_FILES
    fa = _rcsv(get(R["adjustment_factors"]))
    cont = _rcsv(get(R["symbol_continuity"]))
    used = {R["adjustment_factors"], R["symbol_continuity"]}
    # pass 1: full market ISIN membership and the session calendar
    hold, sessions = [], set()
    for y in C.DATASETS["cm"]["years"]:
        p = C.DATASETS["cm"]["pattern"].format(year=y)
        d = pd.read_parquet(get(p), columns=["date", "symbol", "series", "isin"])
        used.add(p)
        d["date"] = d.date.astype(str).str[:10]
        sessions |= set(d.date)
        hold.append(A.isin_holders_from_cm(d))
    h = pd.concat(hold, ignore_index=True)
    holders = (h.groupby(["isin", "symbol"]).agg(first=("first", "min"), last=("last", "max"), rows=("rows", "sum")).reset_index()
               .sort_values(["isin", "first", "symbol"]).reset_index(drop=True))
    sc = A.parse_symbolchange(open(get(ADDED["nse_symbolchange"]), "rb").read().decode("latin-1"))
    # symbols in scope: every symbol of every event that has an extra symbol, everything that carried those ISINs
    # (or the same issuer-equity stem), and NSE symbol-change neighbours two hops out
    pop, _ = A.population(fa.assign(applied=fa.applied.astype(str)), cont, holders)
    ev = fa.merge(pop[["event_symbol", "ex_date"]].drop_duplicates(), left_on=["symbol", "ex_date"], right_on=["event_symbol", "ex_date"])
    scope = set()
    for r in ev.to_dict("records"):
        scope |= set(str(r["apply_symbols"]).split("|"))
        i = str(r["isin"])
        scope |= set(holders[(holders["isin"] == i) | (holders["isin"].str[:9] == i[:9])].symbol) if len(i) == 12 else set()
    for _ in range(2):
        scope |= set(sc[sc.old.isin(scope)].new) | set(sc[sc.new.isin(scope)].old)
    scope.discard("")
    cm, adj = [], []
    xs = set(pop.extra_symbol)
    for y in C.DATASETS["cm"]["years"]:
        p = C.DATASETS["cm"]["pattern"].format(year=y)
        cm.append(pd.read_parquet(get(p), columns=["date", "symbol", "series", "isin", "close", "volume"], filters=[("symbol", "in", sorted(scope))]))
        pa = C.DATASETS["cm_adjusted"]["pattern"].format(year=y)
        adj.append(pd.read_parquet(get(pa), columns=["date", "symbol", "series", "close", "volume", "adj_factor", "adj_close", "adj_volume"],
                                   filters=[("symbol", "in", sorted(xs))]))
        used.add(pa)
    cm = pd.concat(cm, ignore_index=True)
    cm["date"] = cm.date.astype(str).str[:10]
    adj = pd.concat(adj, ignore_index=True)
    adj["date"] = adj.date.astype(str).str[:10]
    ca = _rcsv(get(ADDED["nse_ca_all"]))
    ca["nse_row"] = range(2, len(ca) + 2)
    inp = {"factors": fa, "continuity": cont, "nse_ca": ca, "nse_ca_sha256": lock["files"][ADDED["nse_ca_all"]]["sha256"], "symchg": sc,
           "namechg": _rcsv(get(ADDED["nse_namechange"])), "isin_changes": _rcsv(get(ADDED["symbol_changes_by_isin"])),
           "delisted": _rcsv(get(R["nse_delisted"])), "cm": cm, "adj": adj, "sessions": sorted(sessions), "holders": holders,
           "published": _rcsv(get(ADDED["published_7_1_2_links"])), "published_rows": _rcsv(get(ADDED["published_7_1_2_review_rows"]))}
    used |= {ADDED[k] for k in ADDED} | {R["nse_delisted"]}
    out, summ = A.run_audit(inp)
    files = {f"{AUDIT_DIR}/{k}": v.to_csv(index=False, lineterminator="\n").encode() for k, v in out.items()}
    rec = {"lock_sha256": lock["lock_sha256"], "hf_revision": lock["hf_revision"],
           "inputs": {p: {"sha256": lock["files"][p]["sha256"], "revision": lock["files"][p].get("revision") or lock["hf_revision"]} for p in sorted(used)},
           "audit_code_sha256": sha(A.__file__), "scope_symbols": len(scope), "cm_rows_in_scope": len(cm), "adjusted_rows_in_scope": len(adj),
           "market_isin_holders": len(holders), "sessions": len(sessions)}
    summ = dict(summ, inputs_record=rec)
    files[f"{AUDIT_DIR}/audit_summary.json"] = json.dumps(summ, indent=1, sort_keys=True, default=str).encode()
    return files, summ, rec


def audit73():
    files, summ, rec = compute()
    paths = []
    for rel, b in sorted(files.items()):
        p = f"{OUT}/{rel}"
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, "wb").write(b)
        paths.append(p)
    run = {"runner_commit": os.environ.get("GITHUB_SHA", ""), "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "outputs": {rel: hashlib.sha256(b).hexdigest() for rel, b in sorted(files.items())}}
    os.makedirs(f"{OUT}/reports", exist_ok=True)
    json.dump(run, open(f"{OUT}/reports/audit_run.json", "w"), indent=1, sort_keys=True)
    paths.append(f"{OUT}/reports/audit_run.json")
    _commit(paths, f"research {VERSION}: OI-CA-014 shared-ISIN link audit ({len(files)} files)")
    rc = summ["reconciliation"]
    print(json.dumps({"applied_pairs": rc["applied_pairs"], "applied_events": rc["applied_events"], "extra_symbols": rc["applied_extra_symbols"],
                      "row_event_pairs": rc["row_event_pairs"], "row_event_pairs_published": rc["row_event_pairs_published"],
                      "distinct_rows": rc["distinct_rows_scaled"], "missing": len(rc["pairs_missing_from_rebuild"]),
                      "extra": len(rc["pairs_not_in_published"]), "row_mismatch_pairs": len(rc["pairs_row_count_mismatch"]),
                      "rebuild_mismatch_events": rc["apply_symbols_rebuild_mismatch_events"],
                      "decisions": summ["decisions"], "materiality": summ["materiality"]}))


def determinism73():
    files, _, _ = compute(cache="/tmp/r73d")
    head = hf_sync.api.dataset_info(hf_sync.repo_id()).sha
    rows = []
    for rel, b in sorted(files.items()):
        pub = open(_dl(f"{HFOUT}/{rel}", head, cache="/tmp/r73p", force=True), "rb").read()
        rows.append({"file": rel, "published_sha256": hashlib.sha256(pub).hexdigest(), "recomputed_sha256": hashlib.sha256(b).hexdigest(),
                     "byte_identical": pub == b})
    rep = {"head": head, "runner_commit": os.environ.get("GITHUB_SHA", ""), "process": "fresh process, separate download cache",
           "files": rows, "byte_identical": sum(r["byte_identical"] for r in rows), "total": len(rows)}
    os.makedirs(f"{OUT}/determinism", exist_ok=True)
    json.dump(rep, open(f"{OUT}/determinism/determinism_report.json", "w"), indent=1, sort_keys=True)
    _commit([f"{OUT}/determinism/determinism_report.json"], f"research {VERSION}: determinism re-run of the OI-CA-014 audit")
    print(json.dumps({"byte_identical": rep["byte_identical"], "total": rep["total"]}))
    if rep["byte_identical"] != rep["total"]:
        sys.exit(1)


def compare73():
    from research import config as C
    api, rid = hf_sync.api, hf_sync.repo_id()
    head = api.dataset_info(rid).sha
    tree = lambda d, rev=head: {f.path: (f.lfs.sha256 if getattr(f, "lfs", None) else f.blob_id)
                                for f in api.list_repo_tree(rid, d, repo_type="dataset", recursive=True, revision=rev) if getattr(f, "size", None) is not None}
    commits = list(api.list_repo_commits(rid, repo_type="dataset", revision=head))
    idx = max(i for i, c in enumerate(commits) if f"research {VERSION}" in (c.title or ""))
    pre = commits[idx + 1].commit_id
    rep = {"head": head, "pre_7-1.3_revision": pre, "immutability": {}}
    for d in ("research/7-1", "research/7-1.1", "research/7-1.2"):
        a, b = tree(d, pre), tree(d)
        rep["immutability"][d] = {"files_before": len(a), "files_now": len(b), "changed": sorted(k for k in a if k in b and a[k] != b[k]),
                                  "removed": sorted(set(a) - set(b)), "added": sorted(set(b) - set(a))}
    bm = pd.read_csv(_dl(f"research/{BASE}/manifests/build_manifest.csv", head, cache="/tmp/r73c"), dtype=str, keep_default_na=False)
    rep["manifest_7-1.2_hash_mismatch"] = [r["path"] for r in bm.to_dict("records") if sha(_dl(r["path"], head, cache="/tmp/r73c")) != r["sha256"]]
    rep["manifest_7-1.2_rows"] = len(bm)
    # 6C-2 factors, continuity, adjusted prices and raw CM at HEAD vs the 7-1.2 lock
    lock = _lock(BASE)
    sixc, raw = {}, {}
    for p, ent in sorted(lock["files"].items()):
        if p.startswith(("repair/06c/", "cm_unified/")):
            info = api.get_paths_info(rid, [p], repo_type="dataset", revision=head, expand=True)
            now = info[0].lfs.sha256 if info and getattr(info[0], "lfs", None) else (sha(_dl(p, head, cache="/tmp/r73c")) if info else None)
            (raw if p.startswith("cm_unified/") else sixc)[p] = {"locked": ent["sha256"], "head": now, "same": now == ent["sha256"]}
    rep["6c_files_checked"], rep["6c_files_changed"] = len(sixc), sorted(k for k, v in sixc.items() if not v["same"])
    rep["raw_cm_files_checked"], rep["raw_cm_files_changed"] = len(raw), sorted(k for k, v in raw.items() if not v["same"])
    # a raw file that grew after the lock: rows on or before the cutoff must be byte-for-byte the locked rows
    rep["raw_cm_rows_to_cutoff_identical"] = {}
    for p in rep["raw_cm_files_changed"]:
        a = pd.read_parquet(_dl(p, lock["hf_revision"], cache="/tmp/r73c"))
        b = pd.read_parquet(_dl(p, head, cache="/tmp/r73c"))
        for d_ in (a, b):
            d_["date"] = d_.date.astype(str).str[:10]
        k = ["date", "symbol", "series"]
        a_ = a[a.date <= lock["cutoff_date"]].sort_values(k).reset_index(drop=True)
        b_ = b[b.date <= lock["cutoff_date"]].sort_values(k).reset_index(drop=True)[list(a.columns)]
        h_ = lambda d_: hashlib.sha256(pd.util.hash_pandas_object(d_.astype(str), index=False).values.tobytes()).hexdigest()
        rep["raw_cm_rows_to_cutoff_identical"][p] = {"rows_locked": len(a_), "rows_head": len(b_), "identical": len(a_) == len(b_) and h_(a_) == h_(b_),
                                                    "rows_after_cutoff_head": int((b.date > lock["cutoff_date"]).sum())}
    # K1-2: runner research/ package unchanged since the final 7-1.2 commit
    g = subprocess.run(["git", "diff", "--stat", K1_CODE_COMMIT, "HEAD", "--", "research/"], capture_output=True, text=True, cwd=HERE)
    rep["k1_2_code"] = {"since": K1_CODE_COMMIT, "research_package_diff_lines": len([l for l in g.stdout.splitlines() if l.strip()]),
                        "git_ok": g.returncode == 0}
    # old (7-1.2 published) vs new (7-1.3 rebuilt) population
    pub = pd.read_csv(_dl(ADDED["published_7_1_2_links"], head, cache="/tmp/r73c"), dtype=str, keep_default_na=False)
    new = pd.read_csv(_dl(f"{HFOUT}/{AUDIT_DIR}/00_population.csv", head, cache="/tmp/r73c", force=True), dtype=str, keep_default_na=False)
    imp = pd.read_csv(_dl(f"{HFOUT}/{AUDIT_DIR}/05_adjustment_impact.csv", head, cache="/tmp/r73c", force=True), dtype=str, keep_default_na=False)
    pub["pair_id"] = "CA014:" + pub.event_symbol + ":" + pub.ex_date + ":" + pub.extra_symbol
    m = pub.merge(new, on="pair_id", how="outer", suffixes=("_712", "_713"), indicator=True).merge(imp[["pair_id", "rows_scaled"]], on="pair_id", how="left")
    rows = []
    for r in m.to_dict("records"):
        diffs = [c for c in ("ex_session", "factor", "applied", "event_isin", "continuity_status_between")
                 if r["_merge"] == "both" and str(r.get(f"{c}_712", "")) != str(r.get(f"{c}_713", ""))]
        rb = r.get("extra_symbol_rows_before_ex_session", "")
        scaled = str(r.get("factor_scales_extra_symbol_rows", "")) == "True"
        rows.append({"pair_id": r["pair_id"], "presence": r["_merge"], "fields_differing": "|".join(diffs),
                     "rows_before_ex_session_712": rb, "factor_scales_712": scaled, "rows_scaled_713": r.get("rows_scaled", ""),
                     "rows_agree": (not scaled and str(r.get("rows_scaled", "")) in ("", "0", "nan")) or str(rb) == str(r.get("rows_scaled", ""))})
    ov = pd.DataFrame(rows).sort_values("pair_id")
    os.makedirs(f"{OUT}/validation", exist_ok=True)
    ov.to_csv(f"{OUT}/validation/old_vs_new_pairs.csv", index=False, lineterminator="\n")
    rep["pairs"] = {"total": len(ov), "both": int((ov.presence == "both").sum()), "only_712": int((ov.presence == "left_only").sum()),
                    "only_713": int((ov.presence == "right_only").sum()), "rows_disagree": ov[~ov.rows_agree].pair_id.tolist(),
                    "field_differences": ov[ov.fields_differing != ""][["pair_id", "fields_differing"]].to_dict("records")}
    json.dump(rep, open(f"{OUT}/validation/compare_report.json", "w"), indent=1, sort_keys=True, default=str)
    _commit([f"{OUT}/validation/compare_report.json", f"{OUT}/validation/old_vs_new_pairs.csv"], f"research {VERSION}: old-vs-new and immutability check")
    print(json.dumps({"immutability_changed": {k: len(v["changed"]) + len(v["removed"]) for k, v in rep["immutability"].items()},
                      "files_7_1": {k: v["files_now"] for k, v in rep["immutability"].items()},
                      "manifest_7_1_2_mismatch": len(rep["manifest_7-1.2_hash_mismatch"]), "manifest_rows": rep["manifest_7-1.2_rows"],
                      "6c_checked": rep["6c_files_checked"], "6c_changed": len(rep["6c_files_changed"]),
                      "raw_checked": rep["raw_cm_files_checked"], "raw_changed_files": len(rep["raw_cm_files_changed"]),
                      "raw_to_cutoff_identical": {k.split("/")[-1]: v["identical"] for k, v in rep["raw_cm_rows_to_cutoff_identical"].items()},
                      "k1_code_diff_lines": rep["k1_2_code"]["research_package_diff_lines"], "git_ok": rep["k1_2_code"]["git_ok"],
                      "pairs": {k: (len(v) if isinstance(v, list) else v) for k, v in rep["pairs"].items()}}))


def manifest73():
    import platform
    api, rid = hf_sync.api, hf_sync.repo_id()
    head = api.dataset_info(rid).sha
    outs = [f for f in api.list_repo_tree(rid, HFOUT, repo_type="dataset", recursive=True, revision=head) if getattr(f, "size", None) is not None]
    rows = []
    for f in sorted(outs, key=lambda f: f.path):
        if "/manifests/build_manifest" in f.path or "/manifests/reproducibility" in f.path:
            continue
        lp = _dl(f.path, head, cache="/tmp/r73m", force=True)
        rows.append({"path": f.path, "sha256": sha(lp), "bytes": os.path.getsize(lp),
                     "rows": len(pd.read_csv(lp, dtype=str, keep_default_na=False)) if lp.endswith(".csv") else ""})
    bm = pd.DataFrame(rows)
    lock = _lock(VERSION)
    git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True, cwd=HERE).stdout.strip()
    rp = {"research_version": VERSION, "base_version": BASE, "hf_head_at_manifest": head, "lock_sha256": lock["lock_sha256"],
          "lock_hf_revision": lock["hf_revision"], "cutoff_date": lock["cutoff_date"], "adjustment_version": lock.get("adjustment_version"),
          "runner_commit": os.environ.get("GITHUB_SHA", "") or git("rev-parse", "HEAD"),
          "code_sha256": {p: sha(os.path.join(HERE, p)) for p in ("tools/audit73.py", "repair_73.py", "tests/test_audit73.py")},
          "python": platform.python_version(), "pandas": pd.__version__,
          "recipe": ["repair_7.py pin73", "repair_7.py audit73", "repair_7.py determinism73", "repair_7.py compare73", "repair_7.py manifest73", "repair_7.py verify73"],
          "outputs": len(bm), "research_loader_version": "7-1.2 (unchanged; 7-1.3 is an audit version with no methodology change)"}
    os.makedirs(f"{OUT}/manifests", exist_ok=True)
    bm.to_csv(f"{OUT}/manifests/build_manifest.csv", index=False, lineterminator="\n")
    json.dump(rp, open(f"{OUT}/manifests/reproducibility.json", "w"), indent=1, sort_keys=True)
    _commit([f"{OUT}/manifests/build_manifest.csv", f"{OUT}/manifests/reproducibility.json"], f"research {VERSION}: build manifest")
    print(json.dumps({"outputs": len(bm)}))


def verify73():
    api, rid = hf_sync.api, hf_sync.repo_id()
    head = api.dataset_info(rid).sha
    bm = pd.read_csv(_dl(f"{HFOUT}/manifests/build_manifest.csv", head, cache="/tmp/r73v", force=True), dtype=str, keep_default_na=False)
    bad = [r["path"] for r in bm.to_dict("records") if sha(_dl(r["path"], head, cache="/tmp/r73v", force=True)) != r["sha256"]]
    tree = {f.path for f in api.list_repo_tree(rid, HFOUT, repo_type="dataset", recursive=True, revision=head) if getattr(f, "size", None) is not None}
    extra = sorted(p.split(f"{HFOUT}/")[1] for p in tree - set(bm.path) if "/manifests/build_manifest" not in p and "/manifests/reproducibility" not in p)
    print(json.dumps({"rows": len(bm), "hash_mismatch": len(bad), "files_not_listed": extra}))
    if bad:
        sys.exit(1)
