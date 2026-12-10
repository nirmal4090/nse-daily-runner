"""Task 2: rebuild every research/7-1 output at the runner commit that produced it, from the same locked inputs, and
compare with the published file: sha256, bytes, rows, schema, column order, primary-key uniqueness, logical content
(canonical form) and record order. Every difference is listed with its cause."""
import hashlib, json, os, subprocess, sys
import pandas as pd
import pyarrow.parquet as pq

BASE = "research/7-1"
PK = {
    "open_items/research_open_items.csv": ["issue_id"], "open_items/reconciliation_legacy_register.csv": ["legacy_issue_id"],
    "open_items/reconciliation_phase2_checks.csv": ["check"], "universe/trading_sessions.csv": ["session"],
    "universe/cm_universe_spells.csv": ["symbol", "series"], "universe/cm_universe_daily_counts.csv": ["session"],
    "universe/cm_universe_nontraded_days.parquet": ["date", "symbol", "series"], "security_master/security_master.csv": ["symbol"],
    "security_master/symbol_spells.csv": ["security_id", "symbol"], "membership/index_membership.csv": ["index_name", "symbol", "membership_start_date"],
    "membership/nifty50_daily_members.parquet": ["date", "symbol"], "membership/index_coverage_matrix.csv": ["index_name"],
    "ca_events/ca_events.csv": ["event_id"], "fo_reference/contract_master.parquet": ["instrument", "symbol", "expiry", "strike", "option_type"],
    "fo_reference/expiries.csv": ["symbol", "group", "expiry"], "fo_reference/lot_sizes.csv": ["symbol", "expiry", "instrument", "from_date"],
    "fo_reference/stock_eligibility_spells.csv": ["symbol", "first_session"], "prices/price_coverage_by_year.csv": ["year"],
    "validation/phase7_tests.csv": ["name"], "manifests/exclusion_manifest.csv": ["dataset", "key", "reason"],
    "manifests/build_manifest.csv": ["path"],
}
# declared volatile content: generated at run time, not derived from inputs
VOLATILE_COLS = {"open_items/research_open_items.csv": {"updated_at": "timestamp generation (7-1 wrote the build time; fixed to a date in 7-1.1)"}}
VOLATILE_JSON = {"built_utc": "timestamp generation", "created_utc": "timestamp generation", "run_id": "timestamp generation (run id holds the time)",
                 "hf_revision_outputs_read": "input variation: HF head moved (new commits outside research/7-1)",
                 "lock_sha256@manifests/input_lock.json": "derived from created_utc (seal covers the timestamp)"}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def jdiff(a, b, path=""):
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            out += jdiff(a.get(k, "<missing>"), b.get(k, "<missing>"), f"{path}.{k}" if path else k)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            out += jdiff(x, y, f"{path}[{i}]")
    elif a != b:
        out.append(path)
    return out


def compare(rel, pub, new):
    r = {"file": rel, "published_sha256": sha(pub), "rebuilt_sha256": sha(new), "published_bytes": os.path.getsize(pub),
         "rebuilt_bytes": os.path.getsize(new)}
    r["byte_identical"] = r["published_sha256"] == r["rebuilt_sha256"]
    diffs, cause = [], []
    if rel.endswith(".json"):
        a, b = json.load(open(pub)), json.load(open(new))
        d = jdiff(a, b)
        for p in d:
            leaf = p.split(".")[-1].split("[")[0]
            key = f"{leaf}@{rel}" if f"{leaf}@{rel}" in VOLATILE_JSON else leaf
            why = VOLATILE_JSON.get(key)
            if why is None and p.startswith("outputs.") and rel.endswith("build_report.json"):
                why = None
            diffs.append(p)
            cause.append(why or "UNEXPLAINED")
        r.update(rows_published=None, rows_rebuilt=None, schema_equal=None, column_order_equal=None, pk_unique=None,
                 record_order_equal=None, logical_equal=all(c != "UNEXPLAINED" for c in cause), differing_fields=";".join(diffs)[:2000],
                 cause=";".join(sorted(set(cause))) if cause else ("none" if r["byte_identical"] else "serialization"))
        return r
    if rel.endswith(".parquet"):
        ta, tb = pq.read_table(pub), pq.read_table(new)
        r["schema_equal"] = ta.schema.equals(tb.schema, check_metadata=False)
        A, B = ta.to_pandas(), tb.to_pandas()
        A, B = A.astype(str), B.astype(str)
    else:
        A = pd.read_csv(pub, dtype=str, keep_default_na=False)
        B = pd.read_csv(new, dtype=str, keep_default_na=False)
        r["schema_equal"] = list(A.columns) == list(B.columns)
    r["column_order_equal"] = list(A.columns) == list(B.columns)
    r["rows_published"], r["rows_rebuilt"] = len(A), len(B)
    pk = PK.get(rel)
    r["primary_key"] = ";".join(pk) if pk else None
    r["pk_unique"] = (not A.duplicated(pk).any() and not B.duplicated(pk).any()) if pk and all(c in A.columns for c in pk) else None
    vol = VOLATILE_COLS.get(rel, {})
    keep = [c for c in A.columns if c not in vol]
    r["record_order_equal"] = list(A.columns) == list(B.columns) and len(A) == len(B) and A[keep].reset_index(drop=True).equals(B[keep].reset_index(drop=True))
    if pk and all(c in A.columns for c in pk) and list(A.columns) == list(B.columns):
        a2 = A[keep].sort_values(pk + [c for c in keep if c not in pk]).reset_index(drop=True)
        b2 = B[keep].sort_values(pk + [c for c in keep if c not in pk]).reset_index(drop=True)
        r["logical_equal"] = a2.equals(b2)
    else:
        r["logical_equal"] = list(A.columns) == list(B.columns) and A[keep].sort_values(keep).reset_index(drop=True).equals(B[keep].sort_values(keep).reset_index(drop=True))
    if not r["byte_identical"]:
        cols = [c for c in A.columns if c in B.columns and len(A) == len(B) and not A[c].reset_index(drop=True).equals(B[c].reset_index(drop=True))]
        r["differing_fields"] = ";".join(cols)
        if set(cols) <= set(vol) and cols:
            r["cause"] = ";".join(sorted({vol[c] for c in cols}))
        elif r["logical_equal"] and not r["record_order_equal"]:
            r["cause"] = "unstable ordering"
        elif r["logical_equal"]:
            r["cause"] = "serialization"
        else:
            r["cause"] = "UNEXPLAINED"
    else:
        r["differing_fields"], r["cause"] = "", "none"
    return r


def build_manifest_rows(pub, new, actual):
    """Row-level check of the 7-1 build manifest: for each path whose hash differs, compare both recorded hashes with the
    sha256 of the file as published now. A published row that does not match the published file is a genuine defect of
    the 7-1 manifest, not a rebuild difference."""
    A = pd.read_csv(pub, dtype=str, keep_default_na=False).set_index("path")
    B = pd.read_csv(new, dtype=str, keep_default_na=False).set_index("path")
    out, why = [], set()
    for p in sorted(set(A.index) | set(B.index)):
        a = A.sha256.get(p); b = B.sha256.get(p); f = actual.get(p.split("research/7-1/", 1)[-1])
        if a == b:
            continue
        out.append(f"{p}: published={str(a)[:12]} rebuilt={str(b)[:12]} file_now={str(f)[:12]}")
        if a != f and b == f:
            why.add("genuine difference: the published 7-1 build manifest records a hash that does not match the published file "
                    "(it hashed the version on HF before the same commit replaced it); the rebuild records the published file's hash")
        else:
            why.add("UNEXPLAINED")
    return {"differing_rows": " | ".join(out)[:2000], "cause": ";".join(sorted(why)) or "UNEXPLAINED", "logical_equal": False}
