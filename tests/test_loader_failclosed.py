"""Phase 7A fail-closed tests on a small synthetic dataset (no network, no market data).
Each test builds a fixture tree laid out like the HF dataset, locks it, then breaks one thing."""
import copy, hashlib, json, os, shutil, sys
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from research import config as C
from research import loader as L
from research import lockfile as LF

YEARS = [2004, 2005]


def _cm(year):
    d = [f"{year}-01-0{i}" for i in (3, 4, 5)]
    return pd.DataFrame({"date": d * 2, "symbol": ["AAA"] * 3 + ["BBB"] * 3, "series": ["EQ"] * 6, "isin": [""] * 6,
                         "open": [10.0, 11, 12, 20, 21, 22], "high": [10.5, 11.5, 12.5, 20.5, 21.5, 22.5],
                         "low": [9.5, 10.5, 11.5, 19.5, 20.5, 21.5], "close": [10.0, 11, 12, 20, 21, 22],
                         "last": [10.0, 11, 12, 20, 21, 22], "prev_close": [9.0, 10, 11, 19, 20, 21],
                         "volume": [100, 100, 100, 200, 200, 200], "value_rs": [1.0] * 6, "trades": [1] * 6, "source": ["t"] * 6})


def build(root, cutoff="2005-01-04"):
    os.makedirs(f"{root}/cm_unified", exist_ok=True)
    os.makedirs(f"{root}/repair/06c/cm_adjusted", exist_ok=True)
    built = {}
    for y in YEARS:
        cm = _cm(y)
        cm.to_parquet(f"{root}/cm_unified/cm_{y}.parquet", index=False)
        a = cm.copy()
        a["adj_factor"] = 1.0
        for c in ("open", "high", "low", "close", "last", "prev_close"):
            a[f"adj_{c}"] = a[c]
        a["adj_volume"] = a.volume.astype(float)
        a["adjustment_version"] = C.ADJUSTMENT_VERSION
        a.to_parquet(f"{root}/repair/06c/cm_adjusted/cm_adjusted_{y}.parquet", index=False)
        built[str(y)] = {"cm_unified_sha256": L.sha256(f"{root}/cm_unified/cm_{y}.parquet"), "rows": len(cm), "last_date": cm.date.max()}
    fac = pd.DataFrame({"symbol": ["AAA"], "ex_date": ["2005-01-04"], "apply_symbols": ["AAA"], "applied": ["False"],
                        "status": ["not_applied:boundary_inconsistent"], "version": [C.ADJUSTMENT_VERSION], "parser_version": [C.PARSER_VERSION]})
    os.makedirs(f"{root}/repair/06c", exist_ok=True)
    fac.to_csv(f"{root}/{C.REFERENCE_FILES['adjustment_factors']}", index=False)
    json.dump({"built_from_cm_unified": built, "version": C.ADJUSTMENT_VERSION, "parser_version": C.PARSER_VERSION,
               "factors_sha256": L.sha256(f"{root}/{C.REFERENCE_FILES['adjustment_factors']}")},
              open(f"{root}/repair/06c/cm_adjusted/summary.json", "w"))
    tables = {
        "cm_spike_quarantine": pd.DataFrame({"date": ["2005-01-04"], "symbol": ["BBB"], "series": ["EQ"], "label": ["quarantine:unresolved_one_day_spike"]}),
        "register_records": pd.DataFrame({"issue_id": ["P3-unresolved_cm_ohlc"], "date": ["2004-01-04"], "contract_or_key": ["AAA|EQ"]}),
        "cm_extreme_move_labels": pd.DataFrame({"date": ["2005-01-05"], "symbol": ["AAA"], "series": ["EQ"], "label": ["unresolved_no_ca_evidence"]}),
        "prev_close_2001_07_02": pd.DataFrame(columns=["date", "symbol", "series", "label"]),
        "candidate_unrecorded_ca": pd.DataFrame(columns=["date", "symbol", "series"]),
        "ca_coverage_by_symbol": pd.DataFrame({"symbol": ["BBB"], "no_ca_records": ["True"]}),
    }
    for n, df in tables.items():
        p = f"{root}/{C.REFERENCE_FILES[n]}"
        os.makedirs(os.path.dirname(p), exist_ok=True)
        df.to_csv(p, index=False)
    return make_lock(root, cutoff)


def make_lock(root, cutoff):
    files = {}
    for y in YEARS:
        for ds in ("cm", "cm_adjusted"):
            p = C.DATASETS[ds]["pattern"].format(year=y)
            files[p] = dict(LF.describe_parquet(f"{root}/{p}", C.DATASETS[ds]["key"]), dataset=ds, year=y)
    files[C.DATASETS["cm_adjusted"]["meta"]] = LF.describe_json(f"{root}/{C.DATASETS['cm_adjusted']['meta']}")
    for n in ("adjustment_factors", "cm_spike_quarantine", "register_records", "cm_extreme_move_labels", "prev_close_2001_07_02",
              "candidate_unrecorded_ca", "ca_coverage_by_symbol"):
        files[C.REFERENCE_FILES[n]] = LF.describe_csv(f"{root}/{C.REFERENCE_FILES[n]}")
    lock = {"research_version": C.RESEARCH_VERSION, "hf_revision": "fixture", "cutoff_date": cutoff, "files": files, "problems": []}
    return seal(lock)


def seal(lock):
    lock = {k: v for k, v in lock.items() if k != "lock_sha256"}
    lock["lock_sha256"] = hashlib.sha256(json.dumps(lock, indent=1, sort_keys=True).encode()).hexdigest()
    return lock


@pytest.fixture
def env(tmp_path):
    root = str(tmp_path / "ds")
    lock = build(root)
    fetch = lambda p, r: os.path.join(root, p)
    return root, lock, fetch


ACK = [L.Override("restriction:OI-CA-001", "fixture spans 2004", "test-operator")]


def test_happy_path_loads_and_records(env):
    root, lock, fetch = env
    ld = L.ResearchLoader(lock, fetch, overrides=ACK)
    df = ld.cm("2004-01-01", "2005-01-04")
    # 2004: 6 rows - 1 P3 quarantine; 2005: rows up to cutoff (01-03, 01-04) = 4 - 1 spike
    assert len(df) == 5 + 3
    assert set(df.columns) >= {"raw_close", "adjusted_close", "adjustment_factor", "adjustment_version", "adjustment_coverage_status"}
    reasons = {e["reason"] for e in ld.exclusions}
    assert {"quarantine:unresolved_one_day_spike", "quarantine:unresolved_cm_ohlc", "after_research_cutoff"} <= reasons
    m = ld.manifest()
    assert m["overrides"] and m["checks_failed"] == []
    assert (df[df.date < "2005-01-01"].adjustment_coverage_status == "incomplete_pre_2005").all()
    assert (df[(df.symbol == "BBB") & (df.date >= "2005-01-01")].adjustment_coverage_status == "no_ca_record_for_symbol").all()


def test_hash_mismatch(env):
    root, lock, fetch = env
    p = f"{root}/cm_unified/cm_2005.parquet"
    df = pd.read_parquet(p)
    df.loc[0, "close"] = 99.0
    df.to_parquet(p, index=False)
    with pytest.raises(L.HashMismatch):
        L.ResearchLoader(lock, fetch).cm("2005-01-01", "2005-01-04")


def test_missing_source(env):
    root, lock, fetch = env
    os.remove(f"{root}/repair/06c/cm_adjusted/cm_adjusted_2005.parquet")
    with pytest.raises(L.MissingSource):
        L.ResearchLoader(lock, fetch).cm("2005-01-01", "2005-01-04")


def test_file_not_in_lock(env):
    root, lock, fetch = env
    lk = copy.deepcopy(lock)
    del lk["files"]["cm_unified/cm_2005.parquet"]
    with pytest.raises(L.MissingSource):
        L.ResearchLoader(seal(lk), fetch).cm("2005-01-01", "2005-01-04")


def test_schema_change(env):
    root, lock, fetch = env
    lk = copy.deepcopy(lock)
    lk["files"]["cm_unified/cm_2005.parquet"]["schema"]["new_col"] = "double"
    with pytest.raises(L.SchemaChange):
        L.ResearchLoader(seal(lk), fetch).cm("2005-01-01", "2005-01-04")


def test_row_count_change(env):
    root, lock, fetch = env
    lk = copy.deepcopy(lock)
    lk["files"]["cm_unified/cm_2005.parquet"]["rows"] += 1
    with pytest.raises(L.RowCountChange):
        L.ResearchLoader(seal(lk), fetch).cm("2005-01-01", "2005-01-04")


def test_duplicate_key(env, tmp_path):
    root, lock, fetch = env
    p = f"{root}/cm_unified/cm_2005.parquet"
    df = pd.read_parquet(p)
    pd.concat([df, df.iloc[:1]]).to_parquet(p, index=False)
    lk = make_lock_after_edit(root, lock)
    with pytest.raises((L.DuplicateKey, L.StaleDerived)):
        L.ResearchLoader(lk, fetch).cm("2005-01-01", "2005-01-04")


def make_lock_after_edit(root, lock):
    return make_lock(root, lock["cutoff_date"])


def test_stale_cm_adjusted(env):
    """cm_unified changed after cm_adjusted was built: the new file is re-locked, but cm_adjusted still names the old hash."""
    root, lock, fetch = env
    p = f"{root}/cm_unified/cm_2005.parquet"
    df = pd.read_parquet(p)
    df.loc[0, "volume"] = 101
    df.to_parquet(p, index=False)
    with pytest.raises(L.StaleDerived):
        L.ResearchLoader(make_lock_after_edit(root, lock), fetch).cm("2005-01-01", "2005-01-04")


def test_version_incompatible(env):
    root, lock, fetch = env
    sp = f"{root}/repair/06c/cm_adjusted/summary.json"
    s = json.load(open(sp))
    s["version"] = "6C-1"
    json.dump(s, open(sp, "w"))
    with pytest.raises(L.VersionIncompatible):
        L.ResearchLoader(make_lock_after_edit(root, lock), fetch).cm("2005-01-01", "2005-01-04")


def test_after_cutoff(env):
    root, lock, fetch = env
    with pytest.raises(L.AfterCutoff):
        L.ResearchLoader(lock, fetch).cm("2005-01-01", "2005-01-05")


def test_refused_paths(env):
    root, lock, fetch = env
    ld = L.ResearchLoader(lock, fetch)
    for p in ("fo_unified/fo_2005.parquet", "delivery_unified/delivery_2005.parquet", "fpi/x.csv", "reference/lot_sizes.csv"):
        with pytest.raises(L.RefusedPath):
            ld.read_path(p)


def test_restriction_needs_override(env):
    root, lock, fetch = env
    with pytest.raises(L.Restricted):
        L.ResearchLoader(lock, fetch).cm("2004-01-01", "2004-12-31")


def test_integrity_checks_not_overridable(env):
    root, lock, fetch = env
    for chk in ("hash_mismatch", "stale_derived", "after_cutoff"):
        with pytest.raises(L.LoaderError):
            L.ResearchLoader(lock, fetch, overrides=[L.Override(chk, "x", "y")])


def test_undocumented_override_refused(env):
    root, lock, fetch = env
    with pytest.raises(L.LoaderError):
        L.ResearchLoader(lock, fetch, overrides=[L.Override("restriction:OI-CA-001", "", "")])


def test_tampered_lock_refused(env):
    root, lock, fetch = env
    lk = copy.deepcopy(lock)
    lk["cutoff_date"] = "2030-01-01"      # edited without resealing
    with pytest.raises(L.HashMismatch):
        L.ResearchLoader(lk, fetch)


def test_lock_with_problems_refused(env):
    root, lock, fetch = env
    lk = copy.deepcopy(lock)
    lk["problems"] = ["x"]
    with pytest.raises(L.LoaderError):
        L.ResearchLoader(seal(lk), fetch)


def test_no_value_changed(env):
    root, lock, fetch = env
    df = L.ResearchLoader(lock, fetch, overrides=ACK).cm("2004-01-01", "2005-01-04")
    src = pd.concat([_cm(2004), _cm(2005)])
    m = df.merge(src, on=["date", "symbol", "series"])
    assert (m.raw_close == m.close).all() and (m.raw_open == m.open).all() and len(m) == len(df)
