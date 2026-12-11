"""OI-PL-002 / OI-PL-007 safeguards: research code must use the approved loader path. Scans studies/ and research/ source
files with research.access_policy.scan (the same scanner official runs rely on)."""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from research import access_policy as AP

# Only the findings each guard file needs are allowed there: config/spec name the refused paths, the loader implements
# returns() on top of pit.returns and its own internals, access_policy defines the patterns. Direct HF access is never allowed.
ALLOWED = {"research/config.py": ("raw_path:",), "research/open_items_spec.py": ("raw_path:", "low_level_returns"),
           "research/loader.py": ("low_level_returns", "loader_internals"), "research/access_policy.py": ("*",)}


def _py(dirname):
    d = os.path.join(ROOT, dirname)
    for base, _, files in os.walk(d):
        for f in files:
            if f.endswith((".py", ".ipynb")):
                p = os.path.join(base, f)
                yield os.path.relpath(p, ROOT).replace(os.sep, "/"), open(p, encoding="utf-8", errors="replace").read()


def test_studies_use_only_the_loader():
    bad = []
    for rel, src in _py("studies"):
        f = AP.scan(src)
        if f:
            bad.append(f"{rel}: {f}")
        if "official_run" not in src:
            bad.append(rel + " (no official_run)")
    assert not bad, bad


def test_research_package_has_no_direct_hf_reads_or_raw_paths():
    bad = []
    for rel, src in _py("research"):
        ok = ALLOWED.get(rel, ())
        f = [x for x in AP.scan(src) if not ("*" in ok or any(x.startswith(a) for a in ok))]
        if f:
            bad.append(f"{rel}: {f}")
    assert not bad, bad


def test_scanner_detects_violations():
    cases = {
        'pd.read_parquet("hf://datasets/x/fo_unified/fo_2020.parquet")': {"raw_path:fo_unified/", "hf_url"},
        'from huggingface_hub import hf_hub_download': {"direct_hf_client"},
        'requests.get("https://huggingface.co/datasets/x/resolve/main/cm_unified/cm_2020.parquet")': {"hf_url", "raw_path:cm_unified/"},
        'os.environ["HF_TOKEN"]': {"hf_token"},
        'r = pit.returns(px, sessions)': {"low_level_returns"},
        'ret = px.adjusted_close.pct_change()': {"returns_from_prices"},
        'df = ld._parquet("cm", 2020)': {"loader_internals"},
        'pd.read_csv("https://example.org/x.csv")': {"remote_read"},
    }
    for src, want in cases.items():
        assert want <= set(AP.scan(src)), (src, AP.scan(src))


def test_scanner_known_gaps_are_real():
    # A researcher CAN bypass the static scan; these cases are documented in KNOWN_GAPS and OI-PL-002 stays OPEN.
    obfuscated = 'p = "cm_" + "unif" + "ied/cm_2020.parquet"\nimport importlib\nh = importlib.import_module("huggingface" + "_hub")'
    assert AP.scan(obfuscated) == []
    assert len(AP.KNOWN_GAPS) >= 4


def test_lineage_check_rejects_incomplete_records():
    lock = {"lock_sha256": "L", "cutoff_date": "2026-12-04", "files": {"a.csv": {"sha256": "h"}}}
    from research import config as C
    good = {"q1_data_version": {"research_version": C.RESEARCH_VERSION, "input_lock_sha256": "L", "cutoff_date": "2026-12-04"},
            "q2_inputs": {"a.csv": "h"}, "q6_restrictions": {"overrides": [{"check": "x", "reason": "r", "operator": "o"}]},
            "q7_point_in_time_rules": {"k1_rule_version": "K1-2"}, "checks_failed": []}
    assert AP.verify_lineage(good, lock) == []
    bad = {**good, "q1_data_version": {**good["q1_data_version"], "input_lock_sha256": "X"}, "q2_inputs": {"b.csv": "h"},
           "q6_restrictions": {"overrides": [{"check": "x", "reason": "", "operator": "o"}]}, "q7_point_in_time_rules": {}}
    p = AP.verify_lineage(bad, lock)
    assert len(p) == 4
