"""OI-PL-002 safeguards: research code must use the approved loader path. Scans studies/ and research/ source files."""
import os, re, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from research import config as C

ALLOWED_RAW = {"research/config.py", "research/loader.py"}       # the guard itself names the refused paths
FORBIDDEN_CALLS = re.compile(r"hf_hub_download|snapshot_download|HfFileSystem|hf://|read_parquet\(\s*['\"]https?://")


def _py(dirname):
    d = os.path.join(ROOT, dirname)
    for base, _, files in os.walk(d):
        for f in files:
            if f.endswith((".py", ".ipynb")):
                p = os.path.join(base, f)
                yield os.path.relpath(p, ROOT).replace(os.sep, "/"), open(p, encoding="utf-8", errors="replace").read()


def _raw_refs(src):
    pats = list(C.REFUSED_FOR_RESEARCH) + ["cm_unified/"]
    return [p for p in pats if p in src]


def test_studies_use_only_the_loader():
    bad = []
    for rel, src in _py("studies"):
        if _raw_refs(src) or FORBIDDEN_CALLS.search(src):
            bad.append(rel)
        if "official_run" not in src:
            bad.append(rel + " (no official_run)")
        if re.search(r"pit\.returns\(", src):
            bad.append(rel + " (pit.returns instead of loader.returns)")
    assert not bad, bad


def test_research_package_has_no_direct_hf_reads_or_raw_paths():
    bad = []
    for rel, src in _py("research"):
        if FORBIDDEN_CALLS.search(src):
            bad.append(rel)
        if rel not in ALLOWED_RAW and rel != "research/open_items_spec.py" and _raw_refs(src):
            bad.append(rel + " raw path")
    assert not bad, bad


def test_scanner_detects_a_violation(tmp_path):
    src = 'import pandas as pd\npd.read_parquet("hf://datasets/x/fo_unified/fo_2020.parquet")\n'
    assert _raw_refs(src) and FORBIDDEN_CALLS.search(src)
