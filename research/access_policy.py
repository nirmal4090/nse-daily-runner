"""OI-PL-002 / OI-PL-007 safeguards, shared by the CI test and by official_run().

scan(src): static findings for research code (studies/ and research/). It detects literal raw paths, direct HF access,
low-level return computation and returns computed from prices. It cannot detect obfuscated access (paths built at run
time, exec/importlib, subprocess downloads, a second HF client in another file outside the scanned folders); those are
listed in KNOWN_GAPS and tested as gaps, so the limitation stays visible.

verify_lineage(record, lock): the run record of an official run must name the research version, the exact input lock,
the K1 rule version, every file read with its locked hash, and a reason and operator for every override."""
import re
from . import config as C

RAW_PATHS = sorted(set(C.REFUSED_FOR_RESEARCH) | {"cm_unified/", "fo_unified/", "delivery_unified/", "participant_unified/"})
FORBIDDEN = [
    ("direct_hf_client", re.compile(r"\bhf_hub_download\b|\bsnapshot_download\b|\bHfFileSystem\b|\bHfApi\b|\bhuggingface_hub\b")),
    ("hf_url", re.compile(r"hf://|huggingface\.co/|/resolve/main/")),
    ("hf_token", re.compile(r"HF_TOKEN|HUGGING_FACE_HUB_TOKEN")),
    ("remote_read", re.compile(r"read_(?:parquet|csv|json|table)\(\s*['\"]https?://")),
    ("low_level_returns", re.compile(r"\bpit\.returns\(")),
    ("returns_from_prices", re.compile(r"\.pct_change\(|adjusted_close\s*\.\s*shift\(|/\s*\w+\[['\"]adjusted_close['\"]\]\.shift\(")),
    ("loader_internals", re.compile(r"\._parquet\(|\.read_path\(|\._cache\b")),
]
KNOWN_GAPS = ("path built at run time (e.g. 'cm_' + 'unified/')", "exec / eval / importlib", "subprocess or shell download (curl, wget)",
              "code outside studies/ and research/", "data copied locally before the run")


def scan(src):
    out = [f"raw_path:{p}" for p in RAW_PATHS if p in src]
    out += [name for name, rx in FORBIDDEN if rx.search(src)]
    return out


def verify_lineage(rec, lock):
    """Problems with an official run record (empty list = valid)."""
    p = []
    q1 = rec.get("q1_data_version", {})
    if q1.get("research_version") != C.RESEARCH_VERSION:
        p.append(f"research_version {q1.get('research_version')} != {C.RESEARCH_VERSION}")
    if q1.get("input_lock_sha256") != lock.get("lock_sha256"):
        p.append("input_lock_sha256 does not match the lock")
    if q1.get("cutoff_date") != lock.get("cutoff_date"):
        p.append("cutoff differs from the lock")
    if not rec.get("q7_point_in_time_rules", {}).get("k1_rule_version"):
        p.append("k1_rule_version missing")
    for path, h in (rec.get("q2_inputs") or {}).items():
        if path not in lock.get("files", {}):
            p.append(f"file read outside the lock: {path}")
        elif lock["files"][path]["sha256"] != h:
            p.append(f"file hash differs from the lock: {path}")
    for o in rec.get("q6_restrictions", {}).get("overrides", []):
        if not (o.get("reason") and o.get("operator")):
            p.append(f"override without reason/operator: {o.get('check')}")
    if rec.get("checks_failed"):
        p.append(f"{len(rec['checks_failed'])} loader checks failed")
    return p
