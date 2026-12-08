"""Phase 4 close-out (read-only on originals).

  python repair_closeout.py

1. Supplementary SHA-256 manifest: every original file at main that is not in the Phase 1 baseline, or whose content
   differs from it -> repair/01_inventory/supplement_<UTC date>.csv (+ .md).
2. Unresolved-issue register -> repair/unresolved_register.csv (one line per open issue) and
   repair/unresolved_register_records.csv (one line per quarantined record).
One commit. Prints counts only.
"""
import hashlib, os, time
import pandas as pd
from huggingface_hub import hf_hub_download, CommitOperationAdd
import hf_sync
from repair_inventory import ROOTS
from repair_fo import retry

BASE = "d5c22031a140edb14213af717228d7d30f60fd6c"


def main():
    api, rid = hf_sync.api, hf_sync.repo_id()
    rev = api.dataset_info(rid).sha
    day = time.strftime("%Y-%m-%d", time.gmtime())
    get = lambda p, r="main": retry(hf_hub_download, rid, p, repo_type="dataset", revision=r, token=api.token, cache_dir="/tmp/c")
    man = pd.read_csv(get("repair/01_inventory/manifest.csv"), dtype=str).set_index("path")
    rows = []
    for e in api.list_repo_tree(rid, repo_type="dataset", recursive=True, expand=False, revision=rev):
        if not hasattr(e, "size") or not e.path.startswith(ROOTS):
            continue
        inb = e.path in man.index
        if inb and man.at[e.path, "git_blob_id"] == e.blob_id:
            continue
        sha = e.lfs.sha256 if getattr(e, "lfs", None) else None
        if sha is None:
            p = get(e.path, rev)
            sha = hashlib.sha256(open(p, "rb").read()).hexdigest()
            os.remove(p)
        rows.append({"path": e.path, "bytes": e.size, "sha256": sha, "git_blob_id": e.blob_id, "revision": rev,
                     "recorded_utc": time.strftime("%Y-%m-%d %H:%M", time.gmtime()),
                     "status": "changed_since_baseline" if inb else "added_after_baseline",
                     "baseline_sha256": man.at[e.path, "sha256"] if inb else ""})
    sup = pd.DataFrame(rows, columns=["path", "bytes", "sha256", "git_blob_id", "revision", "recorded_utc", "status", "baseline_sha256"])
    os.makedirs("co", exist_ok=True)
    sup.to_csv(f"co/supplement_{day}.csv", index=False)
    open(f"co/supplement_{day}.md", "w").write(
        f"# Supplementary manifest {day}\n\nBaseline: `{BASE}` (repair/01_inventory/manifest.csv). This file covers original files "
        f"at revision `{rev}` that were added after the baseline or differ from it.\n\n"
        f"| Status | Files |\n|---|---|\n" + "".join(f"| {k} | {v} |\n" for k, v in sup.status.value_counts().items()))
    # register
    q = pd.read_csv(get("repair/04_fo/implementation/quarantine_log.csv"), dtype=str, keep_default_na=False)
    rec = pd.DataFrame({"issue_id": "P4-" + q.quarantine_reason.str.split(";").str[0], "dataset": "fo_bhav", "date": q.date,
                        "source_path": q.source_path, "raw_line": q.raw_line, "source_sha256": q.source_sha256,
                        "contract_or_key": q.contract_id, "reason": q.quarantine_reason, "status": q.status})
    cm = pd.DataFrame([{"issue_id": "P3-unresolved_cm_ohlc", "dataset": "cm_bhav", "date": "2002-01-07", "source_path": "",
                        "raw_line": "", "source_sha256": "", "contract_or_key": s, "reason": "unresolved_cm_ohlc",
                        "status": "quarantined_reinstatable"} for s in ("BAGYAMETAL|EQ", "ORISSACEM|EQ")])
    rec = pd.concat([cm, rec], ignore_index=True)
    reg = [
        ("P3-unresolved_cm_ohlc", 3, "cm_bhav", 2, "quarantined", "unresolved_cm_ohlc", "repair/03_cm/ohlc/cm_ohlc_investigation.csv",
         "Approved quarantine (Phase 3 review). Values unchanged", "Reinstate only with an authoritative second source"),
        ("P3-eligible_missing_delivery", 3, "delivery", 2943, "open", "investigation", "repair/03_cm/delivery_reconciliation/cm_delivery_eligibility.csv",
         "Kept open until Phase 5. No delivery records created", "Phase 5.4 two-sided comparison"),
        ("P4-unresolved_option_close_vs_settlement", 4, "fo_bhav", 154, "quarantined", "quarantine", "repair/04_fo/implementation/quarantine_log.csv",
         "Approved quarantine 8 Dec 2026", "Reinstate only with NSE documentation of the option close rule"),
        ("P4-unresolved_option_ohlc", 4, "fo_bhav", 2, "quarantined", "quarantine", "repair/04_fo/implementation/quarantine_log.csv",
         "Approved quarantine 8 Dec 2026", "Reinstate only with authoritative evidence"),
        ("P4-unresolved_future_ohlc", 4, "fo_bhav", 3, "quarantined", "quarantine", "repair/04_fo/implementation/quarantine_log.csv",
         "Approved quarantine 8 Dec 2026", "Reinstate only with authoritative evidence"),
        ("P4-unresolved_expiry_before_trade_date", 4, "fo_bhav", 707, "quarantined", "quarantine", "repair/04_fo/implementation/quarantine_log.csv",
         "Approved quarantine 8 Dec 2026. Expiry dates unchanged", "Reinstate only with an NSE notice for 26/27 Sep 2002"),
        ("P4-unresolved_source_instrument_code", 4, "fo_bhav", 14411, "retained_unresolved", "unresolved_source_instrument_code",
         "repair/04_fo/fo_option_type_by_file.csv", "FF kept as published, never converted (8 Dec 2026)", "Find NSE documentation of FF"),
    ]
    regdf = pd.DataFrame(reg, columns=["issue_id", "phase", "dataset", "records", "status", "label", "evidence", "decision", "next_step"])
    regdf["records_listed"] = regdf.issue_id.map(rec.issue_id.value_counts()).fillna(0).astype(int)
    regdf["updated_utc"] = day
    regdf.to_csv("co/unresolved_register.csv", index=False)
    rec.to_csv("co/unresolved_register_records.csv", index=False)
    ops = [CommitOperationAdd(path_in_repo=f"repair/01_inventory/supplement_{day}.csv", path_or_fileobj=f"co/supplement_{day}.csv"),
           CommitOperationAdd(path_in_repo=f"repair/01_inventory/supplement_{day}.md", path_or_fileobj=f"co/supplement_{day}.md"),
           CommitOperationAdd(path_in_repo="repair/unresolved_register.csv", path_or_fileobj="co/unresolved_register.csv"),
           CommitOperationAdd(path_in_repo="repair/unresolved_register_records.csv", path_or_fileobj="co/unresolved_register_records.csv")]
    retry(api.create_commit, rid, repo_type="dataset", operations=ops, commit_message="phase 4 close-out: supplement manifest, unresolved register")
    print(f"supplement: {sup.status.value_counts().to_dict()}; register: {len(regdf)} issues, {len(rec)} records")


if __name__ == "__main__":
    main()
