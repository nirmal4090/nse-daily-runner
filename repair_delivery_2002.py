"""Phase 5.2 (owner decision 8 Dec 2026: "Separate table, unresolved").

The 30 delivery files of Jan-Feb 2002 have one unlabelled quantity per security. It is kept exactly as published in a
separate table, not in delivery_unified, with label unresolved_source_quantity_meaning. Nothing is mapped to
traded_qty or deliverable_qty. Also adds the issue to repair/unresolved_register.csv. One commit; prints counts only.
"""
import os
import pandas as pd
from huggingface_hub import hf_hub_download, CommitOperationAdd
import hf_sync
from repair_fo import retry

HF = "repair/05_delivery/reader_tests/years"
OUT = "repair/05_delivery/early_2002_unlabelled_quantity"


def main():
    api, rid = hf_sync.api, hf_sync.repo_id()
    get = lambda p: retry(hf_hub_download, rid, p, repo_type="dataset", token=api.token, cache_dir="/tmp/e")
    f4 = pd.read_csv(get(f"{HF}/four_field_2002.csv"), dtype=str, keep_default_na=False)
    files = pd.read_csv(get(f"{HF}/files_2002.csv"), dtype=str, keep_default_na=False)[["source_file", "sha256"]]
    t = f4.merge(files, on="source_file", how="left").rename(columns={"line": "raw_line", "quantity": "quantity_as_published",
                                                                     "volume": "cm_volume_same_day", "sha256": "source_sha256"})
    q, v = pd.to_numeric(t.quantity_as_published), pd.to_numeric(t.cm_volume_same_day)
    t["compare_to_cm_volume"] = "equal"
    t.loc[q < v, "compare_to_cm_volume"] = "less"
    t.loc[q > v, "compare_to_cm_volume"] = "greater"
    t.loc[v.isna(), "compare_to_cm_volume"] = "not_in_cm"
    t["label"] = "unresolved_source_quantity_meaning"
    t["in_delivery_unified"] = False
    t = t[["date", "source_file", "source_sha256", "raw_line", "symbol", "series", "quantity_as_published",
           "cm_volume_same_day", "compare_to_cm_volume", "label", "in_delivery_unified"]]
    os.makedirs("e2", exist_ok=True)
    t.to_csv("e2/table.csv", index=False)
    open("e2/README.md", "w").write(
        "# Early-2002 delivery files: unlabelled quantity\n\n"
        f"{t.source_file.nunique()} NSE MTO files (Jan-Feb 2002) list `20,SYMBOL,SERIES,QUANTITY` with one unlabelled quantity. "
        "The value is kept exactly as published. It is not loaded into delivery_unified and not mapped to traded or deliverable "
        "quantity, because no NSE document defining it has been found (owner decision, 8 Dec 2026).\n\n"
        "Evidence only: compared with the same day's CM volume the quantity is "
        + ", ".join(f"{k} {n:,}" for k, n in t.compare_to_cm_volume.value_counts().items()) + ".\n")
    reg = pd.read_csv(get("repair/unresolved_register.csv"), dtype=str, keep_default_na=False)
    reg = reg[reg.issue_id != "P5-unresolved_source_quantity_meaning"]
    reg = pd.concat([reg, pd.DataFrame([{
        "issue_id": "P5-unresolved_source_quantity_meaning", "phase": "5", "dataset": "delivery", "records": str(len(t)),
        "status": "retained_unresolved_separate_table", "label": "unresolved_source_quantity_meaning",
        "evidence": f"{OUT}/table.csv", "decision": "Separate table, unresolved (8 Dec 2026). Not in delivery_unified",
        "next_step": "Find NSE documentation of the 2002 MTO single-quantity layout", "records_listed": str(len(t)),
        "updated_utc": "2026-12-08"}])], ignore_index=True)
    reg.to_csv("e2/unresolved_register.csv", index=False)
    retry(api.create_commit, rid, repo_type="dataset", commit_message="phase 5.2 early-2002 unlabelled quantity table",
          operations=[CommitOperationAdd(path_in_repo=f"{OUT}/table.csv", path_or_fileobj="e2/table.csv"),
                      CommitOperationAdd(path_in_repo=f"{OUT}/README.md", path_or_fileobj="e2/README.md"),
                      CommitOperationAdd(path_in_repo="repair/unresolved_register.csv", path_or_fileobj="e2/unresolved_register.csv")])
    print(f"rows {len(t)}, files {t.source_file.nunique()}, {t.compare_to_cm_volume.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
