"""Phase 3C: CM EQ securities (traded, volume > 0) absent from that day's delivery file. Read-only.

Every record flagged cm_eq_missing_in_delivery by the latest audit is classified, never filled in:
  delivery_file_problem   the delivery file for that day misses a large share of EQ symbols (file-level issue)
  series_mismatch         the symbol is in that day's delivery file under another series
  eligible_missing        the symbol appears in delivery files within 5 sessions either side, but not this day
  likely_expected_exclusion  the symbol never appears in delivery files within 5 sessions either side
  unresolved              anything else
Writes repair/03_cm/delivery_reconciliation/ in one commit; prints counts only.
"""
import os
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, CommitOperationAdd
import hf_sync

WIN = 5
FILE_SHARE = 0.3


def dl(p):
    try:
        return hf_hub_download(hf_sync.repo_id(), p, repo_type="dataset", token=hf_sync.api.token, cache_dir="/tmp/c")
    except Exception:
        return None


def main():
    f = pd.read_csv(dl("integrity_report/final/audit/flagged_records.csv"), dtype=str, keep_default_na=False)
    f = f[f.check == "cm_eq_missing_in_delivery"].copy()
    f["symbol"] = f.record_key.str.split("|").str[0]
    f["series"] = f.record_key.str.split("|").str[1]
    out = []
    for y in sorted(f.date.str[:4].unique()):
        fy = f[f.date.str[:4] == y]
        parts = []
        for yy in (int(y) - 1, int(y), int(y) + 1):   # neighbours across year ends
            p = dl(f"delivery_unified/delivery_{yy}.parquet")
            if p:
                parts.append(pq.read_table(p, columns=["date", "symbol", "series"]).to_pandas())
        d = pd.concat(parts, ignore_index=True)
        d["date"] = pd.to_datetime(d.date)
        cm = pq.read_table(dl(f"cm_unified/cm_{y}.parquet"), columns=["date", "symbol", "series", "volume"]).to_pandas()
        cm["date"] = pd.to_datetime(cm.date)
        eq_traded = cm[(cm.series == "EQ") & (cm.volume > 0)].groupby("date").size()
        days = sorted(d.date.unique())
        pos = {dd: i for i, dd in enumerate(days)}
        by_day = {dd: g for dd, g in d.groupby("date")}
        miss_per_day = fy.groupby("date").size()
        for _, r in fy.iterrows():
            day = pd.Timestamp(r.date)
            share = miss_per_day[r.date] / max(1, eq_traded.get(day, 1))
            today = by_day.get(day)
            other_series = sorted(set(today[today.symbol == r.symbol].series)) if today is not None else []
            i = pos.get(day)
            near = [days[j] for j in range(max(0, (i or 0) - WIN), min(len(days), (i or 0) + WIN + 1))
                    if days[j] != day] if i is not None else []
            seen_near = any(((by_day[n].symbol == r.symbol) & (by_day[n].series == "EQ")).any() for n in near)
            if today is None:
                cls, why = "delivery_file_problem", "no delivery file for this day in delivery_unified"
            elif share >= FILE_SHARE:
                cls, why = "delivery_file_problem", f"{share:.0%} of traded EQ symbols missing from this day's delivery file"
            elif other_series:
                cls, why = "series_mismatch", f"in delivery under series {'/'.join(other_series)}"
            elif seen_near:
                cls, why = "eligible_missing", f"in delivery as EQ within {WIN} sessions, not on this day"
            elif i is not None:
                cls, why = "likely_expected_exclusion", f"not in any delivery file within {WIN} sessions"
            else:
                cls, why = "unresolved", "day not found in delivery calendar"
            out.append({"date": r.date, "symbol": r.symbol, "series": r.series, "cm_volume": r.value,
                        "source_file": r.path, "classification": cls, "detail": why,
                        "proposed_outcome": {"delivery_file_problem": "Quarantine day (delivery)",
                                             "series_mismatch": "Retain (explained)",
                                             "eligible_missing": "Investigate raw delivery file",
                                             "likely_expected_exclusion": "Retain (explained)",
                                             "unresolved": "Investigate"}[cls]})
    df = pd.DataFrame(out)
    os.makedirs("cd", exist_ok=True)
    df.to_csv("cd/cm_delivery_eligibility.csv", index=False)
    s = df.groupby(["classification", "proposed_outcome"]).size().rename("records").reset_index()
    s.to_csv("cd/summary.csv", index=False)
    df.assign(year=df.date.str[:4]).groupby(["year", "classification"]).size().unstack(fill_value=0).to_csv("cd/by_year.csv")
    hf_sync.api.create_commit(hf_sync.repo_id(), repo_type="dataset", commit_message="phase 3C: CM-delivery eligibility",
                              operations=[CommitOperationAdd(path_in_repo=f"repair/03_cm/delivery_reconciliation/{n}",
                                                             path_or_fileobj=f"cd/{n}")
                                          for n in ("cm_delivery_eligibility.csv", "summary.csv", "by_year.csv")])
    print(f"cm-delivery: {len(df)} records; " + "; ".join(f"{a}: {n}" for a, b, n in s.itertuples(index=False)))


if __name__ == "__main__":
    main()
