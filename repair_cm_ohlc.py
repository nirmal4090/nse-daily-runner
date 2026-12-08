"""Phase 3B: CM OHLC-inconsistent records, each traced to its raw row and checked against a second NSE publication.

Read-only. For every cm_bhav record flagged ohlc_inconsistent by the latest audit:
  * the exact raw line, its line number, the file's SHA-256 and a field-count parse check;
  * for 2020 onward, the same symbol/series in NSE's sec_bhavdata_full (delivery file), which republishes
    open/high/low/close for the day;
  * a classification and a proposed outcome (Retain / Quarantine / Correct-candidate). Nothing is changed.
Writes repair/03_cm/ohlc/ in one commit. Prints counts only.
"""
import csv, hashlib, io, os
from collections import Counter
import pandas as pd
from huggingface_hub import hf_hub_download, CommitOperationAdd
import hf_sync, unified

TOL = 1e-6


def dl(path):
    try:
        return hf_hub_download(hf_sync.repo_id(), path, repo_type="dataset", token=hf_sync.api.token, cache_dir="/tmp/o")
    except Exception:
        return None


def num(x):
    try:
        return float(str(x).replace(",", "").strip())
    except ValueError:
        return None


def bad(o, h, l, c):
    return None in (o, h, l, c) or l > o + TOL or l > c + TOL or h < o - TOL or h < c - TOL


def delivery_prices(day):
    y, m, d = day[:4], day[5:7], day[8:10]
    for p in (f"history/{y}/delivery/delivery_{y}{m}{d}.csv.gz", f"data/{y}/{m}/{d}/delivery.csv.gz"):
        f = dl(p)
        if not f:
            continue
        t = unified.raw(f)
        if not t.lstrip().startswith("SYMBOL"):
            return p, None          # MTO format: no prices
        df = pd.read_csv(io.StringIO(t), dtype=str, skipinitialspace=True, keep_default_na=False, na_values=[""])
        df.columns = [c.strip() for c in df.columns]
        for c in df.columns:
            df[c] = df[c].str.strip()
        return p, df
    return None, None


def main():
    flg = dl("integrity_report/final/audit/flagged_records.csv")
    f = pd.read_csv(flg, dtype=str, keep_default_na=False)
    f = f[(f.check == "ohlc_inconsistent") & (f.dataset == "cm_bhav")]
    out, cache_raw, cache_del = [], {}, {}
    for _, r in f.iterrows():
        path, day = r.path, r.date
        sym, ser = (r.record_key.split("|") + [""])[:2]
        ser_cands = {ser, "NA"} if ser in ("nan", "", "<NA>") else {ser}
        if path not in cache_raw:
            p = dl(path)
            b = open(p, "rb").read() if p else b""
            cache_raw[path] = (hashlib.sha256(b).hexdigest() if b else "", unified.raw(p).splitlines() if p else [])
        sha, lines = cache_raw[path]
        hdr = [h.strip() for h in lines[0].split(",")] if lines else []
        udiff = "TckrSymb" in hdr
        si, ri = (hdr.index("TckrSymb"), hdr.index("SctySrs")) if udiff else (hdr.index("SYMBOL"), hdr.index("SERIES"))
        cols = {"open": "OpnPric", "high": "HghPric", "low": "LwPric", "close": "ClsPric"} if udiff else \
               {"open": "OPEN", "high": "HIGH", "low": "LOW", "close": "CLOSE"}
        hit = None
        for i, ln in enumerate(lines[1:], start=2):
            v = [x.strip() for x in ln.split(",")]
            if len(v) > max(si, ri) and v[si] == sym and v[ri] in ser_cands:
                hit = (i, ln, v)
                break
        row = {"date": day, "source_file": path, "source_sha256": sha, "symbol": sym,
               "series": hit[2][ri] if hit else ser}
        if not hit:
            row.update({"raw_line_no": "", "raw_line": "", "parse_check": "row not found in raw file",
                        "classification": "unresolved", "proposed_outcome": "Quarantine",
                        "reason": "flagged row could not be located in the raw file"})
            out.append(row); continue
        i, ln, v = hit
        fields_ok = len(v) == len([h for h in hdr if h != ""]) or len(v) == len(hdr)
        o, h, l, c = (num(v[hdr.index(cols[k])]) for k in ("open", "high", "low", "close"))
        row.update({"raw_line_no": i, "raw_line": ln, "parse_check": "ok" if fields_ok else f"{len(v)} fields vs {len(hdr)} header",
                    "raw_open": o, "raw_high": h, "raw_low": l, "raw_close": c})
        # second NSE publication (2020+)
        if day >= "2020-01-01":
            if day not in cache_del:
                cache_del[day] = delivery_prices(day)
            dp, ddf = cache_del[day]
            m = ddf[(ddf.SYMBOL == sym) & ddf.SERIES.isin(ser_cands)] if ddf is not None else pd.DataFrame()
            if len(m):
                d = m.iloc[0]
                do, dh, dlw, dc = (num(d.get(k)) for k in ("OPEN_PRICE", "HIGH_PRICE", "LOW_PRICE", "CLOSE_PRICE"))
                same = all(a is not None and b is not None and abs(a - b) <= 0.005 for a, b in ((o, do), (h, dh), (l, dlw), (c, dc)))
                row.update({"second_source_file": dp, "second_open": do, "second_high": dh, "second_low": dlw, "second_close": dc,
                            "second_source_agrees": same})
                if same:
                    row.update({"classification": "source_data_confirmed",
                                "proposed_outcome": "Retain (flagged)",
                                "reason": "both NSE publications carry the same values; not a parsing or mapping error"})
                elif not bad(do, dh, dlw, dc):
                    row.update({"classification": "publications_disagree",
                                "proposed_outcome": "Correct-candidate (needs your review)",
                                "reason": "sec_bhavdata_full has consistent OHLC for the same symbol/day; bhavcopy differs"})
                else:
                    row.update({"classification": "publications_disagree_both_inconsistent",
                                "proposed_outcome": "Quarantine",
                                "reason": "the two NSE publications differ and neither is consistent"})
            else:
                row.update({"second_source_file": dp or "", "classification": "no_second_source",
                            "proposed_outcome": "Quarantine",
                            "reason": "symbol/series not in that day's sec_bhavdata_full"})
        else:
            row.update({"classification": "no_second_source", "proposed_outcome": "Quarantine",
                        "reason": "before 2020 NSE published no second price file; value kept as published, flagged"})
        if not fields_ok:
            row.update({"classification": "parse_suspect", "proposed_outcome": "Quarantine"})
        out.append(row)
    df = pd.DataFrame(out)
    os.makedirs("ohlc", exist_ok=True)
    df.to_csv("ohlc/cm_ohlc_investigation.csv", index=False)
    s = df.groupby(["classification", "proposed_outcome"]).size().rename("records").reset_index()
    s.to_csv("ohlc/summary.csv", index=False)
    hf_sync.api.create_commit(hf_sync.repo_id(), repo_type="dataset", commit_message="phase 3B: CM OHLC investigation",
                              operations=[CommitOperationAdd(path_in_repo=f"repair/03_cm/ohlc/{n}", path_or_fileobj=f"ohlc/{n}")
                                          for n in ("cm_ohlc_investigation.csv", "summary.csv")])
    print(f"cm ohlc: {len(df)} records; " + "; ".join(f"{a} -> {b}: {n}" for a, b, n in s.itertuples(index=False)))


if __name__ == "__main__":
    main()
