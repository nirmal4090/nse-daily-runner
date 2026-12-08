#!/usr/bin/env python3
"""One layout per dataset for every year, in its own Hugging Face folder (raw files are never changed).

  python unified.py cm 2011            # cm_unified/cm_2011.parquet          equity bhavcopy
  python unified.py delivery 2019      # delivery_unified/delivery_2019.parquet
  python unified.py participant 2019   # participant_unified/participant_2019.parquet (OI and volume)
  python unified.py finish             # READMEs + checks at each format switch

Columns
  cm:          date, symbol, series, isin, open, high, low, close, last, prev_close, volume, value_rs, trades, source
  delivery:    date, symbol, series, traded_qty, deliverable_qty, deliverable_pct, source
  participant: date, kind (oi|vol), client_type, future_index_long ... option_stock_put_short, total_long, total_short, source
"""
import glob
import gzip
import io
import json
import os
import time
import re
import sys
import zipfile

import pandas as pd
from huggingface_hub import hf_hub_download, snapshot_download

import hf_sync

api = hf_sync.api
OUT = "unified_out"
COLS = {
    "cm": ["date", "symbol", "series", "isin", "open", "high", "low", "close", "last", "prev_close", "volume",
           "value_rs", "trades", "source"],
    "delivery": ["date", "symbol", "series", "traded_qty", "deliverable_qty", "deliverable_pct", "source"],
    "participant": ["date", "kind", "client_type", "future_index_long", "future_index_short", "future_stock_long",
                    "future_stock_short", "option_index_call_long", "option_index_put_long", "option_index_call_short",
                    "option_index_put_short", "option_stock_call_long", "option_stock_put_long",
                    "option_stock_call_short", "option_stock_put_short", "total_long", "total_short", "source"],
}
TEXT = {"date", "symbol", "series", "isin", "source", "kind", "client_type"}


def raw(path):
    b = open(path, "rb").read()
    if path.endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(b)) as z:
            b = z.read(z.namelist()[0])
    elif path.endswith(".gz"):
        b = gzip.decompress(b)
    return b.decode("latin-1")


def csv(text):
    # keep_default_na=False: NSE's series code "NA" (debt) is a real value, not a missing one; only empty cells are missing
    return pd.read_csv(io.StringIO(text), dtype=str, skipinitialspace=True, keep_default_na=False, na_values=[""])


# ---------- equity bhavcopy
def cm_rows(text):
    df = csv(text)
    df.columns = [c.strip() for c in df.columns]
    if "TckrSymb" in df.columns:   # NSE's new format, from 2024-07-08
        return pd.DataFrame({
            "symbol": df.TckrSymb, "series": df.SctySrs, "isin": df.ISIN, "open": df.OpnPric, "high": df.HghPric,
            "low": df.LwPric, "close": df.ClsPric, "last": df.LastPric, "prev_close": df.PrvsClsgPric,
            "volume": df.TtlTradgVol, "value_rs": df.TtlTrfVal, "trades": df.TtlNbOfTxsExctd,
            "source": "nse_cm_udiff"})
    return pd.DataFrame({
        "symbol": df.SYMBOL, "series": df.SERIES, "isin": df.get("ISIN"), "open": df.OPEN, "high": df.HIGH,
        "low": df.LOW, "close": df.CLOSE, "last": df.LAST, "prev_close": df.PREVCLOSE, "volume": df.TOTTRDQTY,
        "value_rs": df.TOTTRDVAL, "trades": df.get("TOTALTRADES"),
        "source": "nse_cm_old_isin" if "ISIN" in df.columns else "nse_cm_old"})


# ---------- delivery
def delivery_rows(text):
    if text.lstrip().startswith("SYMBOL"):   # sec_bhavdata_full, from 2020
        df = csv(text)
        df.columns = [c.strip() for c in df.columns]
        return pd.DataFrame({"symbol": df.SYMBOL, "series": df.SERIES, "traded_qty": df.TTL_TRD_QNTY,
                             "deliverable_qty": df.DELIV_QTY, "deliverable_pct": df.DELIV_PER,
                             "source": "nse_sec_bhavdata_full"})
    rows = []   # MTO text: record type 20 lines, with or without a serial number column
    for ln in text.splitlines():
        f = [x.strip() for x in ln.split(",")]
        if not f or f[0] != "20":
            continue
        if len(f) >= 7 and f[1].isdigit():
            f = f[:1] + f[2:]
        if len(f) >= 6:
            rows.append(f[1:6])
    df = pd.DataFrame(rows, columns=["symbol", "series", "traded_qty", "deliverable_qty", "deliverable_pct"])
    df["source"] = "nse_mto"
    return df


# ---------- participant OI / volume
def pname(c):
    c = re.sub(r"[\"\t]", "", str(c)).strip().lower()
    return re.sub(r"\s+", "_", c)


def participant_rows(text, kind):
    lines = text.splitlines()
    h = next((i for i, ln in enumerate(lines) if "client" in ln.lower() and "type" in ln.lower()), None)
    if h is None:   # a few NSE files lack the header row (e.g. OI 2014-02-24): columns are in NSE's fixed order
        body = [ln for ln in lines if re.match(r"^(Client|DII|FII|Pro|TOTAL)\b", ln.strip(), re.I)]
        df = csv("\n".join([",".join(COLS["participant"][2:17])] + body))
    else:
        df = csv("\n".join(lines[h:]))
        df.columns = [pname(c) for c in df.columns]
    df = df.rename(columns={"total_long_contracts": "total_long", "total_short_contracts": "total_short"})
    df = df[df.client_type.notna() & (df.client_type.str.strip() != "")]
    df["client_type"] = df.client_type.str.strip().str.title().replace({"Dii": "DII", "Fii": "FII"})
    df["kind"] = kind
    df["source"] = "nse_participant"
    return df


# ---------- build
def jobs_for(ds, local, y):
    jobs = []
    if ds == "participant":
        for kind in ("oi", "vol"):
            for p in glob.glob(f"{local}/history/{y}/participant/participant_{kind}_*"):
                jobs.append((os.path.basename(p).split("_")[-1][:8], p, kind))
            for p in glob.glob(f"{local}/data/{y}/*/*/participant_{kind}.csv"):
                jobs.append(("".join(p.split("/")[-4:-1]), p, kind))
    else:
        name = "cm_bhav" if ds == "cm" else "delivery"
        for p in glob.glob(f"{local}/history/{y}/{name}/{name}_*"):
            jobs.append((os.path.basename(p).split("_")[-1][:8], p, None))
        for p in glob.glob(f"{local}/data/{y}/*/*/{name}.csv.gz"):
            jobs.append(("".join(p.split("/")[-4:-1]), p, None))
    seen, out = set(), []
    for ymd, p, kind in sorted(jobs):
        if (ymd, kind) not in seen:
            seen.add((ymd, kind))
            out.append((ymd, p, kind))
    return out


def schema(ds):
    import pyarrow as pa
    return pa.schema([(c, pa.date32() if c == "date" else (pa.string() if c in TEXT else pa.float64()))
                      for c in COLS[ds]])


def build(ds, y):
    import pyarrow as pa
    import pyarrow.parquet as pq
    rid = hf_sync.repo_id()
    pats = {"cm": [f"history/{y}/cm_bhav/*", f"data/{y}/*/*/cm_bhav.csv.gz"],
            "delivery": [f"history/{y}/delivery/*", f"data/{y}/*/*/delivery.csv.gz"],
            "participant": [f"history/{y}/participant/*", f"data/{y}/*/*/participant_*.csv"]}[ds]
    for i in range(6):   # HF answers 429 when many jobs start at once
        try:
            local = snapshot_download(rid, repo_type="dataset", token=api.token, local_dir=f"/tmp/u{ds}{y}",
                                      allow_patterns=pats)
            break
        except Exception as e:
            if "429" not in str(e) or i == 5:
                raise
            time.sleep(90 * (i + 1))
    jobs = jobs_for(ds, local, y)
    if not jobs:
        print(f"{ds} {y}: no files")
        return
    os.makedirs(f"{OUT}/{ds}", exist_ok=True)
    path = f"{OUT}/{ds}/{ds}_{y}.parquet"
    sch = schema(ds)
    w = pq.ParquetWriter(path, sch, compression="zstd")
    st = {"dataset": ds, "year": y, "rows": 0, "days": len({j[0] for j in jobs}), "exact_duplicates_dropped": 0,
          "rows_sharing_a_key": 0, "sources": {}, "unreadable": []}
    key = {"cm": ["symbol", "series"], "delivery": ["symbol", "series"], "participant": ["kind", "client_type"]}[ds]
    fixes = []
    for ymd, p, kind in jobs:
        try:
            t = raw(p)
            df = {"cm": cm_rows, "delivery": delivery_rows}[ds](t) if ds != "participant" else participant_rows(t, kind)
        except Exception as e:
            st["unreadable"].append(f"{ymd} {kind or ''} {type(e).__name__}: {e}"[:150])
            continue
        df = df.reindex(columns=COLS[ds])
        df["date"] = pd.Timestamp(f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:]}").date()
        for c in COLS[ds]:
            if c in TEXT and c != "date":
                df[c] = df[c].astype("string").str.strip()
            elif c not in TEXT:
                df[c] = pd.to_numeric(df[c].astype("string").str.replace(",", "").str.strip(), errors="coerce")
        if "series" in df:   # log rows the old reader stored with an empty series (raw value "NA")
            na = df[df.series == "NA"]
            for _, r in na.iterrows():
                fixes.append({"date": str(df.date.iloc[0]), "dataset": ds, "symbol": r.symbol, "field": "series",
                              "old_value": "", "new_value": "NA", "evidence": "raw file holds the literal series code NA",
                              "reason": "pandas read NSE series code NA as missing (reader fix keep_default_na=False)",
                              "source_file": os.path.relpath(p, local)})
        n0 = len(df)
        df = df.drop_duplicates()
        st["exact_duplicates_dropped"] += n0 - len(df)
        st["rows_sharing_a_key"] += int(df.duplicated(key, keep=False).sum())
        w.write_table(pa.Table.from_pandas(df, schema=sch, preserve_index=False))
        st["rows"] += len(df)
        for k, v in df.source.value_counts().items():
            st["sources"][k] = st["sources"].get(k, 0) + int(v)
    w.close()
    st["series_NA_restored"] = len(fixes)
    json.dump(st, open(f"{OUT}/{ds}/{ds}_{y}.json", "w"), indent=1)
    from huggingface_hub import CommitOperationAdd
    ops = [CommitOperationAdd(path_in_repo=f"{ds}_unified/{ds}_{y}.parquet", path_or_fileobj=path),
           CommitOperationAdd(path_in_repo=f"{ds}_unified/{ds}_{y}.json", path_or_fileobj=f"{OUT}/{ds}/{ds}_{y}.json")]
    if fixes:   # the correction log goes in the same commit as the data it explains
        os.makedirs(f"{OUT}/log", exist_ok=True)
        pd.DataFrame(fixes).to_csv(f"{OUT}/log/{ds}_series_NA_{y}.csv", index=False)
        ops.append(CommitOperationAdd(path_in_repo=f"repair/03_output/correction_log/{ds}_series_NA_{y}.csv",
                                      path_or_fileobj=f"{OUT}/log/{ds}_series_NA_{y}.csv"))
    api.create_commit(rid, repo_type="dataset", operations=ops, commit_message=f"{ds}_unified {y}")
    print(json.dumps({**st, "unreadable": len(st["unreadable"])}))


README = {
    "cm": """# cm_unified: NSE equity bhavcopy, one layout for 2000 to today

Built by `unified.py` from `history/<year>/cm_bhav/` and `data/YYYY/MM/DD/cm_bhav.csv.gz`; raw files unchanged.

| Column | Meaning |
|---|---|
| date | session date |
| symbol, series | NSE symbol and series (EQ, BE, BZ, SM, ...) |
| isin | from July 2011 (empty before: NSE did not publish it) |
| open, high, low, close, last, prev_close | rupees |
| volume | shares traded |
| value_rs | traded value in rupees |
| trades | number of trades, from July 2011 |
| source | nse_cm_old (to Jun 2011), nse_cm_old_isin (Jul 2011 to 2024-07-05), nse_cm_udiff (from 2024-07-08) |

The new format (from 2024-07-08) lists only the equity segment's own instruments the same way; series codes are kept as NSE gives them.
""",
    "delivery": """# delivery_unified: NSE security-wise delivery, one layout for 2002 to today

Built by `unified.py` from `history/<year>/delivery/` (NSE's MTO text files to 2019, sec_bhavdata_full from 2020)
and `data/YYYY/MM/DD/delivery.csv.gz`; raw files unchanged. NSE published no delivery file before 2002.

| Column | Meaning |
|---|---|
| date | session date |
| symbol, series | NSE symbol and series |
| traded_qty | shares traded |
| deliverable_qty | shares marked for delivery |
| deliverable_pct | deliverable_qty / traded_qty in percent, as NSE gives it |
| source | nse_mto (2002-2019) or nse_sec_bhavdata_full (from 2020) |

Prices for 2020 onward are also in the raw sec_bhavdata_full files; use cm_unified for prices in every year.
""",
    "participant": """# participant_unified: NSE participant-wise open interest and volume, 2012 to today

Built by `unified.py` from `history/<year>/participant/` and `data/YYYY/MM/DD/participant_*.csv`; raw files unchanged.
Header names are cleaned (NSE used CLIENT_TYPE / Client Type and stray spaces, tabs and quotes). Files where
NSE left out the header row (OI 2014-02-24) are read in NSE's fixed column order.

| Column | Meaning |
|---|---|
| date | session date |
| kind | oi (open interest) or vol (traded volume), in number of contracts |
| client_type | Client, DII, FII, Pro, Total |
| future_index_long ... option_stock_put_short | contracts, as NSE gives them |
| total_long, total_short | NSE's totals |
| source | nse_participant |
""",
}


def finish():
    rid = hf_sync.repo_id()
    files = api.list_repo_files(rid, repo_type="dataset")
    for ds in ("cm", "delivery", "participant"):
        lines = ["", "## Years", "", "| Year | Sessions | Rows | Sources | Unreadable files |", "|---|---|---|---|---|"]
        for f in sorted(x for x in files if x.startswith(f"{ds}_unified/") and x.endswith(".json")):
            s = json.load(open(hf_hub_download(rid, f, repo_type="dataset", token=api.token)))
            src = ", ".join(f"{k} {v:,}" for k, v in s["sources"].items())
            lines.append(f"| {s['year']} | {s['days']} | {s['rows']:,} | {src} | {len(s['unreadable'])} |")
        os.makedirs(f"{OUT}/{ds}", exist_ok=True)
        open(f"{OUT}/{ds}/README.md", "w").write(README[ds] + "\n".join(lines) + "\n")
        api.upload_file(path_or_fileobj=f"{OUT}/{ds}/README.md", path_in_repo=f"{ds}_unified/README.md", repo_id=rid,
                        repo_type="dataset", commit_message=f"{ds}_unified README")
        print(README[ds].splitlines()[0]); print("\n".join(lines))
    # Checks at the format switches
    def day(ds, y, d):
        p = hf_hub_download(rid, f"{ds}_unified/{ds}_{y}.parquet", repo_type="dataset", token=api.token)
        t = pd.read_parquet(p)
        return t[t.date == pd.Timestamp(d).date()]
    try:
        a, b = day("cm", 2024, "2024-07-05"), day("cm", 2024, "2024-07-08")
        m = a[a.series == "EQ"][["symbol", "close"]].merge(b[b.series == "EQ"][["symbol", "prev_close"]], on="symbol")
        print(f"\ncm switch 2024-07-05 -> 07-08: {len(m)} EQ symbols, close == next prev_close for "
              f"{int(((m.close - m.prev_close).abs() < 0.011).sum())}")
        a, b = day("cm", 2011, "2011-06-30"), day("cm", 2011, "2011-07-01")
        m = a[["symbol", "series", "close"]].merge(b[["symbol", "series", "prev_close"]], on=["symbol", "series"])
        print(f"cm switch 2011-06-30 -> 07-01: {len(m)} symbols, close == next prev_close for "
              f"{int(((m.close - m.prev_close).abs() < 0.011).sum())}")
        d19, d20 = day("delivery", 2019, "2019-12-31"), day("delivery", 2020, "2020-01-01")
        m = d19[d19.series == "EQ"][["symbol", "deliverable_pct"]].merge(
            d20[d20.series == "EQ"][["symbol", "deliverable_pct"]], on="symbol", suffixes=("_1231", "_0101"))
        print(f"delivery switch 2019-12-31 -> 2020-01-01: {len(d19)} -> {len(d20)} rows, {len(m)} EQ symbols in both, "
              f"median deliverable % {m.deliverable_pct_1231.median():.1f} -> {m.deliverable_pct_0101.median():.1f}")
        cmq = day("cm", 2020, "2020-01-01")
        m = d20.merge(cmq[["symbol", "series", "volume"]], on=["symbol", "series"])
        print(f"delivery 2020-01-01 traded_qty == cm volume for {int((m.traded_qty == m.volume).sum())} of {len(m)}")
        cmq = day("cm", 2019, "2019-12-31")
        m = d19.merge(cmq[["symbol", "series", "volume"]], on=["symbol", "series"])
        print(f"delivery 2019-12-31 (MTO) traded_qty == cm volume for {int((m.traded_qty == m.volume).sum())} of {len(m)}")
        p = day("participant", 2019, "2019-08-01")
        print(f"participant 2019-08-01: {len(p)} rows")
    except Exception as e:
        print("check failed:", type(e).__name__, e)


if __name__ == "__main__":
    finish() if sys.argv[1] == "finish" else build(sys.argv[1], int(sys.argv[2]))
