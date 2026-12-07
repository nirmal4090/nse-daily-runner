#!/usr/bin/env python3
"""One F&O layout for every year: fo_unified/fo_<YEAR>.parquet on Hugging Face.

  python fo_unified.py year 2013     # build one year
  python fo_unified.py finish        # README, coverage.csv, checks across years

Reads the raw files (history/<year>/fo_bhav, data/YYYY/MM/DD/fo_bhav.csv.gz, derived/fo_nse_web_*) and never
changes them. Old-format bhavcopies (to 2024-07-05) and UDiFF (from 2024-07-08) map to the same columns:

  date, instrument, symbol, expiry, strike, option_type, style, open, high, low, close, last, prev_close, settle,
  contracts, value_lakh, oi, chg_oi, trades, underlying, lot_size, source

Units are the same in both formats: contracts = number of contracts traded, oi / chg_oi = open interest in units
(shares or index units), value_lakh = traded value in Rs lakh, prices in rupees. Columns NSE did not publish in a
format are empty (last, prev_close, trades, underlying, lot_size before July 2024).
"""
import glob
import gzip
import io
import json
import os
import sys
import zipfile

import pandas as pd
from huggingface_hub import hf_hub_download, snapshot_download

import hf_sync

api = hf_sync.api
OUT = "fo_unified_out"
COLS = ["date", "instrument", "symbol", "expiry", "strike", "option_type", "style", "open", "high", "low", "close",
        "last", "prev_close", "settle", "contracts", "value_lakh", "oi", "chg_oi", "trades", "underlying", "lot_size",
        "source"]
UDIFF_TYPE = {"IDF": "FUTIDX", "IDO": "OPTIDX", "STF": "FUTSTK", "STO": "OPTSTK"}
NUM = ["strike", "open", "high", "low", "close", "last", "prev_close", "settle", "contracts", "value_lakh", "oi",
       "chg_oi", "trades", "underlying", "lot_size"]


def read(path):
    b = open(path, "rb").read()
    if path.endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(b)) as z:
            b = z.read(z.namelist()[0])
    elif path.endswith(".gz"):
        b = gzip.decompress(b)
    return pd.read_csv(io.BytesIO(b), low_memory=False, dtype=str)


def from_old(df, day, source):
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns={"OPTIONTYPE": "OPTION_TYP"})
    df = df[df["INSTRUMENT"].astype(str).str.strip().str.match(r"^(FUT|OPT)[A-Z]{3}$")]   # drops "*Updated" footers
    opt = df["OPTION_TYP"].astype(str).str.strip().str.upper()
    out = pd.DataFrame({
        "instrument": df["INSTRUMENT"].str.strip(), "symbol": df["SYMBOL"].str.strip(),
        "expiry": pd.to_datetime(df["EXPIRY_DT"].str.strip(), format="mixed", dayfirst=True, errors="coerce").dt.date,
        "strike": df["STRIKE_PR"], "option_type": opt.str[0].map({"C": "CE", "P": "PE"}),
        "style": opt.map(lambda x: "A" if x in ("CA", "PA") else ("E" if x in ("CE", "PE") else None)),
        "open": df["OPEN"], "high": df["HIGH"], "low": df["LOW"], "close": df["CLOSE"], "settle": df["SETTLE_PR"],
        "contracts": df["CONTRACTS"], "value_lakh": df["VAL_INLAKH"], "oi": df["OPEN_INT"], "chg_oi": df["CHG_IN_OI"],
    })
    out.loc[out.instrument.str.startswith("FUT"), "strike"] = None
    out["source"] = source
    return out


def from_udiff(df, source):
    out = pd.DataFrame({
        "instrument": df["FinInstrmTp"].map(UDIFF_TYPE).fillna(df["FinInstrmTp"]), "symbol": df["TckrSymb"].str.strip(),
        "expiry": pd.to_datetime(df["XpryDt"]).dt.date, "strike": df["StrkPric"],
        "option_type": df["OptnTp"].str.strip(), "style": df["OptnTp"].map(lambda x: "E" if x in ("CE", "PE") else None),
        "open": df["OpnPric"], "high": df["HghPric"], "low": df["LwPric"], "close": df["ClsPric"],
        "last": df["LastPric"], "prev_close": df["PrvsClsgPric"], "settle": df["SttlmPric"],
        "contracts": df["TtlTradgVol"], "value_lakh": pd.to_numeric(df["TtlTrfVal"]) / 1e5,
        "oi": df["OpnIntrst"], "chg_oi": df["ChngInOpnIntrst"], "trades": df["TtlNbOfTxsExctd"],
        "underlying": df["UndrlygPric"], "lot_size": df["NewBrdLotQty"],
    })
    out["source"] = source
    return out


def tidy(out):
    """Per-file types, so a 15-million-row year fits in memory."""
    out = out.reindex(columns=COLS)
    for c in NUM:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    for c in ("instrument", "symbol", "option_type", "style", "source"):
        out[c] = out[c].astype("string[pyarrow]")
    return out


def one_file(path, day, source):
    df = read(path)
    cols = {c.strip() for c in df.columns}
    out = from_udiff(df, source + "_udiff") if "FinInstrmTp" in cols else from_old(df, day, source + "_old")
    out.insert(0, "date", pd.Timestamp(day).date())
    return tidy(out)


KEY = ["date", "instrument", "symbol", "expiry", "strike", "option_type"]
PRICE = ["open", "high", "low", "close", "settle", "contracts", "oi"]


def schema():
    import pyarrow as pa
    f = {"date": pa.date32(), "expiry": pa.date32()}
    return pa.schema([(c, f.get(c, pa.float64() if c in NUM else pa.string())) for c in COLS])


def year(y):
    """Streams one session at a time into the Parquet file, so the biggest years fit in memory."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    rid = hf_sync.repo_id()
    local = snapshot_download(rid, repo_type="dataset", token=api.token, local_dir=f"/tmp/fo{y}",
                              allow_patterns=[f"history/{y}/fo_bhav/*", f"data/{y}/*/*/fo_bhav.csv.gz",
                                              f"derived/fo_nse_web_{y}*.csv"])
    jobs = {}
    for p in glob.glob(f"{local}/history/{y}/fo_bhav/*"):
        ymd = os.path.basename(p).split("_")[-1][:8]
        jobs[f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:]}"] = (p, "bhav")
    for p in glob.glob(f"{local}/data/{y}/*/*/fo_bhav.csv.gz"):
        jobs.setdefault("-".join(p.split("/")[-4:-1]), (p, "bhav"))
    for p in glob.glob(f"{local}/derived/fo_nse_web_*.csv"):
        ymd = os.path.basename(p)[-12:-4]
        jobs.setdefault(f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:]}", (p, "web"))
    os.makedirs(OUT, exist_ok=True)
    path = f"{OUT}/fo_{y}.parquet"
    sch = schema()
    writer = pq.ParquetWriter(path, sch, compression="zstd")
    st = {"rows": 0, "days": 0, "exact_duplicates_dropped": 0, "empty_twin_rows_dropped": 0,
          "rows_sharing_a_contract_key": 0, "sources": {}, "instruments": {}}
    shown = False
    for day in sorted(jobs):
        p, kind = jobs[day]
        if kind == "web":
            out = from_old(read(p), day, "nse_web_contractwise")
            out["source"] = "nse_web_contractwise"
            out.insert(0, "date", pd.Timestamp(day).date())
            df = tidy(out)
        else:
            df = one_file(p, day, "nse_bhavcopy")
        n0 = len(df)
        df = df.drop_duplicates()
        st["exact_duplicates_dropped"] += n0 - len(df)
        # Some 2003 files list a contract twice: an all-zero placeholder and the real row. Drop the placeholder.
        dm = df.duplicated(KEY, keep=False)
        if dm.any():
            empty = dm & (df[PRICE].fillna(0) == 0).all(axis=1)
            st["empty_twin_rows_dropped"] += int(empty.sum())
            df = df[~empty]
            dm = df.duplicated(KEY, keep=False)
            if dm.any():
                st["rows_sharing_a_contract_key"] += int(dm.sum())
                if not shown:
                    print(f"{day}: {int(dm.sum())} rows share a contract key (values not printed: public logs)")
                    shown = True
        df = df.sort_values(KEY)
        writer.write_table(pa.Table.from_pandas(df, schema=sch, preserve_index=False))
        st["rows"] += len(df)
        st["days"] += 1
        for k, v in df.source.value_counts().items():
            st["sources"][k] = st["sources"].get(k, 0) + int(v)
        for k, v in df.instrument.value_counts().items():
            st["instruments"][k] = st["instruments"].get(k, 0) + int(v)
    writer.close()
    st.update({"year": y, "first": min(jobs), "last": max(jobs), "mb": round(os.path.getsize(path) / 1e6, 1)})
    json.dump(st, open(f"{OUT}/fo_{y}.json", "w"), indent=1)
    api.upload_folder(repo_id=rid, repo_type="dataset", folder_path=OUT, path_in_repo="fo_unified",
                      allow_patterns=[f"fo_{y}.parquet", f"fo_{y}.json"], commit_message=f"fo_unified {y}")
    print(json.dumps(st))


README = """# fo_unified: NSE F&O bhavcopy, one layout for 2000 to today

Built from the raw files in `history/`, `data/` and `derived/` by `fo_unified.py`; the raw files are not changed.
One Parquet file per year: `fo_<YEAR>.parquet`. `coverage.csv` lists every trading session with its row count
and source, or why it is missing.

## Columns

| Column | Meaning |
|---|---|
| date | session date |
| instrument | FUTIDX, OPTIDX, FUTSTK, OPTSTK (and FUTIVX/OPTIVX etc. where NSE listed them) |
| symbol | underlying, e.g. NIFTY, BANKNIFTY, RELIANCE |
| expiry | contract expiry date |
| strike | strike price (empty for futures) |
| option_type | CE or PE (empty for futures) |
| style | E = European, A = American (stock options were American until 2011, shown by NSE as CA/PA) |
| open, high, low, close, settle | rupees; open/high/low are 0 when the contract did not trade, as NSE publishes |
| last, prev_close, trades, underlying, lot_size | only in NSE's new format, from 2024-07-08; empty before |
| contracts | number of contracts traded |
| value_lakh | traded value in Rs lakh, as NSE publishes it (for options this includes the strike value in the old format and on the NSE website) |
| oi, chg_oi | open interest and its change, in units (shares or index units), not contracts |
| source | nse_bhavcopy_old (to 2024-07-05), nse_bhavcopy_udiff (from 2024-07-08), nse_web_contractwise (2013-10-09 and 2021-03-30, NIFTY and BANKNIFTY only, from NSE's contract-wise history because NSE never published the bhavcopy) |

## Cleaning applied (and nothing else)

- NSE's "*Updated" footer lines dropped.
- Rows repeated exactly inside a file dropped (only the 2002-03 files had these).
- Where a 2003 file lists a contract twice, once as an all-zero placeholder and once with real values, the
  placeholder is dropped (counts per year in fo_<YEAR>.json: empty_twin_rows_dropped).
- Dates from the file's session date; expiry parsed from both date styles.

No values are estimated or filled. Sessions NSE never published are listed in coverage.csv and have no rows.

## Loading

```python
import pandas as pd
df = pd.read_parquet("hf://datasets/<owner>/nse-daily/fo_unified/fo_2021.parquet")
nifty_opts = df[(df.symbol == "NIFTY") & (df.instrument == "OPTIDX")]
```
"""


def finish():
    rid = hf_sync.repo_id()
    files = api.list_repo_files(rid, repo_type="dataset")
    years = sorted(int(f[-12:-8]) for f in files if f.startswith("fo_unified/fo_") and f.endswith(".parquet"))
    rows, lines = [], ["", "## Years", "", "| Year | Sessions | Rows | Sources |", "|---|---|---|---|"]
    for y in years:
        df = pd.read_parquet(hf_hub_download(rid, f"fo_unified/fo_{y}.parquet", repo_type="dataset", token=api.token),
                             columns=["date", "source"])
        g = df.groupby("date", observed=True).agg(rows=("source", "size"), source=("source", "first")).reset_index()
        rows.append(g)
        src = ", ".join(f"{k} {v}" for k, v in df.source.value_counts().items() if v)
        lines.append(f"| {y} | {g.date.nunique()} | {len(df):,} | {src} |")
    cov = pd.concat(rows)
    cov["date"] = cov.date.astype(str)
    gaps = pd.read_csv(hf_hub_download(rid, "audit/gaps.csv", repo_type="dataset", token=api.token))
    miss = gaps[(gaps.dataset == "fo_bhav")][["date", "gap_type"]].rename(columns={"gap_type": "source"})
    miss = miss[~miss.date.isin(cov.date)]
    miss["source"] = "missing: " + miss.source
    miss["rows"] = 0
    cov = pd.concat([cov, miss]).sort_values("date")
    os.makedirs(OUT, exist_ok=True)
    cov.to_csv(f"{OUT}/coverage.csv", index=False)
    # Check across the July 2024 format switch: NIFTY futures close on 07-05 vs prev_close on 07-08
    a = pd.read_parquet(hf_hub_download(rid, "fo_unified/fo_2024.parquet", repo_type="dataset", token=api.token))
    f = a[(a.symbol == "NIFTY") & (a.instrument == "FUTIDX")]
    o = f[f.date == pd.Timestamp("2024-07-05").date()][["expiry", "close", "oi"]]
    n = f[f.date == pd.Timestamp("2024-07-08").date()][["expiry", "prev_close", "oi", "chg_oi"]]
    m = o.merge(n, on="expiry", suffixes=("_0705", "_0708"))
    m["oi_check"] = m.oi_0708 - m.chg_oi - m.oi_0705
    lines += ["", "## Check at the July 2024 format switch (NIFTY futures)", "",
              "close on 2024-07-05 (old format) vs prev_close on 2024-07-08 (new format), and OI: "
              "oi(07-08) - chg_oi(07-08) - oi(07-05) should be 0.", "", "```", m.to_string(index=False), "```"]
    open(f"{OUT}/README.md", "w").write(README + "\n".join(lines) + "\n")
    api.upload_folder(repo_id=rid, repo_type="dataset", folder_path=OUT, path_in_repo="fo_unified",
                      allow_patterns=["README.md", "coverage.csv"], commit_message="fo_unified README and coverage")
    print(f"finish: {len(lines)} README lines written (details in fo_unified/README.md on HF)")


if __name__ == "__main__":
    year(int(sys.argv[2])) if sys.argv[1] == "year" else finish()
