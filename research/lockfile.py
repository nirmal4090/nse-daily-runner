"""Describe files for the input lock: SHA-256, bytes, rows, schema, date range, duplicate keys.
Shared by the `pin` task and the offline tests so both lock files the same way the loader reads them."""
import io, os
import pandas as pd
import pyarrow.parquet as pq
from .loader import sha256, schema_of, dstr, arrow_schema


def describe_parquet(local, key=None, date_col="date"):
    """Arrow schema and row count from metadata; only key and date columns are read (memory-safe for F&O years)."""
    sch = arrow_schema(local)
    d = {"sha256": sha256(local), "bytes": os.path.getsize(local), "rows": pq.ParquetFile(local).metadata.num_rows, "schema": sch}
    cols = list(dict.fromkeys([c for c in (key or []) if c in sch] + ([date_col] if date_col in sch else [])))
    if cols:
        df = pq.read_table(local, columns=cols).to_pandas()
        if date_col in df.columns and len(df):
            ds = dstr(df[date_col])
            d["date_min"], d["date_max"] = ds.min(), ds.max()
        if key:
            d["duplicate_keys"] = int(df.duplicated([c for c in key if c in df.columns]).sum())
    return d


def encoding_of(local):
    try:
        open(local, "rb").read().decode("utf-8")
        return "utf-8"
    except UnicodeDecodeError:
        return "latin-1"


def describe_csv(local, date_col=None):
    enc = encoding_of(local)
    df = pd.read_csv(local, dtype=str, keep_default_na=False, encoding=enc)
    d = {"sha256": sha256(local), "bytes": os.path.getsize(local), "rows": len(df), "schema": schema_of(df), "encoding": enc}
    if date_col and date_col in df.columns and len(df):
        ds = df[date_col].str[:10]
        ds = ds[ds.str.match(r"\d{4}-\d{2}-\d{2}")]
        if len(ds):
            d["date_min"], d["date_max"] = ds.min(), ds.max()
    return d


def describe_index_csv(local):
    enc = encoding_of(local)
    df = pd.read_csv(local, dtype={"date": str}, encoding=enc)
    return {"sha256": sha256(local), "bytes": os.path.getsize(local), "rows": len(df), "schema": schema_of(df), "encoding": enc,
            "date_min": df.date.min(), "date_max": df.date.max(), "duplicate_keys": int(df.date.duplicated().sum())}


def describe_json(local):
    return {"sha256": sha256(local), "bytes": os.path.getsize(local), "rows": 1, "schema": {}}
