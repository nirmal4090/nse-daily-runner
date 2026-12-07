#!/usr/bin/env python3
"""Read-only integrity audit of the Hugging Face dataset (answers the 31 questions of the integrity report).

  python integrity.py year 2015    # every raw file of one year + that year's Parquet  -> integrity_out/parts/2015/
  python integrity.py global       # index history, reference tables, dedupe log, history_raw, repo-wide hashes
  python integrity.py combine      # coverage, cross-year checks, final CSVs and SUMMARY.md -> integrity_out/final/

Never writes to the dataset. Never changes a value. Every finding is one row in integrity_issues.csv (with the
records affected) and, for record-level findings, rows in flagged_records.csv. Corrections are only *proposed*
(proposed_changes.csv), each with the original value, the proposed value, the reason and the source file.
"""

import glob
import gzip
import hashlib
import io
import json
import os
import time
import re
import sys
import zipfile
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "integrity_out")
RID = os.environ.get("HF_REPO", "nirmal4090/nse-daily")
TOKEN = "".join(os.environ.get("HF_TOKEN", "").split()) or None
if TOKEN:
    os.environ["HF_TOKEN"] = TOKEN
FLAG_CAP = 5000         # flagged_records rows kept per (file, check); counts in integrity_issues are always full

# ---------------------------------------------------------------- issue registry
# check -> (question numbers, severity, proposed action)
#   action: quarantine = keep out of analysis until reviewed; correct_certain = a lossless fix is possible;
#           investigate = probably genuine market event or NSE quirk, needs a look; expected = known NSE behaviour
CHECKS = {
    "unreadable":               ("6", "critical", "quarantine"),
    "empty_file":               ("6", "high", "quarantine"),
    "wrong_container":          ("6", "high", "correct_certain"),
    "zip_member_count":         ("6", "medium", "investigate"),
    "unparseable":              ("6,8", "critical", "quarantine"),
    "malformed_lines":          ("6,8", "high", "correct_certain"),
    "inner_name_date_mismatch": ("7", "medium", "investigate"),
    "content_date_mismatch":    ("7", "high", "quarantine"),
    "content_date_missing":     ("7", "low", "investigate"),
    "manifest_ok_file_missing": ("4", "high", "investigate"),
    "file_without_manifest_ok": ("4", "low", "investigate"),
    "duplicate_file_same_day":  ("4,11", "medium", "correct_certain"),
    "identical_file_other_day": ("4,11", "critical", "quarantine"),
    "stale_repeat_of_prev_day": ("11", "critical", "quarantine"),
    "row_count_low":            ("6,16", "high", "investigate"),
    "exact_duplicate_rows":     ("10", "medium", "correct_certain"),
    "duplicate_key_diff_values": ("10,20", "high", "quarantine"),
    "null_key_field":           ("12", "high", "quarantine"),
    "null_price":               ("12", "medium", "quarantine"),
    "invalid_symbol":           ("13", "medium", "quarantine"),
    "invalid_series":           ("13", "low", "investigate"),
    "invalid_instrument":       ("13,17", "high", "quarantine"),
    "invalid_option_type":      ("17,18", "high", "quarantine"),
    "futures_with_option_fields": ("18", "high", "quarantine"),
    "option_bad_strike":        ("17", "high", "quarantine"),
    "invalid_expiry":           ("13,17", "high", "quarantine"),
    "expiry_before_trade_date": ("13,17", "high", "quarantine"),
    "expiry_far_future":        ("13,17", "low", "investigate"),
    "negative_value":           ("14", "high", "quarantine"),
    "traded_with_zero_close":   ("14,16", "medium", "quarantine"),
    "avg_price_outside_range":  ("14", "medium", "quarantine"),
    "ohlc_inconsistent":        ("15", "high", "quarantine"),
    "extreme_price_change":     ("16", "info", "investigate"),
    "prev_close_mismatch":      ("16", "info", "investigate"),
    "extreme_volume_change":    ("16", "info", "investigate"),
    "settle_missing":           ("12", "medium", "investigate"),
    "lot_mismatch_reference":   ("19", "medium", "investigate"),
    "oi_not_multiple_of_lot":   ("19", "low", "investigate"),
    "chain_underlying_varies":  ("21", "medium", "investigate"),
    "chain_monotonicity":       ("21", "info", "investigate"),
    "chain_file_vs_fo_bhav":    ("21,24", "high", "investigate"),
    "chain_unpaired_strikes":   ("21", "info", "expected"),
    "fut_vs_index_gap":         ("24", "medium", "investigate"),
    "underlying_vs_index":      ("24", "medium", "investigate"),
    "index_file_vs_history":    ("24", "medium", "investigate"),
    "index_ohlc_inconsistent":  ("15,24", "medium", "investigate"),
    "index_duplicate_dates":    ("24", "high", "correct_certain"),
    "index_bad_close":          ("24", "high", "quarantine"),
    "series_NA_read_as_missing": ("12,26", "medium", "correct_certain"),
    "fo_close_outside_range":   ("15", "info", "expected"),
    "expected_nse_quirk":       ("13,17", "info", "expected"),
    "expiry_extended_closure":  ("17", "info", "expected"),
    "index_rounding_only":      ("24", "info", "expected"),
    "audit_could_not_check":    ("6", "low", "investigate"),
    "delivery_file_wrong_day_suspected": ("7,23", "high", "quarantine"),
    "index_day_missing":        ("1,24", "low", "investigate"),
    "vix_sources_disagree":     ("24", "medium", "investigate"),
    "cm_without_fo":            ("22", "medium", "investigate"),
    "fo_without_cm":            ("22", "medium", "investigate"),
    "delivery_gt_traded":       ("23", "high", "quarantine"),
    "delivery_pct_mismatch":    ("23", "low", "investigate"),
    "delivery_qty_vs_cm":       ("23", "medium", "investigate"),
    "delivery_close_vs_cm":     ("23,24", "medium", "investigate"),
    "delivery_symbol_not_in_cm": ("23", "low", "investigate"),
    "cm_eq_missing_in_delivery": ("23", "low", "investigate"),
    "participant_missing_client_type": ("25", "high", "quarantine"),
    "participant_sum_mismatch": ("25", "high", "quarantine"),
    "participant_long_short_mismatch": ("25", "medium", "investigate"),
    "participant_total_mismatch": ("25", "medium", "investigate"),
    "participant_date_mismatch": ("25", "high", "quarantine"),
    "fo_ban_symbol_not_in_fo":  ("13", "low", "investigate"),
    "parquet_unreadable":       ("9", "critical", "quarantine"),
    "parquet_schema_differs":   ("9", "high", "investigate"),
    "parquet_rows_differ":      ("26", "high", "investigate"),
    "parquet_day_missing":      ("26", "high", "investigate"),
    "parquet_day_without_raw":  ("26", "medium", "investigate"),
    "header_layout_unexpected": ("8", "medium", "investigate"),
    "raw_original_missing":     ("31", "critical", "investigate"),
    "raw_vs_cleaned_unexplained": ("30,31", "high", "investigate"),
    "change_log_incomplete":    ("30", "medium", "investigate"),
    "deleted_original_not_recoverable": ("31", "critical", "investigate"),
    "deleted_copy_differs":     ("31", "high", "investigate"),
}


class Log:
    def __init__(self):
        self.issues, self.flags, self.fcount = [], [], Counter()

    def issue(self, check, dataset, day, path, n, detail="", example=""):
        q, sev, act = CHECKS[check]
        self.issues.append({"question": q, "severity": sev, "dataset": dataset, "date": day, "path": path,
                            "check": check, "records_affected": int(n), "detail": str(detail)[:300],
                            "example": str(example)[:300], "proposed_action": act})

    def flag(self, check, dataset, day, path, key, field, value, expected=""):
        k = (path, check)
        self.fcount[k] += 1
        if self.fcount[k] <= FLAG_CAP:
            self.flags.append({"check": check, "dataset": dataset, "date": day, "path": path, "record_key": key,
                               "field": field, "value": value, "expected_or_context": expected,
                               "proposed_action": CHECKS[check][2]})

    def flag_df(self, check, dataset, day, path, df, keycols, field, expected=""):
        """Flag every row of df; one issue row with the full count."""
        if df is None or len(df) == 0:
            return 0
        n = len(df)
        ex = []
        for _, r in df.head(FLAG_CAP).iterrows():
            key = "|".join(str(r.get(c, "")) for c in keycols)
            val = "|".join(f"{f}={r.get(f, '')}" for f in field.split(",")) if field else ""
            self.flag(check, dataset, day, path, key, field, val, expected)
            if len(ex) < 3:
                ex.append(key + (" " + val if val else ""))
        self.fcount[(path, check)] += max(0, n - FLAG_CAP)
        self.issue(check, dataset, day, path, n, expected, "; ".join(ex))
        return n


def write_csv(path, rows, cols):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pd.DataFrame(rows, columns=cols).to_csv(path, index=False)


ISSUE_COLS = ["question", "severity", "dataset", "date", "path", "check", "records_affected", "detail", "example",
              "proposed_action"]
FLAG_COLS = ["check", "dataset", "date", "path", "record_key", "field", "value", "expected_or_context",
             "proposed_action"]


# ---------------------------------------------------------------- reading
def open_raw(path):
    """-> (body bytes or None, container_note, inner_name, member_count, error)"""
    b = open(path, "rb").read()
    note, inner, members = "", "", 1
    if path.endswith(".zip"):
        if b[:4] != b"PK\x03\x04":
            return None, "not_a_zip", "", 0, f"first bytes {b[:8]!r}"
        try:
            z = zipfile.ZipFile(io.BytesIO(b))
            bad = z.testzip()
            if bad:
                return None, "crc_error", bad, len(z.namelist()), f"CRC error in {bad}"
            names = z.namelist()
            members = len(names)
            inner = names[0]
            b = z.read(inner)
        except Exception as e:
            return None, "bad_zip", "", 0, f"{type(e).__name__}: {e}"
    elif path.endswith(".gz"):
        if b[:2] != b"\x1f\x8b":
            return None, "not_gzip", "", 0, f"first bytes {b[:8]!r}"
        try:
            b = gzip.decompress(b)
        except Exception as e:
            return None, "bad_gzip", "", 0, f"{type(e).__name__}: {e}"
        if b[:4] == b"PK\x03\x04":
            note = "zip_inside_gzip"
    return b, note, inner, members, ""


def sniff(b):
    if b[:4] == b"\xd0\xcf\x11\xe0":
        return "xls_ole"
    if b[:4] == b"PK\x03\x04":
        return "zip"
    if b"<html" in b[:600].lower():
        return "html"
    return "text"


MONTHS = {m: i for i, m in enumerate(["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV",
                                      "DEC"], 1)}


def parse_day(s):
    s = str(s).strip().strip('"').strip()
    if not s or s.lower() == "nan":
        return None
    for fmt in ("%d-%b-%Y", "%d-%b-%y", "%Y-%m-%d", "%d-%m-%Y", "%d-%B-%Y", "%d%b%Y", "%d%m%Y", "%b %d, %Y",
                "%B %d, %Y", "%d/%m/%Y"):
        try:
            return datetime.strptime(s.title() if "%b" in fmt or "%B" in fmt else s, fmt).date().isoformat()
        except ValueError:
            pass
    return None


def text_date(t):
    """First date written in free text (titles of participant / fo_ban / fii_stats files)."""
    for pat in (r"(\d{1,2}-[A-Za-z]{3,9}-\d{4})", r"([A-Za-z]{3,9}\.? ?\d{1,2}, ?\d{4})", r"(\d{2}-\d{2}-\d{4})",
                r"(\d{1,2}/\d{1,2}/\d{4})", r"(\d{1,2} [A-Za-z]{3,9},? \d{4})", r"(\d{2}[A-Za-z]{3}\d{4})"):
        m = re.search(pat, t)
        if m:
            g = re.sub(r",(?=\d)", ", ", m.group(1).replace(".", ""))
            g = re.sub(r"^([A-Za-z]{3,9})(\d)", r"\1 \2", g)
            if re.fullmatch(r"\d{1,2} [A-Za-z]{3,9},? \d{4}", g):
                g = "-".join(g.replace(",", "").split())
            d = parse_day(g)
            if d:
                return d
    return None


def inner_name_date(name):
    """NSE inner file names: cm03JAN2000bhav.csv, fo03JAN2000bhav.csv, BhavCopy_NSE_CM_0_0_0_20240708_F_0000.csv."""
    m = re.search(r"(\d{2})([A-Z]{3})(\d{4})", name.upper())
    if m and m.group(2) in MONTHS:
        return f"{m.group(3)}-{MONTHS[m.group(2)]:02d}-{m.group(1)}"
    m = re.search(r"(20\d{2})(\d{2})(\d{2})", name)
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    return None


def num(s):
    return pd.to_numeric(pd.Series(s).astype("string").str.replace(",", "").str.strip(), errors="coerce")


def md5(b):
    return hashlib.md5(b).hexdigest()


def frame_hash(df, cols):
    """Order-independent content hash of selected columns (dates excluded) -> detects a stale copy of another day."""
    if df is None or len(df) == 0:
        return ""
    h = pd.util.hash_pandas_object(df[cols].astype(str), index=False).values
    return hashlib.md5(np.sort(h).tobytes()).hexdigest()


def count_bad_lines(text):
    """Lines with more fields than the header (two rows joined) or fewer than half (truncated)."""
    lines = [l for l in text.splitlines() if l.strip()]
    if not lines:
        return 0, 0
    n = len(lines[0].split(","))
    longer = sum(1 for l in lines[1:] if len(l.split(",")) > n)
    return longer, len(lines) - 1


# ---------------------------------------------------------------- per-dataset record checks
SYM_RE = r"^[A-Z0-9][A-Z0-9&\-_.]*$"
OPT_INSTR = r"^OPT(IDX|STK|IVX|CUR|IRD|INT)$"
FUT_INSTR = r"^FUT(IDX|STK|IVX|CUR|IRD|IRF|INT|IRT|IRC)$"


def check_cm(L, day, path, text):
    import unified
    raw_df = pd.read_csv(io.StringIO(text), dtype=str, skipinitialspace=True)
    raw_df.columns = [c.strip() for c in raw_df.columns]
    raw_df = raw_df.loc[:, [c for c in raw_df.columns if c and not c.startswith("Unnamed")]]
    exact = int(raw_df.duplicated().sum())
    df = unified.cm_rows(text)
    for c in ("symbol", "series", "isin"):
        df[c] = df[c].astype("string").str.strip()
    for c in ("open", "high", "low", "close", "last", "prev_close", "volume", "value_rs", "trades"):
        df[c] = num(df[c]).values
    content_dates = None
    dcol = "TradDt" if "TradDt" in raw_df else ("TIMESTAMP" if "TIMESTAMP" in raw_df else None)
    if dcol:
        content_dates = {parse_day(x) for x in raw_df[dcol].dropna().unique()[:20]}
    ds = "cm_bhav"
    if exact:
        L.issue("exact_duplicate_rows", ds, day, path, exact, "identical lines repeated; drop the repeats")
    d2 = df.drop_duplicates()
    dk = d2[d2.duplicated(["symbol", "series"], keep=False)]
    L.flag_df("duplicate_key_diff_values", ds, day, path, dk, ["symbol", "series"], "close,volume",
              "same symbol+series twice with different values")
    L.flag_df("null_key_field", ds, day, path, df[df.symbol.isna() | (df.symbol == "") | df.series.isna()],
              ["symbol", "series"], "symbol,series")
    L.flag_df("null_price", ds, day, path, df[df.close.isna()], ["symbol", "series"], "close")
    L.flag_df("invalid_symbol", ds, day, path, df[~df.symbol.fillna("").str.match(SYM_RE)], ["symbol", "series"],
              "symbol")
    L.flag_df("invalid_series", ds, day, path, df[~df.series.fillna("").str.match(r"^[A-Z0-9]{1,3}$")],
              ["symbol", "series"], "series")
    numc = ["open", "high", "low", "close", "last", "prev_close", "volume", "value_rs", "trades"]
    neg = df[(df[numc] < 0).any(axis=1)]
    L.flag_df("negative_value", ds, day, path, neg, ["symbol", "series"], ",".join(numc))
    L.flag_df("traded_with_zero_close", ds, day, path, df[(df.volume > 0) & ~(df.close > 0)], ["symbol", "series"],
              "volume,close")
    pos = df[(df[["open", "high", "low", "close"]] > 0).all(axis=1)]
    tol = 1e-6
    bad = pos[(pos.low > pos.open + tol) | (pos.low > pos.close + tol) | (pos.high < pos.open - tol) |
              (pos.high < pos.close - tol) | (pos.low > pos.high + tol)]
    L.flag_df("ohlc_inconsistent", ds, day, path, bad, ["symbol", "series"], "open,high,low,close",
              "need low <= open,close <= high")
    t = pos[(pos.volume > 0) & (pos.value_rs > 0)]
    avg = t.value_rs / t.volume
    L.flag_df("avg_price_outside_range", ds, day, path, t[(avg < t.low * 0.98) | (avg > t.high * 1.02)],
              ["symbol", "series"], "value_rs,volume,low,high", "traded value / volume should fall inside low..high")
    eq = df[df.series.isin(["EQ", "BE", "BZ", "SM", "ST"]) & (df.prev_close > 0) & (df.close > 0)]
    chg = (eq.close / eq.prev_close - 1).abs()
    L.flag_df("extreme_price_change", ds, day, path, eq[chg > 0.5], ["symbol", "series"], "prev_close,close",
              "close moved >50% vs prev_close (corporate action or error)")
    return df, content_dates, exact


def check_fo(L, day, path, text, idx_close):
    import fo_unified
    raw_df = pd.read_csv(io.StringIO(text), dtype=str, low_memory=False)
    raw_df.columns = [c.strip() for c in raw_df.columns]
    rawc = raw_df.loc[:, [c for c in raw_df.columns if c and not c.startswith("Unnamed")]]
    exact = int(rawc.duplicated().sum())
    udiff = "FinInstrmTp" in raw_df.columns
    dcol = "TradDt" if udiff else ("TIMESTAMP" if "TIMESTAMP" in raw_df else None)
    content_dates = {parse_day(x) for x in raw_df[dcol].dropna().unique()[:20]} if dcol else None
    ds = "fo_bhav"
    if udiff:
        df = fo_unified.from_udiff(raw_df.copy(), "x")
    else:
        instr = raw_df["INSTRUMENT"].astype(str).str.strip()
        footer = ~instr.str.match(r"^(FUT|OPT)[A-Z]{3}$")
        junk = raw_df[footer & instr.ne("nan")]
        if len(junk):
            L.flag_df("invalid_instrument", ds, day, path, junk.assign(INSTRUMENT=instr[footer & instr.ne("nan")]),
                      ["INSTRUMENT", "SYMBOL"], "INSTRUMENT", "non-contract line (footer or garbage)")
        df = fo_unified.from_old(raw_df.copy(), day, "x")
        opt_raw = raw_df.loc[~footer, "OPTION_TYP" if "OPTION_TYP" in raw_df else "OPTIONTYPE"].astype(str).str.strip()
        isopt = raw_df.loc[~footer, "INSTRUMENT"].str.strip().str.startswith("OPT")
        bad_ot = (isopt & ~opt_raw.str.upper().isin(["CE", "PE", "CA", "PA"])) | \
                 (~isopt & ~opt_raw.str.upper().isin(["XX", "", "NAN", "-"]))
        L.flag_df("invalid_option_type", ds, day, path, raw_df.loc[~footer][bad_ot.values],
                  ["INSTRUMENT", "SYMBOL", "EXPIRY_DT", "STRIKE_PR"], "OPTION_TYP" if "OPTION_TYP" in raw_df else
                  "OPTIONTYPE", "options need CE/PE/CA/PA, futures XX")
    df = fo_unified.tidy(df)
    df["symbol"] = df.symbol.astype("string").str.strip()
    instr = df.instrument.astype("string")
    isopt = instr.str.match(OPT_INSTR).fillna(False)
    isfut = instr.str.match(FUT_INSTR).fillna(False)
    key = ["instrument", "symbol", "expiry", "strike", "option_type"]
    if exact:
        L.issue("exact_duplicate_rows", ds, day, path, exact, "identical lines repeated; drop the repeats")
    if udiff:
        L.flag_df("invalid_instrument", ds, day, path, df[~(isopt | isfut)], key, "instrument")
        L.flag_df("invalid_option_type", ds, day, path, df[isopt & ~df.option_type.isin(["CE", "PE"])], key,
                  "option_type")
    L.flag_df("futures_with_option_fields", ds, day, path,
              df[isfut & (df.option_type.isin(["CE", "PE"]) | (df.strike.fillna(0) > 0))], key, "option_type,strike",
              "futures must have no strike and no option type")
    L.flag_df("option_bad_strike", ds, day, path, df[isopt & ~(df.strike > 0)], key, "strike")
    exp = pd.to_datetime(df.expiry, errors="coerce")
    tday = pd.Timestamp(day)
    L.flag_df("invalid_expiry", ds, day, path, df[exp.isna()], key, "expiry")
    L.flag_df("expiry_before_trade_date", ds, day, path, df[exp < tday], key, "expiry")
    L.flag_df("expiry_far_future", ds, day, path, df[exp > tday + pd.Timedelta(days=366 * 11)], key, "expiry")
    L.flag_df("invalid_symbol", ds, day, path, df[~df.symbol.fillna("").str.match(SYM_RE)], key, "symbol")
    L.flag_df("null_key_field", ds, day, path, df[df.symbol.isna() | df.instrument.isna()], key, "symbol,instrument")
    d2 = df.drop_duplicates()
    dm = d2.duplicated(key, keep=False)
    if dm.any():   # 2003 all-zero placeholder twins are a known NSE quirk handled by fo_unified
        price = ["open", "high", "low", "close", "settle", "contracts", "oi"]
        empty = dm & (d2[price].fillna(0) == 0).all(axis=1)
        rest = d2[~empty]
        L.flag_df("duplicate_key_diff_values", ds, day, path, rest[rest.duplicated(key, keep=False)], key,
                  "close,oi,contracts", "same contract twice with different values")
        if empty.any():
            L.issue("exact_duplicate_rows", ds, day, path, int(empty.sum()),
                    "all-zero placeholder twin of a real contract row (dropped by fo_unified)")
    numc = ["open", "high", "low", "close", "settle", "contracts", "value_lakh", "oi", "strike"]
    L.flag_df("negative_value", ds, day, path, df[(df[numc] < 0).any(axis=1)], key, ",".join(numc))
    L.flag_df("traded_with_zero_close", ds, day, path, df[(df.contracts > 0) & ~(df.close > 0)], key,
              "contracts,close")
    t = df[(df.contracts > 0) & (df[["open", "high", "low", "close"]] > 0).all(axis=1)]
    tol = 1e-6
    bad = t[(t.low > t.open + tol) | (t.low > t.close + tol) | (t.high < t.open - tol) | (t.high < t.close - tol)]
    L.flag_df("ohlc_inconsistent", ds, day, path, bad, key, "open,high,low,close", "need low <= open,close <= high")
    if len(df) and df.settle.isna().mean() > 0.5:
        L.issue("settle_missing", ds, day, path, int(df.settle.isna().sum()), "settle price empty on most rows")
    # option chain consistency (index options, two nearest expiries per symbol)
    io_ = df[instr.eq("OPTIDX") & (df.strike > 0) & df.option_type.isin(["CE", "PE"])].copy()
    io_["exp"] = pd.to_datetime(io_.expiry)
    unpaired = mono = varies = 0
    ex_mono = []
    for sym, g in io_.groupby("symbol"):
        for e in sorted(g.exp.dropna().unique())[:2]:
            ge = g[g.exp == e]
            if udiff and ge.underlying.nunique() > 1:
                varies += 1
            ce = ge[ge.option_type == "CE"].set_index("strike").settle.sort_index()
            pe = ge[ge.option_type == "PE"].set_index("strike").settle.sort_index()
            unpaired += len(set(ce.index) ^ set(pe.index))
            for s, sign in ((ce, -1), (pe, 1)):   # CE value falls with strike, PE value rises
                s = s[s > 0]
                if len(s) > 2:
                    d = s.diff().dropna() * sign
                    v = d[d < -np.maximum(1.0, 0.01 * s.loc[d.index])]
                    mono += len(v)
                    idx = list(s.index)
                    for k in v.index:
                        pk = idx[idx.index(k) - 1]
                        L.flag("chain_monotonicity", ds, day, path, f"{sym}|{str(e)[:10]}|{'CE' if sign < 0 else 'PE'}|{k}",
                               "settle", f"settle={s.loc[k]}", f"strike {pk} settle={s.loc[pk]}")
                    if len(v) and len(ex_mono) < 3:
                        ex_mono.append(f"{sym} {str(e)[:10]} strike {v.index[0]}")
    if varies:
        L.issue("chain_underlying_varies", ds, day, path, varies, "index option chain with more than one underlying")
    if mono:
        L.issue("chain_monotonicity", ds, day, path, mono,
                "settle price moves the wrong way with strike (>1% / Rs 1)", "; ".join(ex_mono))
    if unpaired:
        L.issue("chain_unpaired_strikes", ds, day, path, unpaired, "strike listed for only CE or only PE")
    # futures and the underlying vs the index close
    if idx_close:
        fi = df[instr.eq("FUTIDX") & (df.close > 0)].copy()
        fi["exp"] = pd.to_datetime(fi.expiry)
        for sym, iname in (("NIFTY", "NIFTY_50"), ("BANKNIFTY", "NIFTY_BANK")):
            ic = idx_close.get(iname)
            g = fi[fi.symbol == sym].sort_values("exp")
            if ic and len(g):
                near = g.iloc[0]
                gap = near.close / ic - 1
                if abs(gap) > 0.03:
                    L.issue("fut_vs_index_gap", ds, day, path, 1, f"{sym} near-month future {near.close} vs index "
                            f"{ic} ({gap:+.1%})")
            if udiff and ic:
                u = df[(df.symbol == sym) & (df.underlying > 0)].underlying
                if len(u) and abs(u.median() / ic - 1) > 0.005:
                    L.issue("underlying_vs_index", ds, day, path, int(len(u)),
                            f"{sym} UndrlygPric median {u.median()} vs index close {ic}")
    return df, content_dates, exact


def check_delivery(L, day, path, text, cm):
    import unified
    ds = "delivery"
    if text.lstrip().startswith("SYMBOL"):
        raw_df = pd.read_csv(io.StringIO(text), dtype=str, skipinitialspace=True)
        raw_df.columns = [c.strip() for c in raw_df.columns]
        content_dates = {parse_day(x) for x in raw_df["DATE1"].dropna().unique()[:10]} if "DATE1" in raw_df else None
        exact = int(raw_df.duplicated().sum())
    else:
        raw_df = None
        first = next((l for l in text.splitlines() if l.startswith("10,")), "")
        f = first.split(",")
        content_dates = {parse_day(f[2])} if len(f) > 2 else None
        rec = [l for l in text.splitlines() if l.startswith("20,")]
        exact = len(rec) - len(set(rec))
    df = unified.delivery_rows(text)
    for c in ("symbol", "series"):
        df[c] = df[c].astype("string").str.strip()
    for c in ("traded_qty", "deliverable_qty", "deliverable_pct"):
        df[c] = num(df[c]).values
    if exact:
        L.issue("exact_duplicate_rows", ds, day, path, exact, "identical lines repeated; drop the repeats")
    d2 = df.drop_duplicates()
    L.flag_df("duplicate_key_diff_values", ds, day, path, d2[d2.duplicated(["symbol", "series"], keep=False)],
              ["symbol", "series"], "traded_qty,deliverable_qty")
    L.flag_df("null_key_field", ds, day, path, df[df.symbol.isna() | (df.symbol == "")], ["symbol", "series"], "symbol")
    L.flag_df("negative_value", ds, day, path, df[(df[["traded_qty", "deliverable_qty"]] < 0).any(axis=1)],
              ["symbol", "series"], "traded_qty,deliverable_qty")
    L.flag_df("delivery_gt_traded", ds, day, path, df[df.deliverable_qty > df.traded_qty + 0.5], ["symbol", "series"],
              "traded_qty,deliverable_qty", "deliverable quantity cannot exceed traded quantity")
    t = df[(df.traded_qty > 0) & df.deliverable_pct.notna() & df.deliverable_qty.notna()]
    pct = t.deliverable_qty / t.traded_qty * 100
    L.flag_df("delivery_pct_mismatch", ds, day, path, t[(pct - t.deliverable_pct).abs() > 0.06], ["symbol", "series"],
              "traded_qty,deliverable_qty,deliverable_pct", "pct should equal deliverable/traded*100 (rounded)")
    if cm is not None and len(cm):
        c = cm.drop_duplicates(["symbol", "series"])
        m = df.drop_duplicates(["symbol", "series"]).merge(c[["symbol", "series", "volume", "close"]],
                                                           on=["symbol", "series"], how="left")
        notin = m[m.volume.isna()]
        L.flag_df("delivery_symbol_not_in_cm", ds, day, path, notin, ["symbol", "series"], "traded_qty")
        mm = m[m.volume.notna() & (m.traded_qty.notna()) & ((m.traded_qty - m.volume).abs() > 0.5)]
        L.flag_df("delivery_qty_vs_cm", ds, day, path, mm, ["symbol", "series"], "traded_qty,volume",
                  "delivery traded quantity vs bhavcopy volume")
        eq = c[c.series.isin(["EQ"]) & (c.volume > 0)]
        miss = eq[~eq.set_index(["symbol", "series"]).index.isin(df.set_index(["symbol", "series"]).index)]
        L.flag_df("cm_eq_missing_in_delivery", ds, day, path, miss, ["symbol", "series"], "volume")
        if raw_df is not None and "CLOSE_PRICE" in raw_df:
            r = raw_df.assign(symbol=raw_df.SYMBOL.str.strip(), series=raw_df.SERIES.str.strip(),
                              dclose=num(raw_df.CLOSE_PRICE).values)
            r = r.merge(c[["symbol", "series", "close"]], on=["symbol", "series"])
            L.flag_df("delivery_close_vs_cm", ds, day, path, r[(r.dclose - r.close).abs() > 0.011],
                      ["symbol", "series"], "dclose,close", "sec_bhavdata close vs bhavcopy close")
    return df, content_dates, exact


PCOLS = ["future_index_long", "future_index_short", "future_stock_long", "future_stock_short",
         "option_index_call_long", "option_index_put_long", "option_index_call_short", "option_index_put_short",
         "option_stock_call_long", "option_stock_put_long", "option_stock_call_short", "option_stock_put_short",
         "total_long", "total_short"]


def check_participant(L, day, path, text, kind):
    import unified
    ds = f"participant_{kind}"
    content_dates = {text_date(text[:400])} - {None}
    df = unified.participant_rows(text, kind)
    for c in PCOLS:
        if c not in df:
            df[c] = np.nan
        df[c] = num(df[c]).values
    types = set(df.client_type)
    miss = {"Client", "DII", "FII", "Pro", "Total"} - types
    if miss:
        L.issue("participant_missing_client_type", ds, day, path, len(miss), f"missing {sorted(miss)}; have {sorted(types)}")
    L.flag_df("null_price", ds, day, path, df[df[PCOLS].isna().any(axis=1)], ["client_type"], ",".join(PCOLS[:4]),
              "empty count")
    L.flag_df("negative_value", ds, day, path, df[(df[PCOLS] < 0).any(axis=1)], ["client_type"], "")
    if not miss:
        parts = df[df.client_type.isin(["Client", "DII", "FII", "Pro"])][PCOLS].sum()
        tot = df[df.client_type == "Total"][PCOLS].iloc[0]
        bad = [c for c in PCOLS if abs(parts[c] - tot[c]) > 0.5]
        if bad:
            L.issue("participant_sum_mismatch", ds, day, path, len(bad), "Client+DII+FII+Pro != Total for "
                    + ", ".join(bad), "; ".join(f"{c}: {parts[c]:.0f} vs {tot[c]:.0f}" for c in bad[:3]))
        pairs = [("future_index_long", "future_index_short"), ("future_stock_long", "future_stock_short"),
                 ("option_index_call_long", "option_index_call_short"), ("option_index_put_long", "option_index_put_short"),
                 ("option_stock_call_long", "option_stock_call_short"), ("option_stock_put_long", "option_stock_put_short"),
                 ("total_long", "total_short")]
        bad = [(a, b) for a, b in pairs if abs(tot[a] - tot[b]) > 0.5]
        if bad:
            L.issue("participant_long_short_mismatch", ds, day, path, len(bad), "market-wide long != short for "
                    + ", ".join(a.replace("_long", "") for a, _ in bad))
    lc = [c for c in PCOLS if c.endswith("_long") and not c.startswith("total")]
    sc = [c for c in PCOLS if c.endswith("_short") and not c.startswith("total")]
    rowbad = df[((df[lc].sum(axis=1) - df.total_long).abs() > 0.5) | ((df[sc].sum(axis=1) - df.total_short).abs() > 0.5)]
    L.flag_df("participant_total_mismatch", ds, day, path, rowbad, ["client_type"], "total_long,total_short",
              "row total != sum of its long (short) columns")
    return df, content_dates


def check_indices(L, day, path, text, hist):
    ds = "indices"
    df = pd.read_csv(io.StringIO(text), dtype=str)
    df.columns = [c.strip() for c in df.columns]
    content_dates = {parse_day(x) for x in df["Index Date"].dropna().unique()[:5]} if "Index Date" in df else None
    n = pd.DataFrame({"name": df["Index Name"].str.strip(),
                      "open": num(df["Open Index Value"]).values, "high": num(df["High Index Value"]).values,
                      "low": num(df["Low Index Value"]).values, "close": num(df["Closing Index Value"]).values})
    L.flag_df("index_duplicate_dates", ds, day, path, n[n.duplicated("name", keep=False)], ["name"], "close",
              "index listed twice in one day's file")
    L.flag_df("index_bad_close", ds, day, path, n[~(n.close > 0)], ["name"], "close")
    p = n[(n[["open", "high", "low", "close"]] > 0).all(axis=1)]
    bad = p[(p.low > p[["open", "close"]].min(axis=1) + 0.011) | (p.high < p[["open", "close"]].max(axis=1) - 0.011)]
    L.flag_df("index_ohlc_inconsistent", ds, day, path, bad, ["name"], "open,high,low,close")
    closes = {}
    for r in n.itertuples():
        k = re.sub(r"[^A-Z0-9]+", "_", str(r.name).upper()).strip("_")
        closes[k] = r.close
    closes.setdefault("NIFTY_BANK", closes.get("BANK_NIFTY") or closes.get("NIFTY_BANK"))
    mism = []
    for k, c in closes.items():
        h = hist.get(k, {}).get(day)
        if h and c and abs(c / h - 1) > 0.0005:
            mism.append((k, c, h))
    for k, c, h in mism:
        L.flag("index_file_vs_history", ds, day, path, k, "close", c, f"index_history close {h}")
    if mism:
        L.issue("index_file_vs_history", ds, day, path, len(mism), "ind_close_all close vs index_history close (>0.05%)",
                "; ".join(f"{k} {c} vs {h}" for k, c, h in mism[:3]))
    return closes, content_dates


# ---------------------------------------------------------------- Parquet vs raw
def pq_days(pq_path):
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(pq_path)
    m = {}
    for i in range(pf.metadata.num_row_groups):
        st = pf.metadata.row_group(i).column(0).statistics
        lo, hi = (st.min, st.max) if st is not None and st.has_min_max else (None, None)
        if lo is None or lo != hi:
            t = pf.read_row_group(i, columns=["date"]).column(0).to_pandas()
            for d in t.unique():
                m.setdefault(str(d), []).append(i)
        else:
            m.setdefault(str(lo), []).append(i)
    return pf, m


def pq_compare(L, family, day, path, raw_norm, pf, rg_map, cols):
    """Multiset compare of the builder-normalised raw rows with the Parquet rows of that date."""
    rgs = rg_map.get(day)
    if not rgs:
        L.issue("parquet_day_missing", family, day, path, len(raw_norm), f"raw file has rows but {family} Parquet has none")
        return
    p = pd.concat([pf.read_row_group(i).to_pandas() for i in rgs])
    p = p[p["date"].astype(str) == day]

    def canon(df):
        x = df[cols].copy()
        for c in cols:
            if pd.api.types.is_numeric_dtype(x[c]):
                x[c] = x[c].astype(float).round(4)
            x[c] = x[c].astype(str).replace({"<NA>": "nan", "None": "nan", "NaT": "nan"})
        return Counter(map(tuple, x.values.tolist()))
    a, b = canon(raw_norm), canon(p)
    only_raw, only_pq = sum((a - b).values()), sum((b - a).values())
    if only_raw or only_pq:
        ex = list((a - b).keys())[:1] + list((b - a).keys())[:1]
        L.issue("parquet_rows_differ", family, day, path, only_raw + only_pq,
                f"raw rows {len(raw_norm)}, parquet rows {len(p)}; {only_raw} only in raw, {only_pq} only in parquet",
                " || ".join(map(str, ex)))


def norm_for_parquet(family, df):
    """Repeat the unified builders' cleaning so raw and Parquet are comparable."""
    df = df.drop_duplicates()
    if family == "fo":
        key = ["instrument", "symbol", "expiry", "strike", "option_type"]
        price = ["open", "high", "low", "close", "settle", "contracts", "oi"]
        dm = df.duplicated(key, keep=False)
        if dm.any():
            df = df[~(dm & (df[price].fillna(0) == 0).all(axis=1))]
    return df


# ---------------------------------------------------------------- year job
def load_index_history(local):
    hist = {}
    for f in glob.glob(f"{local}/index_history/*.csv"):
        nm = os.path.basename(f)[:-4]
        if nm in ("summary",):
            continue
        try:
            d = pd.read_csv(f, usecols=["date", "close"])
            hist[nm] = dict(zip(d.date.astype(str), pd.to_numeric(d.close, errors="coerce")))
        except Exception:
            pass
    return hist


def layout_sig(ds, text):
    lines = [l for l in text.splitlines() if l.strip()][:5]
    if not lines:
        return "", 0
    h = lines[0]
    if ds.startswith("participant") or ds == "delivery" and not h.startswith("SYMBOL"):
        h = next((l for l in lines if "client" in l.lower() or l.startswith("Record")), h)
    if ds == "fo_ban":
        h = "fo_ban_title"
    h = re.sub(r"\d{1,2}[-/ ]?[A-Za-z]{3,9}[-/ ,]*\d{2,4}|\d{8}|\d{2}-\d{2}-\d{4}", "<date>", h)
    cols = [c.strip() for c in h.split(",")]
    return hashlib.md5("|".join(cols).encode()).hexdigest()[:8], len(cols)


def _retry(fn, *a, **k):
    """HF answers 429 when many jobs start at once; wait out the 5-minute window and try again."""
    for i in range(6):
        try:
            return fn(*a, **k)
        except Exception as e:
            if "429" not in str(e) and "rate limit" not in str(e).lower() or i == 5:
                raise
            time.sleep(90 * (i + 1))


def year(y):
    from huggingface_hub import snapshot_download
    y = int(y)
    L = Log()
    local = _retry(snapshot_download, RID, repo_type="dataset", token=TOKEN, local_dir=f"/tmp/i{y}", allow_patterns=[
        f"history/{y}/**", f"history_raw/history/{y}/**", f"data/{y}/**", f"cm_unified/cm_{y}.parquet",
        f"fo_unified/fo_{y}.parquet", f"delivery_unified/delivery_{y}.parquet",
        f"participant_unified/participant_{y}.parquet", f"reference/parts/lots_{y}.csv", "index_history/*.csv",
        f"derived/fo_nse_web_{y}*.csv"])
    hist = load_index_history(local)
    man_path = f"{local}/history/{y}/manifest.json"
    man = json.load(open(man_path)) if os.path.exists(man_path) else {}
    # every raw file of the year: (day, dataset, path, origin)
    files = []
    for p in glob.glob(f"{local}/history/{y}/*/*"):
        name = os.path.basename(p)
        ds, rest = name.split(".")[0].rsplit("_", 1)
        files.append((f"{rest[:4]}-{rest[4:6]}-{rest[6:8]}", ds, p, "history"))
    for p in glob.glob(f"{local}/data/{y}/*/*/*"):
        name = os.path.basename(p)
        ds = name.split(".")[0]
        if name == "status.json" or ds.startswith("chain_"):
            continue
        files.append(("-".join(p.split("/")[-4:-1]), ds, p, "data"))
    status_rows = []
    for d, st in man.items():
        for ds, s in st.items():
            status_rows.append({"date": d, "dataset": ds, "status": s, "origin": "history"})
    for p in glob.glob(f"{local}/data/{y}/*/*/status.json"):
        d = "-".join(p.split("/")[-4:-1])
        st = json.load(open(p))
        if st.get("_holiday"):
            status_rows.append({"date": d, "dataset": "_holiday", "status": True, "origin": "data"})
            continue
        for k, v in st.items():
            if isinstance(v, dict):
                status_rows.append({"date": d, "dataset": k.split(".")[0], "status": v.get("status"), "origin": "data"})
    # duplicates of the same day/dataset (history and data both)
    seen = defaultdict(list)
    for d, ds, p, o in files:
        seen[(d, ds)].append(p)
    for (d, ds), ps in seen.items():
        if len(ps) > 1:
            L.issue("duplicate_file_same_day", ds, d, " & ".join(rel(local, x) for x in ps), len(ps),
                    "same dataset and day stored twice")
    # manifest OK but no file
    have = set(seen)
    for r in status_rows:
        if r["status"] == "OK" and r["dataset"] not in ("fii_dii", "fo_lots", "block_deals", "bulk_deals"):
            if (r["date"], r["dataset"]) not in have and not (r["dataset"] == "participant_oi" and False):
                L.issue("manifest_ok_file_missing", r["dataset"], r["date"], "", 1,
                        f"{r['origin']} status says OK but no file")
    okset = {(r["date"], r["dataset"]) for r in status_rows if r["status"] == "OK"}
    for (d, ds) in have:
        if (d, ds) not in okset and ds not in ("index_option_chain", "lot_sizes"):
            L.issue("file_without_manifest_ok", ds, d, rel(local, seen[(d, ds)][0]), 1, "file present, status not OK")
    # Parquet files
    pqs = {}
    for fam, f in (("cm", f"cm_unified/cm_{y}.parquet"), ("fo", f"fo_unified/fo_{y}.parquet"),
                   ("delivery", f"delivery_unified/delivery_{y}.parquet"),
                   ("participant", f"participant_unified/participant_{y}.parquet")):
        p = f"{local}/{f}"
        if os.path.exists(p):
            try:
                pf, m = pq_days(p)
                pqs[fam] = (pf, m, f)
            except Exception as e:
                L.issue("parquet_unreadable", fam, "", f, 1, f"{type(e).__name__}: {e}")
    lots = None
    lp = f"{local}/reference/parts/lots_{y}.csv"
    if os.path.exists(lp):
        lots = pd.read_csv(lp, usecols=["date", "symbol", "expiry", "lot_size", "instrument", "method"])
        lots = lots.set_index(["date", "symbol", "expiry", "instrument"]).lot_size
        lots = lots[~lots.index.duplicated()]
    stats = []
    by_day = defaultdict(list)
    for d, ds, p, o in sorted(files):
        by_day[d].append((ds, p, o))
    prev = {}
    fo_syms_by_day = {}
    pq_seen = defaultdict(set)
    for d in sorted(by_day):
        dd = by_day[d]
        idx_close = {k: v.get(d) for k, v in hist.items() if v.get(d)}
        cm_df = None
        order = sorted(dd, key=lambda k: ({"indices": 0, "cm_bhav": 1}.get(k[0], 2), k[2] != "data"))
        for ds, p, o in order:
            rp = rel(local, p)
            st = {"path": rp, "dataset": ds, "date": d, "origin": o, "bytes_stored": os.path.getsize(p),
                  "container": "", "inner_name": "", "inner_kind": "", "bytes_raw": "", "rows": "", "columns": "",
                  "layout_id": "", "content_date": "", "name_date_ok": "", "readable": True, "md5_raw": "",
                  "content_hash_no_date": "", "exact_dup_rows": "", "error": ""}
            stats.append(st)
            body, note, inner, members, err = open_raw(p)
            st["inner_name"] = inner
            if body is None:
                st["readable"], st["error"] = False, err
                L.issue("unreadable", ds, d, rp, 1, f"{note}: {err}")
                continue
            st["bytes_raw"], st["md5_raw"] = len(body), md5(body)
            if members > 1:
                L.issue("zip_member_count", ds, d, rp, members, f"zip has {members} members; first used")
            kind = sniff(body)
            st["inner_kind"] = kind
            if note == "zip_inside_gzip":
                L.issue("wrong_container", ds, d, rp, 1, "gzip contains a ZIP archive, not CSV; re-wrap content "
                        "losslessly after review")
                try:
                    z = zipfile.ZipFile(io.BytesIO(body))
                    names = z.namelist()
                    st["inner_name"] = "|".join(names[:3])
                    csvs = [n for n in names if n.lower().endswith(".csv")]
                    if csvs:
                        body = z.read(csvs[0])
                        kind = sniff(body)
                    elif "[Content_Types].xml" in names:      # an .xlsx workbook
                        x = pd.read_excel(io.BytesIO(body), engine="openpyxl", dtype=str)
                        st["container"] = "xlsx_in_gzip"
                        body = x.to_csv(index=False).encode("latin-1", "replace")
                        kind = "text"
                    else:
                        st["container"] = "zip_in_gzip_no_csv"
                        continue
                except Exception:
                    continue
            if len(body) < 20 or (kind == "text" and len(body.strip().splitlines()) == 0):
                if not (ds == "fo_ban"):
                    L.issue("empty_file", ds, d, rp, 1, f"{len(body)} bytes")
                    continue
            if inner:
                nd = inner_name_date(inner)
                if nd and nd != d:
                    L.issue("inner_name_date_mismatch", ds, d, rp, 1, f"inner file {inner} names {nd}")
            if ds == "fii_stats":
                st["container"] = kind
                if kind != "xls_ole":
                    L.issue("unparseable", ds, d, rp, 1, f"expected Excel (OLE) file, got {kind}")
                    continue
                try:
                    x = pd.read_excel(io.BytesIO(body), header=None, engine="xlrd", sheet_name=0)
                    st["rows"], st["columns"] = len(x), x.shape[1]
                    title = " ".join(str(v) for v in x.head(3).fillna("").values.ravel())
                    cd = text_date(title)
                    st["content_date"] = cd or ""
                    check_content_date(L, ds, d, rp, {cd} if cd else None, st)
                    vals = pd.to_numeric(pd.Series(x.iloc[3:, 1:].values.ravel()), errors="coerce")
                    if (vals < 0).any():
                        L.issue("negative_value", ds, d, rp, int((vals < 0).sum()), "negative buy/sell/OI figure")
                except Exception as e:
                    L.issue("unparseable", ds, d, rp, 1, f"{type(e).__name__}: {e}")
                continue
            if kind != "text":
                L.issue("unparseable", ds, d, rp, 1, f"expected text/CSV, got {kind}")
                continue
            text = body.decode("latin-1")
            sig, ncol = layout_sig(ds, text)
            st["layout_id"], st["columns"] = sig, ncol
            try:
                if ds == "cm_bhav":
                    longer, nl = count_bad_lines(text)
                    if longer:
                        L.issue("malformed_lines", ds, d, rp, longer, "lines hold more fields than the header "
                                "(two rows joined); split them back")
                        import audit
                        rdf, _ = audit.repair_csv(body)
                        text = rdf.to_csv(index=False)
                    df, cd, ex = check_cm(L, d, rp, text)
                    cm_df = df
                    st["rows"], st["exact_dup_rows"] = len(df), ex
                    st["content_hash_no_date"] = frame_hash(df, ["symbol", "series", "open", "high", "low", "close",
                                                                 "volume"])
                    pv = prev.get("cm")
                    if pv is not None:
                        m = df.merge(pv, on=["symbol", "series"], suffixes=("", "_p"))
                        m = m[(m.prev_close > 0) & (m.close_p > 0) & m.series.eq("EQ")]
                        mm = m[(m.prev_close / m.close_p - 1).abs() > 0.005]
                        if len(mm):
                            L.issue("prev_close_mismatch", ds, d, rp, len(mm), "PREVCLOSE differs >0.5% from previous "
                                    "session's CLOSE (corporate actions adjust it)",
                                    "; ".join(f"{r.symbol} {r.prev_close} vs {r.close_p}" for r in mm.head(3).itertuples()))
                        vm = m[(m.volume > 0) & (m.volume_p > 0) & ((m.volume / m.volume_p) > 50) & (m.volume > 1e6)]
                        if len(vm):
                            L.flag_df("extreme_volume_change", ds, d, rp, vm, ["symbol", "series"], "volume_p,volume",
                                      "volume >50x previous session and >1M shares")
                    prev["cm"] = df[["symbol", "series", "close", "volume"]].drop_duplicates(["symbol", "series"])
                    if "cm" in pqs:
                        pf, m_, _ = pqs["cm"]
                        n = norm_for_parquet("cm", df)
                        pq_compare(L, "cm", d, rp, n, pf, m_, ["symbol", "series", "isin", "open", "high", "low",
                                                              "close", "last", "prev_close", "volume", "value_rs"])
                        pq_seen["cm"].add(d)
                elif ds == "fo_bhav":
                    longer, nl = count_bad_lines(text)
                    if longer:
                        L.issue("malformed_lines", ds, d, rp, longer, "lines hold more fields than the header "
                                "(two rows joined); split them back")
                        import audit
                        rdf, _ = audit.repair_csv(body)
                        text = rdf.to_csv(index=False)
                    df, cd, ex = check_fo(L, d, rp, text, idx_close)
                    st["rows"], st["exact_dup_rows"] = len(df), ex
                    st["content_hash_no_date"] = frame_hash(df, ["instrument", "symbol", "expiry", "strike",
                                                                 "option_type", "close", "oi", "contracts"])
                    fo_syms_by_day[d] = set(df.symbol.dropna())
                    if lots is not None:
                        lot_check(L, d, rp, df, lots)
                    if "fo" in pqs and "derived" not in rp:
                        pf, m_, _ = pqs["fo"]
                        n = norm_for_parquet("fo", df.assign(date=pd.Timestamp(d).date()))
                        pq_compare(L, "fo", d, rp, n, pf, m_, ["instrument", "symbol", "expiry", "strike",
                                                              "option_type", "open", "high", "low", "close", "settle",
                                                              "contracts", "oi", "chg_oi"])
                        pq_seen["fo"].add(d)
                    # chain files saved in data/ vs this bhavcopy
                    if o == "data":
                        chain_check(L, d, p, df, local)
                elif ds == "delivery":
                    df, cd, ex = check_delivery(L, d, rp, text, cm_df)
                    st["rows"], st["exact_dup_rows"] = len(df), ex
                    st["content_hash_no_date"] = frame_hash(df, ["symbol", "series", "traded_qty", "deliverable_qty"])
                    if "delivery" in pqs:
                        pf, m_, _ = pqs["delivery"]
                        n = norm_for_parquet("delivery", df)
                        pq_compare(L, "delivery", d, rp, n, pf, m_, ["symbol", "series", "traded_qty",
                                                                    "deliverable_qty", "deliverable_pct"])
                        pq_seen["delivery"].add(d)
                elif ds in ("participant_oi", "participant_vol"):
                    kind_ = ds.split("_")[1]
                    df, cd = check_participant(L, d, rp, text, kind_)
                    st["rows"] = len(df)
                    st["content_hash_no_date"] = frame_hash(df, ["client_type"] + PCOLS)
                    if "participant" in pqs:
                        pf, m_, _ = pqs["participant"]
                        rg = m_.get(d)
                        if rg:
                            pp = pd.concat([pf.read_row_group(i).to_pandas() for i in rg])
                            pp = pp[(pp.date.astype(str) == d) & (pp.kind == kind_)]
                            a = df.set_index("client_type")[PCOLS].sort_index()
                            b = pp.set_index("client_type")[PCOLS].sort_index()
                            if set(a.index) != set(b.index) or not np.allclose(
                                    a.reindex(b.index).fillna(-1).values, b.fillna(-1).values):
                                L.issue("parquet_rows_differ", "participant", d, rp, len(a), f"{kind_} raw vs parquet differ")
                        else:
                            L.issue("parquet_day_missing", "participant", d, rp, len(df), f"{kind_} not in Parquet")
                        pq_seen["participant"].add(d)
                elif ds == "indices":
                    closes, cd = check_indices(L, d, rp, text, hist)
                    st["rows"] = len(closes)
                elif ds == "fo_ban":
                    lines = [l for l in text.splitlines() if l.strip()]
                    cd = {text_date(lines[0])} - {None} if lines else None
                    syms = [l.split(",")[1].strip() for l in lines[1:] if len(l.split(",")) > 1 and
                            l.split(",")[0].strip().isdigit()]
                    st["rows"] = len(syms)
                    prev.setdefault("ban", []).append((d, rp, syms))
                elif ds in ("lot_sizes", "fo_lots", "bulk_deals", "block_deals", "index_option_chain"):
                    x = pd.read_csv(io.StringIO(text), dtype=str)
                    st["rows"], cd = len(x), None
                    if ds == "lot_sizes":
                        prev["lot_sizes"] = x
                else:
                    cd = None
                if cd is not None:
                    check_content_date(L, ds, d, rp, cd, st, text)
                if st["rows"] == 0 and ds not in ("fo_ban", "block_deals", "bulk_deals"):
                    L.issue("empty_file", ds, d, rp, 1, "file opens but holds no data rows")
            except Exception as e:
                st["error"] = f"{type(e).__name__}: {e}"[:200]
                L.issue("unparseable", ds, d, rp, 1, st["error"])
    # fo_ban symbols must be F&O symbols that day or the session before
    fdays = sorted(fo_syms_by_day)
    for (d, rp, syms) in prev.get("ban", []):
        before = [x for x in fdays if x <= d][-2:]
        ok = set().union(*[fo_syms_by_day[x] for x in before]) if before else set()
        bad = [s_ for s_ in syms if ok and s_ not in ok]
        for s_ in bad:
            L.flag("fo_ban_symbol_not_in_fo", "fo_ban", d, rp, s_, "symbol", s_, "not in F&O bhavcopy that day or the day before")
        if bad:
            L.issue("fo_ban_symbol_not_in_fo", "fo_ban", d, rp, len(bad), "banned symbol not in that day's F&O bhavcopy",
                    ", ".join(bad[:5]))
    # Parquet days with no raw file
    for fam, (pf, m_, f) in pqs.items():
        for d in m_:
            if d[:4] == str(y) and d not in pq_seen[fam] and not (fam == "fo" and d in web_days(local, y)):
                L.issue("parquet_day_without_raw", fam, d, f, 0, "Parquet has rows for a day with no raw file read")
        sch = str(pf.schema_arrow)
        stats.append({"path": f, "dataset": f"{fam}_unified", "date": "", "origin": "parquet",
                      "bytes_stored": os.path.getsize(f"{local}/{f}"), "rows": pf.metadata.num_rows,
                      "columns": pf.metadata.num_columns, "layout_id": hashlib.md5(sch.encode()).hexdigest()[:8],
                      "readable": True, "inner_kind": "parquet",
                      "error": "|".join(f"{n}:{t}" for n, t in zip(pf.schema_arrow.names, map(str, pf.schema_arrow.types)))})
    # history_raw originals for this year
    raw_rows = []
    for p in glob.glob(f"{local}/history_raw/history/{y}/*/*"):
        cur = p.replace(f"{local}/history_raw/", f"{local}/")
        r = verify_raw_vs_clean(p, cur)
        r["original"], r["current"] = rel(local, p), rel(local, cur)
        raw_rows.append(r)
        if r["status"] != "ok":
            L.issue("raw_vs_cleaned_unexplained" if os.path.exists(cur) else "raw_original_missing", "fo_bhav", "",
                    r["current"], 1, r["status"])
    out = f"{OUT}/parts/{y}"
    os.makedirs(out, exist_ok=True)
    write_csv(f"{out}/issues.csv", L.issues, ISSUE_COLS)
    write_csv(f"{out}/flagged.csv", L.flags, FLAG_COLS)
    pd.DataFrame(stats).to_csv(f"{out}/file_stats.csv", index=False)
    pd.DataFrame(status_rows).to_csv(f"{out}/status.csv", index=False)
    pd.DataFrame(raw_rows).to_csv(f"{out}/history_raw_check.csv", index=False)
    pd.DataFrame(prev.get("ban", []), columns=["date", "path", "symbols"]).assign(
        symbols=lambda x: x.symbols.map("|".join)).to_csv(f"{out}/fo_ban.csv", index=False)
    import shutil
    shutil.rmtree(local, ignore_errors=True)
    print(f"{y}: {len(stats)} files, {sum(int(s['rows'] or 0) for s in stats if s.get('origin') != 'parquet')} "
          f"records, {len(L.issues)} issue rows")


def web_days(local, y):
    return {f"{os.path.basename(p)[-12:-8]}-{os.path.basename(p)[-8:-6]}-{os.path.basename(p)[-6:-4]}"
            for p in glob.glob(f"{local}/derived/fo_nse_web_{y}*.csv")}


def rel(local, p):
    return os.path.relpath(p, local)


def check_content_date(L, ds, d, rp, cd, st, text=None):
    cd = {x for x in cd if x} if cd else set()
    st["content_date"] = "|".join(sorted(cd))
    if not cd:
        st["name_date_ok"] = ""
        # shape of the first line (digits -> 9) shows whether the format has a date at all
        shape = re.sub(r"\d", "9", (text or "").lstrip().split("\n", 1)[0])[:160] if text else ""
        L.issue("content_date_missing", ds, d, rp, 1, "no date found inside the file", f"first line: {shape}")
    elif d in cd and len(cd) == 1:
        st["name_date_ok"] = True
    else:
        st["name_date_ok"] = False
        L.issue("content_date_mismatch", ds, d, rp, 1, f"file name says {d}, content says {sorted(cd)}")


def lot_check(L, d, rp, df, lots):
    f = df[df.symbol.notna() & df.expiry.notna()].copy()
    f["fo"] = np.where(f.instrument.astype(str).str.startswith("FUT"), "FUT", "OPT")
    f["k"] = list(zip([d] * len(f), f.symbol, f.expiry.astype(str), f.fo))
    ref = f.k.map(lots)
    if f.lot_size.notna().any():      # UDiFF: NSE publishes the lot
        m = f[ref.notna() & f.lot_size.notna() & (ref != f.lot_size)]
        L.flag_df("lot_mismatch_reference", "fo_bhav", d, rp, m.assign(ref_lot=ref[m.index]),
                  ["instrument", "symbol", "expiry", "strike", "option_type"], "lot_size,ref_lot",
                  "bhavcopy NewBrdLotQty vs reference/lot_sizes")
    else:                              # old format: OI must be a whole number of lots
        g = f[ref.notna() & (f.oi > 0)]
        r = ref[g.index]
        bad = g[(g.oi % r) != 0]
        if len(bad):
            L.flag_df("oi_not_multiple_of_lot", "fo_bhav", d, rp, bad.assign(ref_lot=r[bad.index]),
                      ["instrument", "symbol", "expiry", "strike", "option_type"], "oi,ref_lot",
                      "open interest is not a whole number of the reference lot")


def chain_check(L, d, fo_path, fo, local):
    base = os.path.dirname(fo_path)
    p = os.path.join(base, "index_option_chain.csv.gz")
    if not os.path.exists(p):
        return
    ch = pd.read_csv(p)
    o = fo[fo.instrument.astype(str).eq("OPTIDX")].copy()
    o["expiry"] = o.expiry.astype(str)
    bad, tot = 0, 0
    ex = []
    for side in ("CE", "PE"):
        s = o[o.option_type == side][["symbol", "expiry", "strike", "close", "settle", "oi", "contracts"]]
        c = ch[["symbol", "expiry", "strike", f"{side.lower()}_close", f"{side.lower()}_settle", f"{side.lower()}_oi",
                f"{side.lower()}_volume"]].copy()
        c.columns = ["symbol", "expiry", "strike", "close_c", "settle_c", "oi_c", "vol_c"]
        c["expiry"] = c.expiry.astype(str)
        m = c.merge(s, on=["symbol", "expiry", "strike"], how="left")
        m = m[m.close_c.notna()]
        tot += len(m)
        diff = m[m.close.isna() | ((m.close - m.close_c).abs() > 0.01) | ((m.oi - m.oi_c).abs() > 0.5) |
                 ((m.settle - m.settle_c).abs() > 0.01)]
        bad += len(diff)
        if len(diff) and len(ex) < 3:
            r = diff.iloc[0]
            ex.append(f"{side} {r.symbol} {r.expiry} {r.strike}: chain {r.close_c} vs bhav {r.close}")
    if bad:
        L.issue("chain_file_vs_fo_bhav", "index_option_chain", d, rel(local, p), bad, f"{bad} of {tot} chain values differ from fo_bhav",
            "; ".join(ex))


def lines_of(path):
    b, note, inner, members, err = open_raw(path)
    if b is None:
        return None
    return [l.rstrip(",").strip() for l in b.decode("latin-1").splitlines() if l.strip()]


def verify_raw_vs_clean(orig, cur):
    """The cleaned file must be the original minus repeated lines (and with joined lines split)."""
    a = lines_of(orig)
    if a is None:
        return {"status": "original unreadable"}
    if not os.path.exists(cur):
        return {"status": "current file missing", "orig_rows": len(a) - 1}
    b = lines_of(cur)
    if b is None:
        return {"status": "current unreadable", "orig_rows": len(a) - 1}
    n = len(a[0].split(","))
    pieces = []
    for ln in a[1:]:
        f = ln.split(",")
        if len(f) > n:
            w = n - 1 if a[0].split(",")[-1].strip() == "" else n
            for i in range(0, len(f), w):
                part = f[i:i + w]
                if any(x.strip() for x in part):
                    pieces.append(",".join(part).rstrip(",").strip())
        else:
            pieces.append(ln)
    ca, cb = Counter(pieces), Counter(b[1:])
    extra = sum((cb - ca).values())             # lines in cleaned file not in original: must be 0
    removed = sum((ca - cb).values())
    repeats = sum(v - 1 for v in ca.values() if v > 1)
    status = "ok" if extra == 0 and removed == repeats and set(ca) == set(cb) else \
        f"unexplained: {extra} new lines, {removed} removed vs {repeats} repeats, {len(set(ca) ^ set(cb))} distinct differ"
    return {"status": status, "orig_rows": len(a) - 1, "clean_rows": len(b) - 1, "repeats_removed": removed,
            "new_lines": extra}


# ---------------------------------------------------------------- global job
def global_job():
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    api = HfApi(token=TOKEN)
    L = Log()
    out = f"{OUT}/global"
    os.makedirs(out, exist_ok=True)
    tree = [f for f in api.list_repo_tree(RID, repo_type="dataset", recursive=True, expand=True) if hasattr(f, "size")]
    rows = []
    for f in tree:
        rows.append({"path": f.path, "size": f.size, "sha": (f.lfs.sha256 if getattr(f, "lfs", None) else None) or f.blob_id,
                     "lfs": bool(getattr(f, "lfs", None))})
    pd.DataFrame(rows).to_csv(f"{out}/tree.csv", index=False)
    local = snapshot_download(RID, repo_type="dataset", token=TOKEN, local_dir="/tmp/g", allow_patterns=[
        "index_history/*.csv", "dedupe/*", "audit/*", "schema/files.csv", "reference/lot_sizes.csv",
        "moneycontrol/*", "data/*/*/*/fo_lots.csv", "data/*/*/*/lot_sizes.csv", "*/*.json", "cm_unified/*.json",
        "fo_unified/coverage.csv", "README.md"])
    # index history
    vix = {}
    for f in sorted(glob.glob(f"{local}/index_history/*.csv")):
        nm = os.path.basename(f)[:-4]
        if nm == "summary":
            continue
        df = pd.read_csv(f)
        path = f"index_history/{nm}.csv"
        dup = df[df.date.duplicated(keep=False)]
        if len(dup):
            same = df.duplicated().sum()
            L.flag_df("index_duplicate_dates", nm, "", path, dup, ["date"], "close",
                      f"{same} exact repeats, {len(dup) // 2 - same if len(dup) // 2 > same else 0} differing")
        for c in ("open", "high", "low", "close"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        L.flag_df("index_bad_close", nm, "", path, df[~(df.close > 0)], ["date"], "close")
        bad_d = df[pd.to_datetime(df.date, errors="coerce").isna()]
        L.flag_df("null_key_field", nm, "", path, bad_d, ["date"], "date")
        p = df[(df[["open", "high", "low", "close"]] > 0).all(axis=1)]
        bad = p[(p.low > p[["open", "close"]].min(axis=1) + 0.011) | (p.high < p[["open", "close"]].max(axis=1) - 0.011)]
        L.flag_df("index_ohlc_inconsistent", nm, "", path, bad, ["date"], "open,high,low,close")
        s = df.sort_values("date").close
        ch = (s / s.shift() - 1).abs()
        big = df.loc[ch[ch > (0.35 if "VIX" in nm else 0.15)].index]
        L.flag_df("extreme_price_change", nm, "", path, big, ["date"], "close", "daily index move >15% (VIX >35%)")
        if nm.startswith("INDIA_VIX"):
            vix[nm] = df.set_index("date").close
    if len(vix) == 2:
        a, b = vix["INDIA_VIX"], vix["INDIA_VIX_kite"]
        j = pd.concat([a.rename("nse"), b.rename("kite")], axis=1).dropna()
        j = j[~j.index.duplicated()]
        d = j[(j.nse / j.kite - 1).abs() > 0.01]
        L.flag_df("vix_sources_disagree", "india_vix", "", "index_history/INDIA_VIX.csv", d.reset_index().rename(
            columns={"index": "date"}), ["date"], "nse,kite", "INDIA_VIX (NSE) vs INDIA_VIX_kite close >1% apart")
    # lot sizes: NSE's own fo_lots snapshot vs the bhavcopy lots of that day (data/*/lot_sizes.csv)
    lot_rows = []
    for f in sorted(glob.glob(f"{local}/data/*/*/*/fo_lots.csv")):
        d = "-".join(f.split("/")[-4:-1])
        fl = pd.read_csv(f, dtype=str)
        fl.columns = [c.strip() for c in fl.columns]
        ls = f.replace("fo_lots.csv", "lot_sizes.csv")
        if not os.path.exists(ls):
            continue
        b = pd.read_csv(ls)
        b["mon"] = pd.to_datetime(b.expiry).dt.strftime("%b-%y").str.upper()
        b = b.groupby(["symbol", "mon"]).lot.agg(lambda s: s.mode().iloc[0]).reset_index()
        long = fl.melt(id_vars=[c for c in fl.columns if c in ("UNDERLYING", "SYMBOL")], var_name="mon", value_name="nse_lot")
        long["symbol"] = long.SYMBOL.str.strip()
        long["nse_lot"] = pd.to_numeric(long.nse_lot.str.strip(), errors="coerce")
        m = long.merge(b, on=["symbol", "mon"])
        bad = m[m.nse_lot.notna() & (m.nse_lot != m.lot)]
        lot_rows.append({"date": d, "compared": len(m), "mismatch": len(bad)})
        L.flag_df("lot_mismatch_reference", "fo_lots", d, f"data/{d.replace('-', '/')}/fo_lots.csv", bad,
                  ["symbol", "mon"], "nse_lot,lot", "NSE fo_mktlots vs bhavcopy NewBrdLotQty")
        if not len(bad):
            print(f"lots {d}: {len(m)} symbol-months agree with NSE fo_mktlots")
    pd.DataFrame(lot_rows).to_csv(f"{out}/lots_vs_nse.csv", index=False)
    # dedupe log: verify every applied change
    ch_rows = []
    cp = f"{local}/dedupe/CHANGES.csv"
    if os.path.exists(cp):
        ch = pd.read_csv(cp, dtype=str).fillna("")
        commits = list(api.list_repo_commits(RID, repo_type="dataset"))
        parents = [commits[i + 1].commit_id for i, c in enumerate(commits)
                   if c.title.startswith("Clean ") and i + 1 < len(commits)]
        allpaths = {f.path for f in tree}
        for r in ch.to_dict("records"):
            rec = dict(r)
            note = r.get("original_kept_at_or_note", "")
            if note.startswith("history_raw/"):
                rec["original_present"] = note in allpaths
                rec["verify"] = "see history_raw_check (year jobs)"
                if not rec["original_present"]:
                    L.issue("raw_original_missing", r["dataset"], r["date"], r["path"], 1, f"{note} not in dataset")
            elif note.startswith("deleted"):
                rec["original_present"] = r["path"] in allpaths
                old = None
                for rev in parents:
                    try:
                        old = hf_hub_download(RID, r["path"], repo_type="dataset", token=TOKEN, revision=rev)
                        rec["recoverable_at_revision"] = rev
                        break
                    except Exception:
                        continue
                if old is None:
                    rec["verify"] = "not recoverable from dataset history"
                    L.issue("deleted_original_not_recoverable", r["dataset"], r["date"], r["path"], 1, rec["verify"])
                else:
                    keep = re.search(r"data/\d{4}/\d{2}/\d{2}/", note)
                    stem = os.path.basename(r["path"]).split(".")[0].rsplit("_", 1)[0]
                    cands = [x for x in allpaths if keep and x.startswith(keep.group(0)) and
                             os.path.basename(x).split(".")[0] == stem]
                    if cands:
                        new = hf_hub_download(RID, cands[0], repo_type="dataset", token=TOKEN)
                        a, b = lines_of(old), lines_of(new)
                        same = a is not None and b is not None and Counter(a[1:]) == Counter(b[1:])
                        rec["kept_copy"] = cands[0]
                        rec["verify"] = "deleted copy identical (row for row) to kept data/ copy" if same else \
                            f"deleted copy differs from {cands[0]} ({len(a or []) - 1} vs {len(b or []) - 1} rows)"
                        if not same:
                            L.issue("deleted_copy_differs", stem, r["date"], r["path"], 1, rec["verify"])
                    else:
                        rec["verify"] = "kept data/ copy not found"
                        L.issue("deleted_original_not_recoverable", stem, r["date"], r["path"], 1, rec["verify"])
            miss = [c for c in ("rows_before", "rows_after") if not r.get(c)] if note.startswith("history_raw/") else []
            if miss or not note:
                L.issue("change_log_incomplete", r["dataset"], r["date"], r["path"], 1,
                        "change logged without " + ", ".join(miss or ["note"]) +
                        "; no per-record original/corrected values")
            ch_rows.append(rec)
    pd.DataFrame(ch_rows).to_csv(f"{out}/dedupe_changes_verified.csv", index=False)
    # unified build stats (json)
    js = []
    for f in sorted(glob.glob(f"{local}/*_unified/*.json")):
        try:
            j = json.load(open(f))
            js.append({"file": rel(local, f), **{k: (json.dumps(v) if isinstance(v, (dict, list)) else v)
                                                   for k, v in j.items()}})
        except Exception:
            pass
    pd.DataFrame(js).to_csv(f"{out}/unified_json.csv", index=False)
    write_csv(f"{out}/issues.csv", L.issues, ISSUE_COLS)
    write_csv(f"{out}/flagged.csv", L.flags, FLAG_COLS)
    for f in ("dedupe/CHANGES.csv", "dedupe/scan.csv", "schema/files.csv", "audit/file_stats.csv", "index_history/NIFTY_50.csv",
              "fo_unified/coverage.csv"):
        if os.path.exists(f"{local}/{f}"):
            os.makedirs(os.path.dirname(f"{out}/prev/{f}"), exist_ok=True)
            os.system(f"cp '{local}/{f}' '{out}/prev/{f}'")
    print(f"global: {len(tree)} files in repo, {len(L.issues)} issue rows")



EXPECTED_NOTES = {
    "series_NA_read_as_missing": "NSE series code 'NA' (debt) is read as missing by pandas; raw file is fine. cm_unified "
                                 "stores these rows with an empty series: fix unified.py (keep_default_na=False) and rebuild",
    "fo_close_outside_range": "F&O CLOSE is NSE's last-half-hour weighted price (or a theoretical price when thinly traded), "
                              "so it can fall outside the day's high-low; open/high/low are consistent",
    "expected_nse_quirk": "",
    "expiry_extended_closure": "market was closed on the expiry day (2005-07-28 Mumbai floods, 2008-11-27 Mumbai attacks); "
                               "NSE moved expiry to the next session and kept the original expiry date on the contracts",
    "index_rounding_only": "INDIA VIX close differs by 0.01 between ind_close_all and index_history (rounding)",
}


def reclassify(iss, flg, fs):
    """Turn known NSE conventions and audit-side parsing artefacts into their own checks (counts kept)."""
    def setc(mask, check, detail=None):
        q, sev, act = CHECKS[check]
        iss.loc[mask, ["check", "question", "severity", "proposed_action"]] = [check, q, sev, act]
        iss.loc[mask, "detail"] = detail or EXPECTED_NOTES.get(check, "")
    na_files = set(flg[(flg.check == "null_key_field") & (flg.dataset == "cm_bhav") &
                       flg.record_key.astype(str).str.endswith("|<NA>")].path)
    m = iss.check.isin(["null_key_field", "invalid_series"]) & (iss.dataset == "cm_bhav") & iss.path.isin(na_files)
    iss.drop(iss[m & (iss.check == "invalid_series")].index, inplace=True)
    m = (iss.check == "null_key_field") & (iss.dataset == "cm_bhav") & iss.path.isin(na_files)
    setc(m, "series_NA_read_as_missing")
    setc((iss.check == "ohlc_inconsistent") & (iss.dataset == "fo_bhav"), "fo_close_outside_range")
    undint = set(flg[(flg.check == "invalid_instrument") & flg.value.astype(str).str.contains("UNDINT")].path)
    setc((iss.check == "invalid_instrument") & iss.path.isin(undint), "expected_nse_quirk",
         "UNDINT rows: underlyings of NSE interest-rate futures (2003-2009), not equity contracts")
    ff = set(flg[(flg.check == "invalid_option_type") & flg.value.astype(str).str.endswith("=FF")].path)
    setc((iss.check == "invalid_option_type") & iss.path.isin(ff), "expected_nse_quirk",
         "futures carry option type FF instead of XX in the OPTIONTYPE-spelled files (2003-2008)")
    closed = {"2005-07-29", "2008-11-28"}
    setc((iss.check == "expiry_before_trade_date") & iss.date.isin(closed), "expiry_extended_closure")
    setc((iss.check == "index_bad_close") & (iss.dataset == "indices") &
         iss.example.astype(str).str.contains("Dividend|Futures TR|Dividend Points", regex=True), "expected_nse_quirk",
         "dividend-points / futures-TR indices restart at 0 at the start of the financial year")
    vixonly = set(flg[(flg.check == "index_file_vs_history")].groupby("path").record_key.agg(
        lambda x: set(x) == {"INDIA_VIX"}).loc[lambda s: s].index)
    setc((iss.check == "index_file_vs_history") & iss.path.isin(vixonly), "index_rounding_only")
    m = (iss.check == "unparseable") & iss.detail.astype(str).str.contains("TypeError|boolean value of NA")
    setc(m, "audit_could_not_check", "the audit's participant parser failed on this file's title-in-header layout; "
         "not checked (file itself opens)")
    m = (iss.check == "unparseable") & (iss.dataset == "fii_stats") & iss.path.isin(
        set(iss[iss.check == "wrong_container"].path))
    iss.drop(iss[m].index, inplace=True)
    iss.loc[(iss.check == "wrong_container") & (iss.dataset == "fii_stats"), "detail"] = \
        "the .xls.gz holds an .xlsx workbook (ZIP), not an old .xls; readable with openpyxl"
    m = (iss.check == "empty_file") & (iss.dataset == "delivery") & iss.path.str.endswith(".dat.gz")
    iss.loc[m, "detail"] = ("headerless MTO layout (2002-01-01..02-11): neither this audit nor unified.py parses a "
                            "record from it, so delivery_unified has no rows for these days")
    iss.loc[m, ["severity", "proposed_action"]] = ["medium", "investigate"]
    hdr = set(flg[(flg.check == "invalid_instrument") & flg.value.astype(str).isin(
        ["INSTRUMENT=INSTRUMENT", "INSTRUMENT=*Updated"])].path)
    setc((iss.check == "invalid_instrument") & iss.path.isin(hdr), "expected_nse_quirk",
         "non-data line inside the file: the header repeated mid-file, or NSE's '*Updated' footer; readers skip it")
    setc((iss.check == "null_price") & iss.path.astype(str).str.endswith("participant_oi_20130822.csv.gz"),
         "audit_could_not_check", "title-in-header layout; the audit's parser read no values from this file")
    iss.loc[iss.check == "participant_sum_mismatch", ["severity", "proposed_action"]] = ["medium", "investigate"]
    iss.loc[iss.check == "participant_sum_mismatch", "detail"] = \
        iss.loc[iss.check == "participant_sum_mismatch", "detail"].astype(str) + " (NSE's own figures; off by 1-2 contracts)"
    diffdup = set(flg[(flg.check == "index_duplicate_dates") & (flg.dataset == "indices")].groupby("path").value.nunique()
                  .loc[lambda x: x > 1].index)
    m = (iss.check == "index_duplicate_dates") & iss.path.isin(diffdup)
    iss.loc[m, ["severity", "proposed_action", "detail"]] = ["high", "quarantine",
                                                             "same index listed twice with different closes"]
    m = (iss.check == "index_ohlc_inconsistent") & iss.path.astype(str).str.startswith("index_history/")
    iss.loc[m, ["severity", "proposed_action"]] = ["high", "quarantine"]
    iss.loc[m & iss.path.str.contains("NIFTY_IT"), "detail"] = \
        "close is about one tenth of open/high/low (a digit lost) on 2003-2004 rows of index_history/NIFTY_IT.csv"
    m = (iss.check == "invalid_symbol") & (iss.dataset == "cm_bhav")
    iss.loc[m, ["severity", "proposed_action", "detail"]] = ["low", "investigate",
                                                             "symbol contains '+' (NSE's own 2000-era symbol)"]
    rows = dict(zip(fs.path, pd.to_numeric(fs.rows, errors="coerce")))
    m = (iss.check == "delivery_qty_vs_cm") & (pd.to_numeric(iss.records_affected, errors="coerce") / iss.path.map(rows).fillna(1e9) > 0.3)
    setc(m, "delivery_file_wrong_day_suspected", "most rows' traded quantity disagrees with that day's bhavcopy "
         "volume: the delivery file probably belongs to another session")
    m = (iss.check == "cm_without_fo") & iss.detail.astype(str).str.contains("NO_FILE")
    iss.loc[m, ["severity", "proposed_action", "detail"]] = ["info", "expected", "NSE has no F&O bhavcopy (404) for this day"]
    return iss

# ---------------------------------------------------------------- combine
START = {"cm_bhav": "2000-01-03", "fo_bhav": "2000-06-12", "delivery": "2002-01-01", "participant_oi": "2012-01-02",
         "participant_vol": "2012-01-02", "indices": "2000-01-03", "fo_ban": "2008-01-01", "fii_stats": "2008-01-01"}


def combine():
    parts = sorted(glob.glob(f"{OUT}/parts/*"))
    years = [int(os.path.basename(p)) for p in parts]
    def cat(name):
        fr = [pd.read_csv(f"{p}/{name}", dtype=str) for p in parts
              if os.path.exists(f"{p}/{name}") and os.path.getsize(f"{p}/{name}") > 2]
        return pd.concat(fr, ignore_index=True) if fr else pd.DataFrame(columns=["status", "current"])
    G = f"{OUT}/global"
    iss = pd.concat([cat("issues.csv"), pd.read_csv(f"{G}/issues.csv", dtype=str)], ignore_index=True)
    flg = pd.concat([cat("flagged.csv"), pd.read_csv(f"{G}/flagged.csv", dtype=str)], ignore_index=True)
    fs = cat("file_stats.csv")
    st = cat("status.csv")
    rawchk = cat("history_raw_check.csv")
    L = Log()
    iss = reclassify(iss, flg, fs)
    raw = fs[fs.origin != "parquet"].copy()
    raw["rows_n"] = pd.to_numeric(raw.rows, errors="coerce").fillna(0)
    ok = raw[raw.readable.astype(str) == "True"]
    have = set(zip(ok.date, ok.dataset))
    # trading calendar = equity bhavcopy days plus NIFTY 50 index days
    nifty = pd.read_csv(f"{G}/prev/index_history/NIFTY_50.csv", dtype=str)
    ylo, yhi = str(min(years)), str(max(years))
    nifty_days = {d for d in nifty.date if d >= "2000-01-03" and ylo <= d[:4] <= yhi}
    cm_days = {d for d, ds in have if ds == "cm_bhav"}
    cal = sorted(cm_days | nifty_days)
    stat = {}
    for r in st.itertuples():
        if r.dataset != "_holiday":
            if r.status == "OK" or (r.date, r.dataset) not in stat:
                stat[(r.date, r.dataset)] = r.status
    gaps = []
    for ds, start in START.items():
        for d in cal:
            if d < start or (d, ds) in have:
                continue
            s = stat.get((d, ds), "NOT_REQUESTED")
            if s == "NO_FILE":
                gt = "never_published"   # NSE answered 404 when collected
            elif s == "OK":
                gt = "file_missing_or_unreadable"
            else:
                gt = "missing_fetchable"
            note = ""
            if ds == "fii_stats" and d < "2014-12-01":
                note = "NSE archive starts 2014-12-01 for this file"
            if ds == "indices" and d in nifty_days:
                note = "closes available in index_history/"
            gaps.append({"dataset": ds, "date": d, "year": d[:4], "recorded_status": s, "gap_type": gt, "note": note})
    g = pd.DataFrame(gaps, columns=["dataset", "date", "year", "recorded_status", "gap_type", "note"])
    # coverage by year for the core datasets
    cov = []
    for y in sorted({d[:4] for d in cal}):
        cy = [d for d in cal if d[:4] == y]
        row = {"year": y, "sessions": len(cy)}
        for ds in ("cm_bhav", "fo_bhav", "delivery", "indices", "participant_oi", "participant_vol", "fo_ban", "fii_stats"):
            exp = [d for d in cy if d >= START[ds]]
            got = sum(1 for d in exp if (d, ds) in have)
            row[f"{ds}_expected"], row[f"{ds}_present"] = len(exp), got
            nev = int(((g.dataset == ds) & (g.year == y) & (g.gap_type == "never_published")).sum())
            row[f"{ds}_missing"], row[f"{ds}_never_published"] = len(exp) - got, nev
            row[f"{ds}_complete"] = "yes" if got == len(exp) else ("yes*" if got + nev == len(exp) else "no")
        cov.append(row)
    cov = pd.DataFrame(cov)
    # CM vs FO dates
    fo_days = {d for d, ds in have if ds == "fo_bhav"}
    for d in sorted(cm_days - fo_days):
        if d >= START["fo_bhav"]:
            L.issue("cm_without_fo", "cm_bhav|fo_bhav", d, "", 1, f"F&O status {stat.get((d, 'fo_bhav'), 'none')}")
    for d in sorted(fo_days - cm_days):
        L.issue("fo_without_cm", "cm_bhav|fo_bhav", d, "", 1, "")
    for d in sorted(nifty_days - cm_days):
        L.issue("manifest_ok_file_missing", "cm_bhav", d, "", 1, "NIFTY 50 has a close that day but no equity bhavcopy is stored")
    for d in sorted(cm_days - nifty_days):
        L.issue("index_day_missing", "index_history/NIFTY_50", d, "index_history/NIFTY_50.csv", 1,
                "equity bhavcopy exists but NIFTY 50 history has no value (special session or missing index row)")
    # identical raw content under two dates; stale repeats of the previous session
    for ds, sub in ok[ok.md5_raw.notna()].groupby("dataset"):
        for h, grp in sub.groupby("md5_raw"):
            if grp.date.nunique() > 1 and ds not in ("fo_ban", "lot_sizes"):
                ds_ = sorted(grp.date)
                L.issue("identical_file_other_day", ds, ds_[1], " & ".join(grp.path), int(grp.rows_n.max()),
                        f"byte-identical content saved for {ds_}")
        s2 = sub[sub.content_hash_no_date.notna() & (sub.content_hash_no_date != "")].sort_values("date")
        prevh = s2.content_hash_no_date.shift()
        rep = s2[(s2.content_hash_no_date == prevh) & (s2.md5_raw != s2.md5_raw.shift())]
        for r in rep.itertuples():
            if ds in ("participant_oi", "participant_vol", "cm_bhav", "fo_bhav", "delivery"):
                L.issue("stale_repeat_of_prev_day", ds, r.date, r.path, int(r.rows_n),
                        "every record identical to the previous session (only the date differs)")
    # truncation
    for ds in ("cm_bhav", "fo_bhav", "delivery"):
        s = ok[ok.dataset == ds].sort_values("date").copy()
        s["med"] = s.rows_n.rolling(21, center=True, min_periods=5).median()
        for r in s[s.rows_n < 0.5 * s.med].itertuples():
            L.issue("row_count_low", ds, r.date, r.path, int(r.rows_n), f"{int(r.rows_n)} rows vs ~{int(r.med)} normally")
    # layouts: rare layouts inside a dataset
    lay = []
    for ds, sub in ok[ok.layout_id.notna() & (ok.layout_id != "")].groupby("dataset"):
        for lid, grp in sub.groupby("layout_id"):
            lay.append({"dataset": ds, "layout_id": lid, "files": len(grp), "first": grp.date.min(), "last": grp.date.max(),
                        "columns": grp["columns"].iloc[0], "example": grp.path.iloc[0]})
            if len(grp) <= 5 and len(sub) > 50:
                for r in grp.itertuples():
                    L.issue("header_layout_unexpected", ds, r.date, r.path, 1,
                            f"layout {lid} used by only {len(grp)} of {len(sub)} files")
    pqf = fs[fs.origin == "parquet"].copy()
    for fam, sub in pqf.groupby("dataset"):
        common = sub.error.mode().iloc[0]
        for r in sub[sub.error != common].itertuples():
            L.issue("parquet_schema_differs", fam, "", r.path, 1, f"schema {r.error[:200]} vs usual {common[:200]}")
        for r in sub.itertuples():
            lay.append({"dataset": fam, "layout_id": r.layout_id, "files": 1, "first": "", "last": "",
                        "columns": r.error, "example": r.path})
    lay = pd.DataFrame(lay)
    iss = pd.concat([iss, pd.DataFrame(L.issues, columns=ISSUE_COLS)], ignore_index=True)
    iss["records_affected"] = pd.to_numeric(iss.records_affected, errors="coerce").fillna(0).astype(int)
    sev_order = {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}
    iss = iss.assign(_s=iss.severity.map(sev_order)).sort_values(["_s", "check", "dataset", "date"]).drop(columns="_s")
    iss.insert(0, "issue_id", [f"I{i:06d}" for i in range(1, len(iss) + 1)])
    # ------------------------------------------------ outputs
    F = f"{OUT}/final"
    for d in ("audit", "dedupe", "schema"):
        os.makedirs(f"{F}/{d}", exist_ok=True)
    iss.to_csv(f"{F}/audit/integrity_issues.csv", index=False)
    flg.to_csv(f"{F}/audit/flagged_records.csv", index=False)
    g.to_csv(f"{F}/audit/gaps.csv", index=False)
    cov.to_csv(f"{F}/audit/coverage_by_year.csv", index=False)
    keep = ["path", "dataset", "date", "origin", "bytes_stored", "container", "inner_name", "inner_kind", "bytes_raw",
            "rows", "columns", "layout_id", "content_date", "name_date_ok", "readable", "exact_dup_rows", "md5_raw", "error"]
    fs.reindex(columns=keep).sort_values(["dataset", "date", "path"]).to_csv(f"{F}/audit/file_stats.csv", index=False)
    lay.to_csv(f"{F}/audit/schema_layouts.csv", index=False)
    qsel = lambda qs: iss[iss.question.astype(str).str.split(",").map(lambda x: bool(set(x) & qs))]
    qsel({"22", "23", "24", "25", "26"}).to_csv(f"{F}/audit/cross_dataset_issues.csv", index=False)
    qsel({"6", "8", "9"}).to_csv(f"{F}/audit/schema_errors.csv", index=False)
    oh = flg[flg.check.isin(["ohlc_inconsistent", "index_ohlc_inconsistent"])].copy()
    oh["note"] = np.where(oh.dataset == "fo_bhav", "F&O close outside high-low: NSE close convention (expected)",
                          "real inconsistency: quarantine")
    oh.sort_values(["note", "dataset", "date"], ascending=[False, True, True]).to_csv(f"{F}/audit/invalid_ohlc.csv", index=False)
    dup = qsel({"4", "10", "11", "20"})
    dup.to_csv(f"{F}/audit/duplicates.csv", index=False)
    rawchk.to_csv(f"{F}/audit/history_raw_check.csv", index=False)
    # dedupe/scan.csv
    scan = []
    tree = pd.read_csv(f"{G}/tree.csv")
    t = tree[(tree["size"] > 200) & ~tree.path.str.startswith(("history_raw/", "audit/", "latest/", "dedupe/", "schema/"))]
    for h, grp in t.groupby("sha"):
        if len(grp) > 1:
            ps = sorted(grp.path)
            for p in ps[1:]:
                scan.append({"kind": "identical_content", "path": p, "detail": f"same bytes as {ps[0]}", "records": ""})
    for r in iss[iss.check.isin(["duplicate_file_same_day", "identical_file_other_day", "stale_repeat_of_prev_day",
                                 "exact_duplicate_rows", "duplicate_key_diff_values", "index_duplicate_dates"])].itertuples():
        scan.append({"kind": r.check, "path": r.path, "detail": f"{r.date} {r.detail}", "records": r.records_affected})
    pd.DataFrame(scan, columns=["kind", "path", "detail", "records"]).to_csv(f"{F}/dedupe/scan.csv", index=False)
    # dedupe/CHANGES.csv: earlier applied changes (verified) + proposed corrections
    chg = []
    ver = pd.read_csv(f"{G}/dedupe_changes_verified.csv", dtype=str).fillna("") if \
        os.path.getsize(f"{G}/dedupe_changes_verified.csv") > 2 else pd.DataFrame()
    rc = {r.current: r for r in rawchk.itertuples()} if len(rawchk) else {}
    for r in ver.to_dict("records"):
        note = r.get("original_kept_at_or_note", "")
        v = r.get("verify", "")
        if note.startswith("history_raw/") and r["path"] in rc:
            v = "original kept; cleaned = original minus repeats: " + str(rc[r["path"]].status)
        chg.append({"change_id": "", "status": "applied_earlier", "date": r["date"], "dataset": r["dataset"],
                    "path": r["path"], "record_key": "(whole file)", "field": "rows",
                    "original_value": r.get("rows_before", ""), "corrected_value": r.get("rows_after", ""),
                    "reason": ("dropped %s repeated rows, split %s joined lines" % (r.get("repeated_rows_dropped", ""),
                               r.get("joined_lines_split", ""))) if note.startswith("history_raw/") else note,
                    "source_file": r["path"], "original_kept_at": note if note.startswith("history_raw/") else
                    ("dataset revision " + r.get("recoverable_at_revision", "?")), "verification": v})
    sna = iss[iss.check == "series_NA_read_as_missing"]
    if len(sna):
        chg.append({"change_id": "", "status": "proposed", "date": f"{sna.date.min()}..{sna.date.max()}",
                    "dataset": "cm_unified (Parquet only)", "path": "cm_unified/cm_YYYY.parquet",
                    "record_key": f"{int(sna.records_affected.sum())} rows in {len(sna)} sessions", "field": "series",
                    "original_value": "(empty)", "corrected_value": "NA",
                    "reason": "raw bhavcopy says series NA; unified.py reads it as missing. Fix the reader "
                              "(keep_default_na=False) and rebuild cm_unified; raw files untouched",
                    "source_file": "history/YYYY/cm_bhav/*.csv.zip", "original_kept_at": "raw files are the source; nothing to keep",
                    "verification": "awaiting Nirmal's review"})
    for r in iss[(iss.proposed_action == "correct_certain") & (iss.check != "series_NA_read_as_missing")].itertuples():
        reason = {"exact_duplicate_rows": "identical repeated lines; keep one copy",
                  "malformed_lines": "two NSE rows joined on one line; split at the header width",
                  "wrong_container": "file is a ZIP/XLSX inside .gz; store the same content in the expected format",
                  "duplicate_file_same_day": "same day stored in history/ and data/; keep one after comparing",
                  "index_duplicate_dates": "date repeated in an index history file; keep one if identical"}.get(r.check, r.check)
        already = r.path in {c["path"] for c in chg}
        chg.append({"change_id": "", "status": "proposed" if not already else "already_cleaned_in_dataset",
                    "date": r.date, "dataset": r.dataset, "path": r.path, "record_key": "(see detail)",
                    "field": "rows", "original_value": f"{r.records_affected} affected", "corrected_value": r.detail,
                    "reason": reason, "source_file": r.path, "original_kept_at": "to be copied to history_raw/ before any change",
                    "verification": "awaiting Nirmal's review"})
    chg = pd.DataFrame(chg, columns=["change_id", "status", "date", "dataset", "path", "record_key", "field",
                                     "original_value", "corrected_value", "reason", "source_file", "original_kept_at",
                                     "verification"])
    chg["change_id"] = [f"C{i:05d}" for i in range(1, len(chg) + 1)]
    chg.to_csv(f"{F}/dedupe/CHANGES.csv", index=False)
    # schema/files.csv refreshed
    prev = pd.read_csv(f"{G}/prev/schema/files.csv", dtype=str)
    a = fs.set_index("path")
    prev["checked_2026_12"] = prev.path.isin(a.index)
    prev["readable_now"] = prev.path.map(a.readable)
    prev["rows_now"] = prev.path.map(a.rows)
    prev["layout_now"] = prev.path.map(a.layout_id)
    prev["in_dataset_now"] = prev.path.isin(set(tree.path))
    new = a[~a.index.isin(set(prev.path))].reset_index()
    add = pd.DataFrame({"path": new.path, "folder": new.path.str.split("/").str[0], "pattern": "", "kind": new.inner_kind,
                        "size": new.bytes_stored, "rows": new.rows, "header_line": "", "layout_id": new.layout_id,
                        "columns": "", "checked_2026_12": True, "readable_now": new.readable, "rows_now": new.rows,
                        "layout_now": new.layout_id, "in_dataset_now": True})
    pd.concat([prev, add], ignore_index=True).to_csv(f"{F}/schema/files.csv", index=False)
    # numbers for the report
    def cnt(check):
        return int(iss[iss.check == check].records_affected.sum())
    def nrows(check):
        return int((iss.check == check).sum())
    nums = {
        "years": f"{min(years)}-{max(years)}", "files_raw": int(len(raw)), "files_parquet": int(len(pqf)),
        "records_raw": int(raw.rows_n.sum()), "records_parquet": int(pd.to_numeric(pqf.rows, errors="coerce").sum()),
        "sessions": len(cal), "first": cal[0], "last": cal[-1], "cm_days": len(cm_days),
        "gaps_by_type": {f"{a}|{b}": int(v) for (a, b), v in g.groupby(["dataset", "gap_type"]).size().items()},
        "issues_rows": len(iss), "by_severity": iss.severity.value_counts().to_dict(),
        "by_check": iss.groupby("check").agg(rows=("check", "size"), records=("records_affected", "sum")).to_dict("index"),
        "by_action": iss.groupby("proposed_action").records_affected.sum().to_dict(),
        "unreadable": nrows("unreadable"), "empty": nrows("empty_file"), "wrong_container": nrows("wrong_container"),
        "unparseable": nrows("unparseable"), "layout_unexpected": nrows("header_layout_unexpected"),
        "ohlc": cnt("ohlc_inconsistent"), "exact_dups": cnt("exact_duplicate_rows"), "key_dups": cnt("duplicate_key_diff_values"),
        "changes_applied": int((chg.status == "applied_earlier").sum()), "changes_proposed": int((chg.status == "proposed").sum()),
        "raw_check": rawchk.status.value_counts().to_dict() if len(rawchk) else {},
    }
    # flag rows vs unique records: one record can carry several checks (e.g. null_key_field + invalid_series)
    fu = flg.assign(uk=flg.path.astype(str) + "|" + flg.record_key.astype(str))
    nums["flag_rows"], nums["unique_flagged_records"] = int(len(fu)), int(fu.uk.nunique())
    per = fu.groupby("uk").check.apply(lambda x: "+".join(sorted(set(x))))
    combos = per.value_counts().rename_axis("checks_on_same_record").reset_index(name="records")
    combos.to_csv(f"{F}/audit/flag_overlaps.csv", index=False)
    capped = pd.to_numeric(iss.records_affected, errors="coerce").groupby(iss.check).sum()
    capped = capped[capped.index.isin(fu.check.unique())]
    nums["flag_rows_capped_checks"] = {c: int(n) for c, n in capped.items() if n > (fu.check == c).sum()}
    json.dump(nums, open(f"{F}/audit/numbers.json", "w"), indent=1, default=str)
    print(json.dumps(nums, indent=1, default=str)[:6000])


if __name__ == "__main__":
    {"year": lambda: year(sys.argv[2]), "global": global_job, "combine": combine}[sys.argv[1]]()
