"""Phase 4 implementation: quarantine the 866 approved F&O records and build a clean F&O dataset without them.

  python repair_fo_clean.py build 2010      clean parquet + quarantined rows + counts for one year
  python repair_fo_clean.py validate 2010   independent check of that year against the raw files (csv module, not pandas)
  python repair_fo_clean.py summary         combine years: counts by year / instrument / reason, full quarantine log

Owner decisions (8 Dec 2026):
  * 159 OHLC records -> quarantine (unresolved_option_close_vs_settlement / unresolved_option_ohlc / unresolved_future_ohlc)
  * 707 records on 2002-09-27 with expiry 2002-09-26 -> quarantine (unresolved_expiry_before_trade_date)
  * FF kept exactly as published (option_type_raw), labelled unresolved_source_instrument_code, never converted
  * 6,186 futures OHLC exceptions and the 2005/2008 closure expiries stay in the clean data with exception labels
  * chain-monotonicity flags stay informational (no change)
Raw files are never changed. No value is filled, moved or replaced. Quarantined rows keep every original value and
can be reinstated. Outputs: repair/04_fo/implementation/ (one commit per job). Logs print counts only.

raw_line = data row number used throughout Phase 4: header is 1, first data row 2, blank lines not counted.
"""
import csv, glob, gzip, hashlib, io, json, os, re, sys, zipfile
from collections import Counter
import pandas as pd
from huggingface_hub import hf_hub_download, snapshot_download, CommitOperationAdd
import hf_sync
from repair_fo import retry, UD

OUT = "repair/04_fo/implementation"
COLS = ["date", "instrument", "symbol", "expiry", "strike", "option_type", "option_type_raw", "style", "open", "high",
        "low", "close", "last", "prev_close", "settle", "contracts", "value_lakh", "oi", "chg_oi", "trades",
        "underlying", "lot_size", "source", "source_path", "raw_line", "label"]
NUM = ["strike", "open", "high", "low", "close", "last", "prev_close", "settle", "contracts", "value_lakh", "oi",
       "chg_oi", "trades", "underlying", "lot_size"]
KEY = ["date", "instrument", "symbol", "expiry", "strike", "option_type"]
PRICE = ["open", "high", "low", "close", "settle", "contracts", "oi"]
VALUE_COLS = [c for c in COLS if c not in ("source_path", "raw_line", "label")]
CONTRACT = re.compile(r"^(FUT|OPT)[A-Z]{3}$")
L_FUT = "documented_exception:futures_close_is_settlement_price"
L_HOL = "documented_exception:holiday_adjusted_expiry"
L_FF = "unresolved_source_instrument_code"
L_TWIN = "info:zero_placeholder_sharing_contract_key"
HOLIDAY = {"2005-07-29": "2005-07-28", "2008-11-28": "2008-11-27"}
Q_EXPIRY = ("2002-09-27", "2002-09-26", "history/2002/fo_bhav/fo_bhav_20020927.csv.zip")


def raw_bytes(p):
    b = open(p, "rb").read()
    if p.endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(b)) as z:
            b = z.read(z.namelist()[0])
    elif p.endswith(".gz"):
        b = gzip.decompress(b)
    return b


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def read_raw(p):
    """The Phase 3 reader: every cell text, only truly empty cells missing ("NA" stays "NA")."""
    df = pd.read_csv(io.BytesIO(raw_bytes(p)), dtype=str, keep_default_na=False, na_values=[""], skipinitialspace=True,
                     encoding="latin-1")
    df.columns = [c.strip() for c in df.columns]
    df = df.loc[:, [c for c in df.columns if c and not c.startswith("Unnamed")]]
    df["raw_line"] = df.index + 2
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].str.strip()
    return df


def to_rows(df, day, source, path):
    if "FinInstrmTp" in df:
        g = df.get
        out = pd.DataFrame({
            "instrument": df.FinInstrmTp.map(UD).fillna(df.FinInstrmTp), "symbol": df.TckrSymb,
            "expiry": pd.to_datetime(df.XpryDt, errors="coerce").dt.date, "strike": g("StrkPric"),
            "option_type": df.OptnTp, "option_type_raw": df.OptnTp,
            "style": df.OptnTp.map(lambda x: "E" if x in ("CE", "PE") else None),
            "open": df.OpnPric, "high": df.HghPric, "low": df.LwPric, "close": df.ClsPric, "last": df.LastPric,
            "prev_close": df.PrvsClsgPric, "settle": df.SttlmPric, "contracts": df.TtlTradgVol,
            "value_lakh": pd.to_numeric(df.TtlTrfVal, errors="coerce") / 1e5, "oi": df.OpnIntrst,
            "chg_oi": df.ChngInOpnIntrst, "trades": df.TtlNbOfTxsExctd, "underlying": df.UndrlygPric,
            "lot_size": df.NewBrdLotQty, "raw_line": df.raw_line})
        src = source + "_udiff"
    else:
        df = df.rename(columns={"OPTIONTYPE": "OPTION_TYP"})
        df = df[df.INSTRUMENT.fillna("").str.match(CONTRACT)]
        opt = df.OPTION_TYP.fillna("").str.upper()
        out = pd.DataFrame({
            "instrument": df.INSTRUMENT, "symbol": df.SYMBOL,
            "expiry": pd.to_datetime(df.EXPIRY_DT, format="mixed", dayfirst=True, errors="coerce").dt.date,
            "strike": df.STRIKE_PR, "option_type": opt.str[0].map({"C": "CE", "P": "PE"}),
            "option_type_raw": df.OPTION_TYP,
            "style": opt.map(lambda x: "A" if x in ("CA", "PA") else ("E" if x in ("CE", "PE") else None)),
            "open": df.OPEN, "high": df.HIGH, "low": df.LOW, "close": df.CLOSE, "settle": df.SETTLE_PR,
            "contracts": df.CONTRACTS, "value_lakh": df.VAL_INLAKH, "oi": df.OPEN_INT, "chg_oi": df.CHG_IN_OI,
            "raw_line": df.raw_line})
        # futures rows: option_type is only CE/PE, so FF/XX never become an option type; the raw code is kept as is
        out.loc[out.instrument.str.startswith("FUT"), ["strike", "option_type", "style"]] = None
        src = source + "_old"
    out.insert(0, "date", pd.Timestamp(day).date())
    out["source"], out["source_path"], out["label"] = src, path, ""
    out = out.reindex(columns=COLS)
    for c in NUM:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    for c in ("instrument", "symbol", "option_type", "option_type_raw", "style", "source", "source_path", "label"):
        out[c] = out[c].astype("string")
    out["raw_line"] = out.raw_line.astype("int64")
    return out


def schema():
    import pyarrow as pa
    f = {"date": pa.date32(), "expiry": pa.date32(), "raw_line": pa.int64()}
    return pa.schema([(c, f.get(c, pa.float64() if c in NUM else pa.string())) for c in COLS])


def jobs_for(local, y):
    jobs = {}
    for p in glob.glob(f"{local}/history/{y}/fo_bhav/*"):
        ymd = os.path.basename(p).split("_")[-1][:8]
        jobs[f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:]}"] = (p, "nse_bhavcopy")
    for p in glob.glob(f"{local}/data/{y}/*/*/fo_bhav.csv.gz"):
        jobs.setdefault("-".join(p.split("/")[-4:-1]), (p, "nse_bhavcopy"))
    for p in glob.glob(f"{local}/derived/fo_nse_web_{y}*.csv"):
        ymd = os.path.basename(p)[-12:-4]
        jobs.setdefault(f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:]}", (p, "nse_web_contractwise"))
    return jobs


def approved(local):
    """The 866 approved quarantine records, with the owner's reason labels."""
    o = pd.read_csv(f"{local}/repair/04_fo/fo_ohlc_validation.csv", dtype=str, keep_default_na=False)
    q = o[o.classification == "unresolved"].copy()
    isopt = q.record_key.str.startswith("OPT")
    q["reason"] = "unresolved_future_ohlc"
    q.loc[isopt & (q.close_equals_settle == "True"), "reason"] = "unresolved_option_close_vs_settlement"
    q.loc[isopt & (q.close_equals_settle != "True"), "reason"] = "unresolved_option_ohlc"
    ex = o[o.classification == "legitimate_exception"]
    return q, ex


def build(y):
    import pyarrow as pa
    import pyarrow.parquet as pq
    api, rid = hf_sync.api, hf_sync.repo_id()
    meta = retry(snapshot_download, rid, repo_type="dataset", token=api.token, local_dir="/tmp/meta",
                 allow_patterns=["repair/04_fo/fo_ohlc_validation.csv", "repair/01_inventory/manifest.csv"])
    q, ex = approved(meta)
    qy, exy = q[q.date.str[:4] == str(y)], ex[ex.date.str[:4] == str(y)]
    qkeys = {(r.source_file, int(r.raw_line_no)): r.reason for r in qy.itertuples()}
    exkeys = {(r.source_file, int(r.raw_line_no)) for r in exy.itertuples()}
    local = retry(snapshot_download, rid, repo_type="dataset", token=api.token, local_dir=f"/tmp/fo{y}",
                  allow_patterns=[f"history/{y}/fo_bhav/*", f"data/{y}/*/*/fo_bhav.csv.gz", f"derived/fo_nse_web_{y}*.csv"])
    man = pd.read_csv(f"{meta}/repair/01_inventory/manifest.csv", dtype=str).set_index("path").sha256.to_dict()
    jobs = jobs_for(local, y)
    os.makedirs("fc", exist_ok=True)
    sch = schema()
    w = pq.ParquetWriter(f"fc/fo_clean_{y}.parquet", sch, compression="zstd")
    counts, quarantined, files = Counter(), [], []
    found_q, found_ex = set(), set()
    for day in sorted(jobs):
        p, src = jobs[day]
        rel = os.path.relpath(p, local)
        h = sha(p)
        files.append({"date": day, "source_path": rel, "sha256": h, "inventory_sha256": man.get(rel, ""),
                      "matches_inventory": man.get(rel) == h if rel in man else "not_in_inventory"})
        df = to_rows(read_raw(p), day, src, rel)
        n_orig = len(df)
        dup = df.duplicated(VALUE_COLS)
        n_dup = int(dup.sum())
        df = df[~dup]
        # all-zero rows that share a contract key with a real row (57 FF rows in the 2003-10-01 file) are KEPT:
        # the owner asked to preserve the mixed XX/FF values; they are labelled, not dropped
        twin = df.duplicated(KEY, keep=False) & (df[PRICE].fillna(0) == 0).all(axis=1)
        n_twin = 0
        counts[("ALL", "zero_placeholder_rows_kept")] += int(twin.sum())
        lines = list(zip(df.source_path, df.raw_line))
        # labels (kept rows)
        lab = pd.Series([""] * len(df), index=df.index, dtype="object")
        ff = df.option_type_raw.fillna("").str.upper().eq("FF")
        lab[ff] = L_FF
        exm = pd.Series([k in exkeys for k in lines], index=df.index)
        lab[exm] = (lab[exm] + ";" + L_FUT).str.strip(";")
        lab[twin] = (lab[twin] + ";" + L_TWIN).str.strip(";")
        if day in HOLIDAY:
            hm = df.expiry.astype(str).eq(HOLIDAY[day])
            lab[hm] = (lab[hm] + ";" + L_HOL).str.strip(";")
        df["label"] = lab.astype("string")
        found_ex |= {k for k in lines if k in exkeys}
        # quarantine
        qm = pd.Series([k in qkeys for k in lines], index=df.index)
        reason = pd.Series([qkeys.get(k, "") for k in lines], index=df.index)
        if day == Q_EXPIRY[0] and rel == Q_EXPIRY[2]:
            em = df.expiry.astype(str).eq(Q_EXPIRY[1])
            reason[em & ~qm] = "unresolved_expiry_before_trade_date"
            reason[em & qm] = reason[em & qm] + ";unresolved_expiry_before_trade_date"
            qm = qm | em
        found_q |= {k for k in lines if k in qkeys}
        qd = df[qm].copy()
        qd["quarantine_reason"] = reason[qm]
        qd["source_sha256"] = h
        qd["status"] = "quarantined_reinstatable"
        quarantined.append(qd)
        keep = df[~qm]
        w.write_table(pa.Table.from_pandas(keep.sort_values(KEY + ["raw_line"]), schema=sch, preserve_index=False))
        for ins, n in df.instrument.value_counts().items():
            counts[(ins, "rows_after_cleaning")] += int(n)
        for ins, n in keep.instrument.value_counts().items():
            counts[(ins, "clean")] += int(n)
        for (ins, r), n in qd.groupby(["instrument", "quarantine_reason"]).size().items():
            counts[(ins, "quarantined:" + r)] += int(n)
        counts[("ALL", "original_contract_rows")] += n_orig
        counts[("ALL", "exact_duplicates_dropped")] += n_dup
        counts[("ALL", "empty_twins_dropped")] += n_twin
        for l, n in keep.label.value_counts().items():
            if l:
                counts[("ALL", "label:" + l)] += int(n)
    w.close()
    missing_q = sorted(set(qkeys) - found_q)
    missing_ex = sorted(exkeys - found_ex)
    qall = pd.concat(quarantined, ignore_index=True) if quarantined else pd.DataFrame(columns=COLS)
    st = {"year": y, "files": len(files), "quarantined": len(qall), "approved_ohlc_this_year": len(qkeys),
          "approved_ohlc_found": len(found_q), "missing_quarantine_keys": [f"{a}:{b}" for a, b in missing_q],
          "approved_exceptions_this_year": len(exkeys), "exceptions_found": len(found_ex),
          "missing_exception_keys": len(missing_ex),
          "files_not_matching_inventory": sum(1 for f in files if f["matches_inventory"] is False)}
    cnt = pd.DataFrame([{"year": y, "instrument": a, "measure": b, "rows": n} for (a, b), n in sorted(counts.items())])
    cnt.to_csv(f"fc/counts_{y}.csv", index=False)
    qall.to_csv(f"fc/quarantine_{y}.csv", index=False)
    pd.DataFrame(files).to_csv(f"fc/files_{y}.csv", index=False)
    json.dump(st, open(f"fc/build_{y}.json", "w"), indent=1)
    if missing_q:
        print(f"{y}: {len(missing_q)} approved records not found; not publishing")
        sys.exit(1)
    ops = [CommitOperationAdd(path_in_repo=f"{OUT}/clean/fo_clean_{y}.parquet", path_or_fileobj=f"fc/fo_clean_{y}.parquet")]
    ops += [CommitOperationAdd(path_in_repo=f"{OUT}/years/{n}_{y}.{e}", path_or_fileobj=f"fc/{n}_{y}.{e}")
            for n, e in (("counts", "csv"), ("quarantine", "csv"), ("files", "csv"), ("build", "json"))]
    retry(api.create_commit, rid, repo_type="dataset", operations=ops, commit_message=f"phase 4 clean F&O {y}")
    print(json.dumps({k: v for k, v in st.items() if not isinstance(v, list)} | {"missing_q": len(missing_q)}))


def num(s):
    s = (s or "").strip().replace(",", "")
    try:
        return float(s)
    except ValueError:
        return None


def validate(y):
    """Independent of build(): reads the raw files with the csv module and checks, file by file, that
    raw contract rows = clean + quarantined + documented drops, and that every clean/quarantined row carries
    exactly the raw values of its raw line. Also compares row counts with the existing fo_unified file."""
    import pyarrow.parquet as pq
    api, rid = hf_sync.api, hf_sync.repo_id()
    local = retry(snapshot_download, rid, repo_type="dataset", token=api.token, local_dir=f"/tmp/fo{y}",
                  allow_patterns=[f"history/{y}/fo_bhav/*", f"data/{y}/*/*/fo_bhav.csv.gz", f"derived/fo_nse_web_{y}*.csv",
                                  f"{OUT}/clean/fo_clean_{y}.parquet", f"{OUT}/years/*_{y}.*", f"fo_unified/fo_{y}.parquet"])
    clean = pq.read_table(f"{local}/{OUT}/clean/fo_clean_{y}.parquet",
                          columns=["source_path", "raw_line", "symbol", "option_type_raw", "open", "high", "low", "close",
                                   "settle", "contracts", "oi"]).to_pandas(strings_to_categorical=True)
    clean["symbol"] = clean.symbol.astype(object)
    clean["option_type_raw"] = clean.option_type_raw.astype(object)
    clean["source_path"] = clean.source_path.astype(str)
    qf = f"{local}/{OUT}/years/quarantine_{y}.csv"
    quar = pd.read_csv(qf, dtype=str, keep_default_na=False) if os.path.getsize(qf) > 5 else pd.DataFrame(columns=["source_path", "raw_line"])
    cnt = pd.read_csv(f"{local}/{OUT}/years/counts_{y}.csv")
    allrows = pd.concat([clean.assign(_q=False), quar.assign(_q=True)], ignore_index=True)
    allrows["raw_line"] = allrows.raw_line.astype(int)
    by_file = {k: g for k, g in allrows.groupby("source_path")}
    res = Counter()
    bad = []
    fields_old = {"symbol": "SYMBOL", "option_type_raw": "OPTION_TYP", "open": "OPEN", "high": "HIGH", "low": "LOW",
                  "close": "CLOSE", "settle": "SETTLE_PR", "contracts": "CONTRACTS", "oi": "OPEN_INT"}
    fields_ud = {"symbol": "TckrSymb", "option_type_raw": "OptnTp", "open": "OpnPric", "high": "HghPric",
                 "low": "LwPric", "close": "ClsPric", "settle": "SttlmPric", "contracts": "TtlTradgVol", "oi": "OpnIntrst"}
    for day, (p, _) in sorted(jobs_for(local, y).items()):
        rel = os.path.relpath(p, local)
        rdr = csv.reader(io.StringIO(raw_bytes(p).decode("latin-1")))
        hdr = [c.strip() for c in next(rdr)]
        hdr = ["OPTION_TYP" if c == "OPTIONTYPE" else c for c in hdr]
        ud = "FinInstrmTp" in hdr
        fmap = fields_ud if ud else fields_old
        ix = {c: i for i, c in enumerate(hdr)}
        raw, line = {}, 1
        for r in rdr:
            if not r or all(not c.strip() for c in r):
                continue
            line += 1
            ins = r[ix["FinInstrmTp" if ud else "INSTRUMENT"]].strip()
            if ud or CONTRACT.match(ins):
                raw[line] = r
        g = by_file.get(rel)
        got = 0 if g is None else len(g)
        res["raw_contract_rows"] += len(raw)
        res["clean_plus_quarantined_rows"] += got
        if g is None:
            continue
        for row in g.itertuples(index=False):
            r = raw.get(row.raw_line)
            if r is None:
                bad.append((rel, row.raw_line, "no raw contract row at this line")); continue
            for f, c in fmap.items():
                if c not in ix:
                    continue
                rv, cv = r[ix[c]].strip(), getattr(row, f)
                cs = "" if cv is None or (not isinstance(cv, str) and pd.isna(cv)) else str(cv)
                if f in ("symbol", "option_type_raw"):
                    ok = rv == cs
                else:
                    a, b = num(rv), num(cs)
                    ok = (a is None and b is None) or (a is not None and b is not None and abs(a - b) <= 1e-6 * max(1, abs(a)))
                res["cells_compared"] += 1
                if not ok:
                    res["cells_different"] += 1
                    if len(bad) < 50:
                        bad.append((rel, row.raw_line, f"{f} differs"))
    drops = int(cnt[cnt.measure.isin(["exact_duplicates_dropped", "empty_twins_dropped"])].rows.sum())
    uni = pq.read_metadata(f"{local}/fo_unified/fo_{y}.parquet").num_rows if os.path.exists(f"{local}/fo_unified/fo_{y}.parquet") else None
    out = {"year": y, **res, "documented_drops": drops,
           "rows_reconcile": res["raw_contract_rows"] == res["clean_plus_quarantined_rows"] + drops,
           "clean_rows": len(clean), "quarantined_rows": len(quar), "fo_unified_rows": uni,
           "fo_unified_minus_clean": None if uni is None else uni - len(clean),
           "quarantine_rows_with_status": int((quar.get("status", pd.Series(dtype=str)) == "quarantined_reinstatable").sum()),
           "problems": len(bad)}
    os.makedirs("fv", exist_ok=True)
    json.dump(out, open(f"fv/validate_{y}.json", "w"), indent=1)
    pd.DataFrame(bad, columns=["source_path", "raw_line", "problem"]).to_csv(f"fv/validate_problems_{y}.csv", index=False)
    retry(api.create_commit, rid, repo_type="dataset", commit_message=f"phase 4 independent validation {y}",
          operations=[CommitOperationAdd(path_in_repo=f"{OUT}/validation/{n}", path_or_fileobj=f"fv/{n}")
                      for n in (f"validate_{y}.json", f"validate_problems_{y}.csv")])
    print(json.dumps({k: v for k, v in out.items()}))


def summary():
    api, rid = hf_sync.api, hf_sync.repo_id()
    local = retry(snapshot_download, rid, repo_type="dataset", token=api.token, local_dir="/tmp/fsum",
                  allow_patterns=[f"{OUT}/years/*", f"{OUT}/validation/*"])
    cat = lambda pat: pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False) for f in sorted(glob.glob(f"{local}/{OUT}/{pat}"))
                                 if os.path.getsize(f) > 5], ignore_index=True)
    cnt = cat("years/counts_*.csv")
    cnt["rows"] = cnt.rows.astype(int)
    q = cat("years/quarantine_*.csv")
    files = cat("years/files_*.csv")
    val = [json.load(open(f)) for f in sorted(glob.glob(f"{local}/{OUT}/validation/validate_*.json"))]
    os.makedirs("fsum", exist_ok=True)
    cnt.pivot_table(index=["year", "instrument"], columns="measure", values="rows", aggfunc="sum", fill_value=0) \
       .reset_index().to_csv("fsum/counts_by_year_instrument.csv", index=False)
    by_reason = q.groupby(["date", "instrument", "quarantine_reason"]).size().rename("rows").reset_index()
    by_reason.insert(0, "year", by_reason.date.str[:4])
    by_reason.groupby(["year", "instrument", "quarantine_reason"]).rows.sum().reset_index().to_csv("fsum/quarantine_by_year_instrument_reason.csv", index=False)
    log = q.assign(correction_type="quarantine",
                   contract_id=q.instrument + "|" + q.symbol + "|" + q.expiry + "|" + q.strike + "|" + q.option_type_raw,
                   original_expiry=q.expiry, change_to_values="none")
    log.to_csv("fsum/quarantine_log.csv", index=False)
    pd.DataFrame(val).to_csv("fsum/validation_by_year.csv", index=False)
    s = {"quarantined": len(q), "by_reason": q.quarantine_reason.value_counts().astype(int).to_dict(),
         "by_instrument": q.instrument.value_counts().astype(int).to_dict(),
         "files": len(files), "files_not_matching_inventory": int((files.matches_inventory == "False").sum()),
         "files_not_in_inventory": int((files.matches_inventory == "not_in_inventory").sum()),
         "totals": cnt.groupby("measure").rows.sum().astype(int).to_dict(),
         "validation": {"years": len(val), "all_rows_reconcile": all(v["rows_reconcile"] for v in val),
                        "cells_compared": sum(v.get("cells_compared", 0) for v in val),
                        "cells_different": sum(v.get("cells_different", 0) for v in val),
                        "problems": sum(v["problems"] for v in val),
                        "fo_unified_minus_clean": sum((v["fo_unified_minus_clean"] or 0) for v in val)}}
    json.dump(s, open("fsum/summary.json", "w"), indent=1)
    retry(api.create_commit, rid, repo_type="dataset", commit_message="phase 4 implementation summary",
          operations=[CommitOperationAdd(path_in_repo=f"{OUT}/{n}", path_or_fileobj=f"fsum/{n}") for n in os.listdir("fsum")])
    print(json.dumps(s))


if __name__ == "__main__":
    {"build": lambda: build(int(sys.argv[2])), "validate": lambda: validate(int(sys.argv[2])), "summary": summary}[sys.argv[1]]()
