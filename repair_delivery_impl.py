"""Phase 5 implementation (owner decisions 8 Dec 2026). Raw files are never changed; no delivery row is created,
filled or adjusted.

  python repair_delivery_impl.py verify          delivery_unified before (baseline revision) vs after the NA rebuild,
                                                 every cell of every year
  python repair_delivery_impl.py build 2021      clean delivery parquet + quarantined rows + labels for one year
  python repair_delivery_impl.py validate 2021   independent check of that year against the raw files (csv module)
  python repair_delivery_impl.py excel           2022-08-08: inspect the .xlsx stored as .csv.gz, extract, test (no data change)
  python repair_delivery_impl.py pct             percentage mismatches: does the published % match another day's file?
  python repair_delivery_impl.py summary         reconciliation tables, quarantine log, file quarantine list, audit note

Decisions applied:
  quarantine whole days 2021-11-04 (copy of 2021-11-03), 2019-06-17 and 2019-06-18; the 494 scattered quantity records
  label documented_exception:two_session_delivery_quantity on the 5 two-session days (values kept)
  label unresolved_percentage_mismatch on the 4,642 percentage records (values kept)
  CM-side labels for 2,943 + 338 source omissions; the 3 on 2022-08-08 stay unresolved
  early-2002 one-quantity lines are not in the clean data (separate table, Phase 5.2)
  fii_stats 2018-09-10 quarantined at file level (its content is 11-Sep-2018)
Outputs: repair/05_delivery/implementation/ (one commit per job). Logs print counts only.
"""
import csv, glob, gzip, hashlib, io, json, os, re, sys, zipfile
from collections import Counter
import pandas as pd
from huggingface_hub import hf_hub_download, snapshot_download, CommitOperationAdd
import hf_sync
import unified
from repair_fo import retry

BASE = "d5c22031a140edb14213af717228d7d30f60fd6c"
OUT = "repair/05_delivery/implementation"
RECON = "repair/05_delivery/recon"
COLS = ["date", "symbol", "series", "traded_qty", "deliverable_qty", "deliverable_pct", "source", "source_path", "raw_line", "label"]
NUM = ["traded_qty", "deliverable_qty", "deliverable_pct"]
Q_DAYS = {"2021-11-04": "quarantine_copied_file_of_2021-11-03",
          "2019-06-17": "quarantine_unexplained_daily_quantity_mismatch",
          "2019-06-18": "quarantine_unexplained_daily_quantity_mismatch"}
TWO_SESSION = {"2002-03-12", "2002-04-25", "2002-09-30", "2002-11-04", "2003-10-27"}
L_TWO = "documented_exception:two_session_delivery_quantity"
L_PCT = "unresolved_percentage_mismatch"
L_DUP = "info:exact_duplicate_row"
Q_REC = "quarantine_quantity_vs_cm"


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def num(s):
    s = (s or "").strip().replace(",", "")
    try:
        return float(s)
    except ValueError:
        return None


def parse(text, day, path):
    """delivery rows with their raw line; returns (rows, counts). Mirrors unified.delivery_rows with the Phase 3 reader."""
    n = Counter()
    if text.lstrip().startswith("SYMBOL"):
        df = pd.read_csv(io.StringIO(text), dtype=str, skipinitialspace=True, keep_default_na=False, na_values=[""])
        df.columns = [c.strip() for c in df.columns]
        out = pd.DataFrame({"symbol": df.SYMBOL, "series": df.SERIES, "traded_qty": df.TTL_TRD_QNTY,
                            "deliverable_qty": df.DELIV_QTY, "deliverable_pct": df.DELIV_PER, "raw_line": df.index + 2})
        out["source"] = "nse_sec_bhavdata_full"
        n["data_rows"] = len(out)
    else:
        rows = []
        for i, ln in enumerate(text.splitlines(), 1):
            f = [x.strip() for x in ln.split(",")]
            if not f or f[0] != "20":
                continue
            n["type20_lines"] += 1
            if len(f) >= 7 and f[1].isdigit():
                f = f[:1] + f[2:]
            if len(f) >= 6:
                rows.append(f[1:6] + [i])
            elif len(f) == 4:
                n["one_quantity_lines_excluded"] += 1
            else:
                n["other_short_lines"] += 1
        out = pd.DataFrame(rows, columns=["symbol", "series", "traded_qty", "deliverable_qty", "deliverable_pct", "raw_line"])
        out["source"] = "nse_mto"
        n["data_rows"] = len(out)
    out.insert(0, "date", pd.Timestamp(day).date())
    out["source_path"], out["label"] = path, ""
    for c in ("symbol", "series"):
        out[c] = out[c].astype("string").str.strip()
    for c in NUM:
        out[c] = pd.to_numeric(out[c].astype("string").str.replace(",", "").str.strip(), errors="coerce")
    out["raw_line"] = out.raw_line.astype("int64")
    return out.reindex(columns=COLS), n


L_XLSX = "reader_fix:excel_container_mislabeled_csv_gz"


def xlsx_bytes(p):
    b = open(p, "rb").read()
    return gzip.decompress(b) if p.endswith(".gz") else b


def parse_xlsx(p, day, path):
    """2022-08-08: NSE's sec_bhavdata_full delivered as an .xlsx inside .csv.gz. Read with openpyxl (values only);
    raw_line = worksheet row number. Same columns and units as the CSV form."""
    import openpyxl
    wb = openpyxl.load_workbook(io.BytesIO(xlsx_bytes(p)), read_only=True, data_only=True)
    ws = wb[wb.sheetnames[0]]
    rows = [(i, ["" if c is None else str(c).strip() for c in r]) for i, r in enumerate(ws.iter_rows(values_only=True), 1)]
    hi = next(k for k, (i, r) in enumerate(rows) if r and r[0].upper() == "SYMBOL")
    hdr = rows[hi][1]
    data = [(i, r) for i, r in rows[hi + 1:] if any(r)]
    ix = {c: hdr.index(c) for c in ("SYMBOL", "SERIES", "TTL_TRD_QNTY", "DELIV_QTY", "DELIV_PER")}
    out = pd.DataFrame({"symbol": [r[ix["SYMBOL"]] for _, r in data], "series": [r[ix["SERIES"]] for _, r in data],
                        "traded_qty": [r[ix["TTL_TRD_QNTY"]] for _, r in data], "deliverable_qty": [r[ix["DELIV_QTY"]] for _, r in data],
                        "deliverable_pct": [r[ix["DELIV_PER"]] for _, r in data], "raw_line": [i for i, _ in data]})
    out["source"] = "nse_sec_bhavdata_full_xlsx"
    out.insert(0, "date", pd.Timestamp(day).date())
    out["source_path"], out["label"] = path, ""
    for c in ("symbol", "series"):
        out[c] = out[c].astype("string").str.strip()
    for c in NUM:
        out[c] = pd.to_numeric(out[c].astype("string").str.replace(",", "").str.strip(), errors="coerce")
    out["raw_line"] = out.raw_line.astype("int64")
    return out.reindex(columns=COLS), Counter({"data_rows": len(out), "excel_rows_added": len(out)}), wb.sheetnames[0]


def xlsx_cells_xml(p):
    """Independent reader for validation: the workbook XML read directly (zipfile + ElementTree, no openpyxl)."""
    import xml.etree.ElementTree as ET
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    z = zipfile.ZipFile(io.BytesIO(xlsx_bytes(p)))
    ss = []
    if "xl/sharedStrings.xml" in z.namelist():
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", ns):
            ss.append("".join(t.text or "" for t in si.iter("{%s}t" % ns["m"])))
    sheet = sorted(n for n in z.namelist() if n.startswith("xl/worksheets/sheet"))[0]
    rows = {}
    for r in ET.fromstring(z.read(sheet)).iter("{%s}row" % ns["m"]):
        cells = {}
        for c in r.findall("m:c", ns):
            col = re.match(r"[A-Z]+", c.get("r")).group(0)
            t, v = c.get("t"), c.find("m:v", ns)
            if t == "s":
                val = ss[int(v.text)]
            elif t == "inlineStr":
                val = "".join(x.text or "" for x in c.iter("{%s}t" % ns["m"]))
            else:
                val = v.text if v is not None else ""
            cells[col] = (val or "").strip()
        rows[int(r.get("r"))] = cells
    hdr_row = min(k for k, v in rows.items() if v.get("A", "").upper() == "SYMBOL")
    col_of = {v: k for k, v in rows[hdr_row].items()}
    want = [col_of[c] for c in ("SYMBOL", "SERIES", "TTL_TRD_QNTY", "DELIV_QTY", "DELIV_PER")]
    return {k: [v.get(c, "") for c in want] for k, v in rows.items() if k > hdr_row and any(v.values())}


def schema():
    import pyarrow as pa
    f = {"date": pa.date32(), "raw_line": pa.int64()}
    return pa.schema([(c, f.get(c, pa.float64() if c in NUM else pa.string())) for c in COLS])


def is_xlsx(p):
    b = open(p, "rb").read()
    b = gzip.decompress(b) if p.endswith(".gz") else b
    return b[:2] == b"PK"


def build(y):
    import pyarrow as pa
    import pyarrow.parquet as pq
    api, rid = hf_sync.api, hf_sync.repo_id()
    local = retry(snapshot_download, rid, repo_type="dataset", token=api.token, local_dir=f"/tmp/dl{y}",
                  allow_patterns=[f"history/{y}/delivery/*", f"data/{y}/*/*/delivery.csv.gz", f"{RECON}/qty_all.csv",
                                  f"{RECON}/pct_all.csv", "repair/01_inventory/manifest.csv", "repair/01_inventory/supplement_*.csv"])
    qa = pd.read_csv(f"{local}/{RECON}/qty_all.csv", dtype=str, keep_default_na=False)
    qa = qa[qa.outcome.isin(["delivery_traded_greater_than_cm", "delivery_traded_less_than_cm"]) & ~qa.date.isin(Q_DAYS)]
    qkeys = set(zip(qa.date, qa.symbol, qa.series))
    pa_ = pd.read_csv(f"{local}/{RECON}/pct_all.csv", dtype=str, keep_default_na=False)
    pkeys = {(d, *k.split("|")[:2]) for d, k in zip(pa_.date, pa_.key)}
    man = pd.read_csv(f"{local}/repair/01_inventory/manifest.csv", dtype=str).set_index("path").sha256.to_dict()
    for f in glob.glob(f"{local}/repair/01_inventory/supplement_*.csv"):
        s = pd.read_csv(f, dtype=str)
        man.update(dict(zip(s.path, s.sha256)))
    os.makedirs("dc", exist_ok=True)
    sch = schema()
    w = pq.ParquetWriter(f"dc/delivery_clean_{y}.parquet", sch, compression="zstd")
    cnt, files, quar = Counter(), [], []
    found_q = set()
    for ymd, p, _ in unified.jobs_for("delivery", local, y):
        day = f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:]}"
        rel = os.path.relpath(p, local)
        h = sha(p)
        fr = {"date": day, "source_path": rel, "sha256": h, "reference_sha256": man.get(rel, ""),
              "matches_reference": (man.get(rel) == h) if rel in man else "not_in_reference"}
        if is_xlsx(p):
            df, n, sheet = parse_xlsx(p, day, rel)
            df["label"] = L_XLSX
            fr.update({"extraction": f"openpyxl read_only values; sheet '{sheet}'; raw_line = worksheet row",
                       "xlsx_sha256": hashlib.sha256(xlsx_bytes(p)).hexdigest()})
        else:
            df, n = parse(unified.raw(p), day, rel)
        cnt.update({f"raw_{k}": v for k, v in n.items()})
        lab = pd.Series([""] * len(df), index=df.index, dtype="object")
        lab[:] = df.label.fillna("").astype(str)
        dup = df.duplicated([c for c in COLS if c not in ("raw_line", "label")], keep=False)
        lab[dup] = (lab[dup] + ";" + L_DUP).str.strip(";")
        if day in TWO_SESSION:
            lab[:] = (lab + ";" + L_TWO).str.strip(";")
        keys = list(zip([day] * len(df), df.symbol.fillna(""), df.series.fillna("")))
        pm = pd.Series([k in pkeys for k in keys], index=df.index)
        lab[pm] = (lab[pm] + ";" + L_PCT).str.strip(";")
        df["label"] = lab.astype("string")
        reason = pd.Series([""] * len(df), index=df.index, dtype="object")
        if day in Q_DAYS:
            reason[:] = Q_DAYS[day]
        qm = pd.Series([k in qkeys for k in keys], index=df.index)
        reason[qm & (reason == "")] = Q_REC
        found_q |= {k for k in keys if k in qkeys}
        isq = reason != ""
        qd = df[isq].copy()
        qd["quarantine_reason"], qd["source_sha256"], qd["status"] = reason[isq], h, "quarantined_reinstatable"
        quar.append(qd)
        keep = df[~isq]
        w.write_table(pa.Table.from_pandas(keep, schema=sch, preserve_index=False))
        fr.update({"status": "read", "raw_rows": len(df), "clean_rows": len(keep), "quarantined_rows": int(isq.sum()),
                   "one_quantity_lines_excluded": n.get("one_quantity_lines_excluded", 0)})
        files.append(fr)
        cnt["raw_rows"] += len(df); cnt["clean_rows"] += len(keep)
        for r_, k in qd.quarantine_reason.value_counts().items():
            cnt[f"quarantined:{r_}"] += int(k)
        for l_, k in keep.label.value_counts().items():
            if l_:
                cnt[f"clean_label:{l_}"] += int(k)
        for l_, k in qd.label.value_counts().items():
            if l_:
                cnt[f"quarantined_label:{l_}"] += int(k)
    w.close()
    qy = {k for k in qkeys if k[0][:4] == str(y)}
    miss = sorted(qy - found_q)
    q = pd.concat(quar, ignore_index=True) if quar else pd.DataFrame(columns=COLS)
    q.to_csv(f"dc/quarantine_{y}.csv", index=False)
    pd.DataFrame(files).to_csv(f"dc/files_{y}.csv", index=False)
    st = {"year": y, **cnt, "approved_scattered_this_year": len(qy), "approved_scattered_found": len(qy) - len(miss),
          "missing_keys": ["|".join(m) for m in miss],
          "files": len(files), "files_not_matching_reference": sum(1 for f in files if f["matches_reference"] is False)}
    json.dump(st, open(f"dc/build_{y}.json", "w"), indent=1)
    if miss:
        print(f"{y}: {len(miss)} approved records not found; not publishing"); sys.exit(1)
    ops = [CommitOperationAdd(path_in_repo=f"{OUT}/clean/delivery_clean_{y}.parquet", path_or_fileobj=f"dc/delivery_clean_{y}.parquet")]
    ops += [CommitOperationAdd(path_in_repo=f"{OUT}/years/{n_}", path_or_fileobj=f"dc/{n_}")
            for n_ in (f"quarantine_{y}.csv", f"files_{y}.csv", f"build_{y}.json")]
    retry(api.create_commit, rid, repo_type="dataset", operations=ops, commit_message=f"phase 5 clean delivery {y}")
    print(json.dumps({k: v for k, v in st.items() if k != "missing_keys"}))


def validate(y):
    import pyarrow.parquet as pq
    api, rid = hf_sync.api, hf_sync.repo_id()
    local = retry(snapshot_download, rid, repo_type="dataset", token=api.token, local_dir=f"/tmp/dl{y}",
                  allow_patterns=[f"history/{y}/delivery/*", f"data/{y}/*/*/delivery.csv.gz", f"{OUT}/clean/delivery_clean_{y}.parquet",
                                  f"{OUT}/years/*_{y}.*", f"delivery_unified/delivery_{y}.parquet"])
    clean = pq.read_table(f"{local}/{OUT}/clean/delivery_clean_{y}.parquet").to_pandas()
    qf = f"{local}/{OUT}/years/quarantine_{y}.csv"
    quar = pd.read_csv(qf, dtype=str, keep_default_na=False) if os.path.getsize(qf) > 5 else pd.DataFrame(columns=COLS)
    allr = pd.concat([clean.astype({"raw_line": int}), quar.astype({"raw_line": int}) if len(quar) else quar], ignore_index=True)
    by = {k: g for k, g in allr.groupby("source_path")}
    res, bad = Counter(), []
    for ymd, p, _ in unified.jobs_for("delivery", local, y):
        rel = os.path.relpath(p, local)
        raw = {}
        text = "" if is_xlsx(p) else unified.raw(p)
        if is_xlsx(p):
            raw = xlsx_cells_xml(p)
            res["excel_rows_in_workbook"] += len(raw)
        elif text.lstrip().startswith("SYMBOL"):
            rd = csv.reader(io.StringIO(text))
            hdr = [c.strip() for c in next(rd)]
            ix = {c: i for i, c in enumerate(hdr)}
            line = 1
            for r in rd:
                if not r or all(not c.strip() for c in r):
                    continue
                line += 1
                raw[line] = [r[ix[c]].strip() for c in ("SYMBOL", "SERIES", "TTL_TRD_QNTY", "DELIV_QTY", "DELIV_PER")]
        else:
            for i, ln in enumerate(text.splitlines(), 1):
                f = [x.strip() for x in ln.split(",")]
                if f and f[0] == "20":
                    if len(f) >= 7 and f[1].isdigit():
                        f = f[:1] + f[2:]
                    if len(f) >= 6:
                        raw[i] = f[1:6]
                    elif len(f) == 4:
                        res["one_quantity_lines"] += 1
        g = by.get(rel)
        res["raw_rows"] += len(raw)
        res["clean_plus_quarantined"] += 0 if g is None else len(g)
        if g is None:
            continue
        for row in g.itertuples(index=False):
            r = raw.get(int(row.raw_line))
            if r is None:
                bad.append((rel, row.raw_line, "no raw row")); continue
            for v, (f, cv) in zip(r, (("symbol", row.symbol), ("series", row.series), ("traded_qty", row.traded_qty),
                                      ("deliverable_qty", row.deliverable_qty), ("deliverable_pct", row.deliverable_pct))):
                cs = "" if cv is None or (not isinstance(cv, str) and pd.isna(cv)) else str(cv)
                if f not in ("symbol", "series") and v.upper() in ("-", "") and cs == "":
                    ok = True
                else:
                    ok = None
                ok = ok if ok is not None else (v == cs) if f in ("symbol", "series") else ((num(v) is None and num(cs) is None) or
                                                                  (num(v) is not None and num(cs) is not None and abs(num(v) - num(cs)) < 1e-6))
                res["cells_compared"] += 1
                if not ok:
                    res["cells_different"] += 1
                    if len(bad) < 50:
                        bad.append((rel, row.raw_line, f"{f} differs"))
    res["duplicate_keys_in_clean"] = int(clean.duplicated(["date", "symbol", "series"]).sum())
    res["excel_rows_in_clean"] = int(clean.label.astype(str).str.contains(L_XLSX, regex=False).sum())
    du = f"{local}/delivery_unified/delivery_{y}.parquet"
    nu = pq.read_metadata(du).num_rows if os.path.exists(du) else None
    out = {"year": y, **res, "rows_reconcile": res["raw_rows"] == res["clean_plus_quarantined"], "clean_rows": len(clean),
           "quarantined_rows": len(quar), "delivery_unified_rows": nu, "delivery_unified_minus_clean": None if nu is None else nu - len(clean),
           "problems": len(bad), "schema": "|".join(f"{f.name}:{f.type}" for f in pq.read_schema(f"{local}/{OUT}/clean/delivery_clean_{y}.parquet")),
           "schema_matches_expected": pq.read_schema(f"{local}/{OUT}/clean/delivery_clean_{y}.parquet").remove_metadata().equals(schema())}
    os.makedirs("dv", exist_ok=True)
    json.dump(out, open(f"dv/validate_{y}.json", "w"), indent=1)
    pd.DataFrame(bad, columns=["source_path", "raw_line", "problem"]).to_csv(f"dv/validate_problems_{y}.csv", index=False)
    retry(api.create_commit, rid, repo_type="dataset", commit_message=f"phase 5 independent validation {y}",
          operations=[CommitOperationAdd(path_in_repo=f"{OUT}/validation/{n_}", path_or_fileobj=f"dv/{n_}")
                      for n_ in (f"validate_{y}.json", f"validate_problems_{y}.csv")])
    print(json.dumps(out))


def verify():
    """delivery_unified at the baseline revision vs main, every cell; only series missing -> 'NA' may differ."""
    import pyarrow.parquet as pq
    api, rid = hf_sync.api, hf_sync.repo_id()
    rows = []
    for y in range(2002, 2027):
        get = lambda rev: retry(hf_hub_download, rid, f"delivery_unified/delivery_{y}.parquet", repo_type="dataset",
                                revision=rev, token=api.token, cache_dir="/tmp/vv")
        try:
            b = get(BASE)
        except Exception:
            b = None
        a = get("main")
        tb, ta = (pq.read_table(b) if b else None), pq.read_table(a)
        rec = {"year": y, "sha256_before": sha(b) if b else "", "sha256_after": sha(a),
               "rows_before": tb.num_rows if tb else None, "rows_after": ta.num_rows,
               "schema_same": (tb.schema.remove_metadata() == ta.schema.remove_metadata()) if tb else None}
        if tb is not None and tb.num_rows == ta.num_rows:
            db, da = tb.to_pandas(), ta.to_pandas()
            restored = db.series.isna() & (da.series == "NA")
            same = pd.Series(True, index=db.index)
            for c in db.columns:
                eq = (db[c] == da[c]) | (db[c].isna() & da[c].isna())
                if c == "series":
                    eq = eq | restored
                same &= eq.fillna(False)
            rec.update({"series_NA_restored": int(restored.sum()), "rows_with_other_differences": int((~same).sum()),
                        "series_missing_before": int(db.series.isna().sum()), "series_missing_after": int(da.series.isna().sum())})
        try:
            lg = retry(hf_hub_download, rid, f"repair/03_output/correction_log/delivery_series_NA_{y}.csv", repo_type="dataset",
                       token=api.token, cache_dir="/tmp/vv")
            rec["correction_log_rows"] = len(pd.read_csv(lg))
        except Exception:
            rec["correction_log_rows"] = 0
        rows.append(rec)
    df = pd.DataFrame(rows)
    os.makedirs("vv", exist_ok=True)
    df.to_csv("vv/delivery_unified_before_after.csv", index=False)
    tot = {"years": len(df), "rows_unchanged_every_year": bool((df.rows_before.fillna(-1) == df.rows_after).all()),
           "schema_same_every_year": bool(df.schema_same.fillna(False).all()),
           "series_NA_restored": int(df.series_NA_restored.fillna(0).sum()),
           "rows_with_other_differences": int(df.rows_with_other_differences.fillna(0).sum()),
           "correction_log_rows": int(df.correction_log_rows.sum()),
           "files_changed": int((df.sha256_before != df.sha256_after).sum())}
    json.dump(tot, open("vv/summary.json", "w"), indent=1)
    retry(api.create_commit, rid, repo_type="dataset", commit_message="phase 5.1 delivery_unified before/after",
          operations=[CommitOperationAdd(path_in_repo=f"repair/05_delivery/verification/{n_}", path_or_fileobj=f"vv/{n_}")
                      for n_ in ("delivery_unified_before_after.csv", "summary.json")])
    print(json.dumps(tot))


def excel():
    import openpyxl
    api, rid = hf_sync.api, hf_sync.repo_id()
    p = retry(hf_hub_download, rid, "history/2022/delivery/delivery_20220808.csv.gz", repo_type="dataset", token=api.token, cache_dir="/tmp/x")
    cp = retry(hf_hub_download, rid, "history/2022/cm_bhav/cm_bhav_20220808.csv.zip", repo_type="dataset", token=api.token, cache_dir="/tmp/x")
    b = gzip.decompress(open(p, "rb").read())
    z = zipfile.ZipFile(io.BytesIO(b))
    rep = {"source_sha256": sha(p), "decompressed_sha256": hashlib.sha256(b).hexdigest(), "zip_members": z.namelist()[:20]}
    wb = openpyxl.load_workbook(io.BytesIO(b), read_only=True, data_only=True)
    rep["sheets"] = wb.sheetnames
    ws = wb[wb.sheetnames[0]]
    rows = [[("" if c is None else str(c)).strip() for c in r] for r in ws.iter_rows(values_only=True)]
    rep["sheet_rows"] = len(rows)
    rep["first_rows"] = [r[:16] for r in rows[:3]]
    hi = next((i for i, r in enumerate(rows) if r and r[0].upper() == "SYMBOL"), None)
    rep["header_row"] = None if hi is None else hi + 1
    if hi is not None:
        hdr = [h.strip() for h in rows[hi]]
        df = pd.DataFrame([r[:len(hdr)] for r in rows[hi + 1:] if any(r)], columns=hdr)
        df["sheet_row"] = range(hi + 2, hi + 2 + len(df))
        rep["data_rows"] = len(df)
        rep["columns"] = hdr
        rep["dates_in_file"] = sorted(set(df.get("DATE1", pd.Series(dtype=str))))[:5]
        for c in ("TTL_TRD_QNTY", "DELIV_QTY", "DELIV_PER"):
            if c in df:
                df[c + "_n"] = pd.to_numeric(df[c].str.replace(",", ""), errors="coerce")
        cm = unified.cm_rows(unified.raw(cp))
        cm["volume"] = pd.to_numeric(cm.volume, errors="coerce")
        m = df.merge(cm[["symbol", "series", "volume"]], left_on=["SYMBOL", "SERIES"], right_on=["symbol", "series"], how="left")
        rep["traded_equals_cm_volume_share"] = round(float((m.TTL_TRD_QNTY_n == m.volume).mean()), 4)
        dd = df.dropna(subset=["DELIV_QTY_n", "TTL_TRD_QNTY_n", "DELIV_PER_n"])
        dd = dd[dd.TTL_TRD_QNTY_n > 0]
        rep["pct_consistent_share"] = round(float((abs(dd.DELIV_QTY_n / dd.TTL_TRD_QNTY_n * 100 - dd.DELIV_PER_n) <= 0.01).mean()), 4) if len(dd) else None
        rep["flagged_symbols_present"] = {s: bool(((df.SYMBOL == s) & (df.SERIES == "EQ")).any()) for s in ("CREATIVEYE", "NORBTEAEXP", "TARAPUR")}
        os.makedirs("dx", exist_ok=True)
        df.drop(columns=[c for c in df.columns if c.endswith("_n")]).to_csv("dx/extracted_rows.csv", index=False)
    os.makedirs("dx", exist_ok=True)
    json.dump(rep, open("dx/report.json", "w"), indent=1, default=str)
    ops = [CommitOperationAdd(path_in_repo=f"repair/05_delivery/excel_20220808/{n_}", path_or_fileobj=f"dx/{n_}") for n_ in os.listdir("dx")]
    retry(api.create_commit, rid, repo_type="dataset", operations=ops, commit_message="phase 5 excel 2022-08-08 investigation")
    print(json.dumps({k: v for k, v in rep.items() if k not in ("first_rows", "zip_members")}, default=str))


def pct():
    """For each mismatch day: does that day's published % column match deliverable/traded of another day's file?"""
    api, rid = hf_sync.api, hf_sync.repo_id()
    local = retry(snapshot_download, rid, repo_type="dataset", token=api.token, local_dir="/tmp/pc",
                  allow_patterns=["history/2020/delivery/*", "history/2025/delivery/*", "history/2026/delivery/*",
                                  "data/2025/*/*/delivery.csv.gz", "data/2026/*/*/delivery.csv.gz", f"{RECON}/pct_all.csv"])
    pa_ = pd.read_csv(f"{local}/{RECON}/pct_all.csv", dtype=str, keep_default_na=False)
    days = pa_.date.value_counts()
    D = {}
    for y in (2020, 2025, 2026):
        for ymd, p, _ in unified.jobs_for("delivery", local, y):
            d = f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:]}"
            if is_xlsx(p):
                continue
            df, _ = parse(unified.raw(p), d, os.path.relpath(p, local))
            D[d] = df[["symbol", "series", "traded_qty", "deliverable_qty", "deliverable_pct"]]
    order = sorted(D)
    res = []
    for day, n in days.items():
        if day not in D or n < 50:
            res.append({"date": day, "records": int(n), "result": "single records, not tested"}); continue
        i = order.index(day)
        me = D[day]
        best = []
        for j in range(max(0, i - 10), min(len(order), i + 11)):
            o = D[order[j]].copy()
            o["exact"] = o.deliverable_qty / o.traded_qty * 100
            m = me.merge(o[["symbol", "series", "exact", "deliverable_pct"]], on=["symbol", "series"], suffixes=("", "_o"))
            best.append({"other_day": order[j],
                         "pct_matches_other_day_exact": round(float((abs(m.deliverable_pct - m.exact) <= 0.01).mean()), 4) if len(m) else None,
                         "pct_equals_other_day_published": round(float((m.deliverable_pct == m.deliverable_pct_o).mean()), 4) if len(m) else None})
        bdf = pd.DataFrame(best)
        top = bdf.sort_values("pct_matches_other_day_exact", ascending=False).iloc[0]
        res.append({"date": day, "records": int(n), "best_other_day": top.other_day,
                    "share_matching_best_other_day": top.pct_matches_other_day_exact,
                    "share_matching_own_day": float(bdf[bdf.other_day == day].pct_matches_other_day_exact.iloc[0]),
                    "detail": bdf.to_dict("records")})
    os.makedirs("dp", exist_ok=True)
    json.dump(res, open("dp/pct_other_day.json", "w"), indent=1, default=str)
    retry(api.create_commit, rid, repo_type="dataset", commit_message="phase 5 percentage investigation",
          operations=[CommitOperationAdd(path_in_repo="repair/05_delivery/pct_investigation/pct_other_day.json", path_or_fileobj="dp/pct_other_day.json")])
    print(json.dumps([{k: v for k, v in r.items() if k != "detail"} for r in res], default=str))


def summary():
    api, rid = hf_sync.api, hf_sync.repo_id()
    local = retry(snapshot_download, rid, repo_type="dataset", token=api.token, local_dir="/tmp/dsum",
                  allow_patterns=[f"{OUT}/years/*", f"{OUT}/validation/*", f"{RECON}/missing_all.csv",
                                  "repair/unresolved_register.csv", "history/2018/fii_stats/fii_stats_2018091[01]*"])
    bs = [json.load(open(f)) for f in sorted(glob.glob(f"{local}/{OUT}/years/build_*.json"))]
    vs = [json.load(open(f)) for f in sorted(glob.glob(f"{local}/{OUT}/validation/validate_*.json"))]
    cat = lambda pat: pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False) for f in sorted(glob.glob(f"{local}/{OUT}/{pat}"))
                                 if os.path.getsize(f) > 5], ignore_index=True)
    q = cat("years/quarantine_*.csv")
    files = cat("years/files_*.csv")
    os.makedirs("ds", exist_ok=True)
    keys = sorted({k for b in bs for k in b if k not in ("year", "missing_keys")})
    pd.DataFrame([{k: b.get(k, 0) for k in ["year"] + keys} for b in bs]).to_csv("ds/counts_by_year.csv", index=False)
    pd.DataFrame(vs).to_csv("ds/validation_by_year.csv", index=False)
    q.assign(correction_type="quarantine", change_to_values="none").to_csv("ds/quarantine_log.csv", index=False)
    q.groupby([q.date.str[:4].rename("year"), "quarantine_reason"]).size().rename("rows").reset_index().to_csv("ds/quarantine_by_year_reason.csv", index=False)
    # CM-side source omission labels
    m = pd.read_csv(f"{local}/{RECON}/missing_all.csv", dtype=str, keep_default_na=False)
    m["label"] = ""
    m.loc[m.phase3_class == "eligible_missing", "label"] = "documented_exception:source_omission"
    m.loc[(m.phase3_class == "delivery_file_problem") & m.date.str.startswith("2002") & m.outcome.str.startswith("absent_from_raw"), "label"] = "documented_exception:source_omission_early_2002"
    m.loc[m.date == "2022-08-08", "label"] = "documented_exception:source_omission"   # absent from the Excel file (approved 9 Dec)
    m.loc[m.outcome == "in_early_2002_unlabelled_table", "label"] = "unresolved_source_quantity_meaning (separate table)"
    m.to_csv("ds/cm_missing_delivery_labels.csv", index=False)
    # file-level quarantine
    fq = []
    for p, why in (("history/2021/delivery/delivery_20211104.csv.gz", "copy of 2021-11-03 (identical bytes; content dated 03-Nov-2021)"),
                   ("history/2018/fii_stats/fii_stats_20180910.xls.gz", "content dated 11-Sep-2018; identical to the 2018-09-11 file")):
        fp = f"{local}/{p}"
        fq.append({"path": p, "sha256": sha(fp) if os.path.exists(fp) else "", "reason": why, "status": "quarantined_reinstatable",
                   "original_file_changed": False, "decided": "2026-12-08"})
    pd.DataFrame(fq).to_csv("ds/file_quarantine.csv", index=False)
    open("ds/audit_history.md", "w").write(
        "# Phase 5 audit history\n\n- 2026-12-08: **Correction.** The Phase 3 report said fii_stats 2018-09-11 is a copy of 2018-09-10. "
        "Phase 5 found both files byte-identical and both dated 11-Sep-2018 inside, while neighbouring files carry their own dates. "
        "The incorrect file is therefore **2018-09-10**; it is quarantined and 2018-09-11 is kept.\n"
        "- 2026-12-08: delivery 2021-11-04 confirmed as a copy of 2021-11-03 and quarantined (2,094 rows) from the clean output.\n")
    reg = pd.read_csv(f"{local}/repair/unresolved_register.csv", dtype=str, keep_default_na=False)
    add = pd.DataFrame([
        {"issue_id": "P5-quarantine_copied_file", "phase": "5", "dataset": "delivery", "records": str((q.quarantine_reason == Q_DAYS["2021-11-04"]).sum()),
         "status": "quarantined", "label": "quarantine", "evidence": f"{OUT}/quarantine_log.csv", "decision": "Approved 8 Dec 2026", "next_step": "None; NSE's real 2021-11-04 file would be needed"},
        {"issue_id": "P5-quarantine_unexplained_daily_quantity_mismatch", "phase": "5", "dataset": "delivery",
         "records": str((q.quarantine_reason == "quarantine_unexplained_daily_quantity_mismatch").sum()), "status": "quarantined", "label": "quarantine",
         "evidence": f"{RECON}/qty_days_all.csv", "decision": "Approved 8 Dec 2026 (2019-06-17, 2019-06-18)", "next_step": "Explain the +6% traded quantity"},
        {"issue_id": "P5-quarantine_quantity_vs_cm", "phase": "5", "dataset": "delivery", "records": str((q.quarantine_reason == Q_REC).sum()),
         "status": "quarantined", "label": "quarantine", "evidence": f"{RECON}/qty_all.csv", "decision": "Approved 8 Dec 2026 (records only)", "next_step": "Second source"},
        {"issue_id": "P5-unresolved_percentage_mismatch", "phase": "5", "dataset": "delivery", "records": "4642", "status": "retained_unresolved",
         "label": L_PCT, "evidence": "repair/05_delivery/pct_investigation/", "decision": "Keep published %, exclude from verified-% research", "next_step": "Other-day match test"},
        {"issue_id": "P5-unresolved_pending_excel_reader", "phase": "5", "dataset": "delivery", "records": "3", "status": "closed",
         "label": "documented_exception:source_omission", "evidence": "repair/05_delivery/excel_20220808/",
         "decision": "Excel file read and validated; the 3 securities are absent (approved 9 Dec 2026)", "next_step": "None"},
        {"issue_id": "P5-file_quarantine_fii_stats_2018-09-10", "phase": "5", "dataset": "fii_stats", "records": "1 file", "status": "quarantined",
         "label": "quarantine", "evidence": f"{OUT}/file_quarantine.csv", "decision": "Approved 8 Dec 2026", "next_step": "None"},
    ])
    add["records_listed"], add["updated_utc"] = add.records, "2026-12-08"
    reg = pd.concat([reg[~reg.issue_id.isin(add.issue_id)], add], ignore_index=True)
    reg.to_csv("ds/unresolved_register.csv", index=False)
    tot = {"raw_rows": sum(b.get("raw_rows", 0) for b in bs), "clean_rows": sum(b.get("clean_rows", 0) for b in bs),
           "quarantined": len(q), "quarantine_by_reason": q.quarantine_reason.value_counts().astype(int).to_dict(),
           "one_quantity_lines_excluded": sum(b.get("raw_one_quantity_lines_excluded", 0) for b in bs),
           "excel_rows_added": sum(b.get("raw_excel_rows_added", 0) for b in bs),
           "raw_rows_csv_and_text_files": sum(b.get("raw_rows", 0) for b in bs) - sum(b.get("raw_excel_rows_added", 0) for b in bs),
           "clean_labels": {k[12:]: sum(b.get(k, 0) for b in bs) for k in keys if k.startswith("clean_label:")},
           "quarantined_labels": {k[18:]: sum(b.get(k, 0) for b in bs) for k in keys if k.startswith("quarantined_label:")},
           "files": len(files), "files_not_matching_reference": int((files.matches_reference == "False").sum()),
           "files_not_in_reference": int((files.matches_reference == "not_in_reference").sum()),
           "cm_side_labels": m.label.value_counts().astype(int).to_dict(),
           "validation": {"years": len(vs), "all_reconcile": all(v["rows_reconcile"] for v in vs),
                          "cells_compared": sum(v.get("cells_compared", 0) for v in vs), "cells_different": sum(v.get("cells_different", 0) for v in vs),
                          "problems": sum(v["problems"] for v in vs),
                          "delivery_unified_minus_clean": sum((v["delivery_unified_minus_clean"] or 0) for v in vs),
                          "duplicate_keys_in_clean": sum(v.get("duplicate_keys_in_clean", 0) for v in vs),
                          "excel_rows_in_workbook": sum(v.get("excel_rows_in_workbook", 0) for v in vs),
                          "excel_rows_in_clean": sum(v.get("excel_rows_in_clean", 0) for v in vs),
                          "schema_matches_expected_every_year": all(v.get("schema_matches_expected", False) for v in vs)}}
    json.dump(tot, open("ds/summary.json", "w"), indent=1)
    ops = [CommitOperationAdd(path_in_repo=f"{OUT}/{n_}", path_or_fileobj=f"ds/{n_}") for n_ in os.listdir("ds") if n_ != "unresolved_register.csv"]
    ops.append(CommitOperationAdd(path_in_repo="repair/unresolved_register.csv", path_or_fileobj="ds/unresolved_register.csv"))
    retry(api.create_commit, rid, repo_type="dataset", commit_message="phase 5 implementation summary", operations=ops)
    print(json.dumps(tot))


if __name__ == "__main__":
    a = sys.argv
    {"verify": verify, "excel": excel, "pct": pct, "summary": summary,
     "build": lambda: build(int(a[2])), "validate": lambda: validate(int(a[2]))}[a[1]]()
