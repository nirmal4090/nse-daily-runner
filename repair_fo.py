"""Phase 4: F&O validation (read-only). Each flagged record is traced to its raw row; nothing is changed.

  python repair_fo.py year 2010   OHLC, option-type and expiry checks for one year's flagged records
  python repair_fo.py summary     combine the years
Outputs go to repair/04_fo/ (one commit per job). Logs print counts only.
Correction types follow the owner's labels: reader_fix, source_verified_correction, schema_mapping_fix,
duplicate_removal, quarantine, documented_exception.
"""
import glob, hashlib, io, json, os, sys, time, zipfile
from collections import Counter
import pandas as pd
from huggingface_hub import hf_hub_download, snapshot_download, CommitOperationAdd
import hf_sync

UD = {"STF": "FUTSTK", "IDF": "FUTIDX", "STO": "OPTSTK", "IDO": "OPTIDX"}
FUT_RULE = ("close = NSE daily settlement price (last half-hour weighted average across exchanges; theoretical "
            "F=S*e^rt for illiquid contracts), which can lie outside the contract's own NSE high-low")
CLOSED = {"2005-07-28": "NSE closed (Mumbai floods); expiry held on the next session 2005-07-29",
          "2008-11-27": "NSE closed (Mumbai attacks); expiry held on the next session 2008-11-28"}


def retry(fn, *a, **k):
    for i in range(6):
        try:
            return fn(*a, **k)
        except Exception as e:
            if "429" not in str(e) or i == 5:
                raise
            time.sleep(90 * (i + 1))


def raw_text(p):
    b = open(p, "rb").read()
    if p.endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(b)) as z:
            b = z.read(z.namelist()[0])
    elif p.endswith(".gz"):
        import gzip
        b = gzip.decompress(b)
    return b.decode("latin-1")


def norm(text):
    df = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False, na_values=[""], skipinitialspace=True)
    df.columns = [c.strip() for c in df.columns]
    df = df.loc[:, [c for c in df.columns if c and not c.startswith("Unnamed")]]
    df["_line"] = df.index + 2
    if "FinInstrmTp" in df:
        g = lambda c: df.get(c)
        out = pd.DataFrame({"instr": df.FinInstrmTp.map(UD).fillna(df.FinInstrmTp), "symbol": g("TckrSymb"),
                            "expiry": g("XpryDt"), "strike": g("StrkPric"), "opt": g("OptnTp"), "open": g("OpnPric"),
                            "high": g("HghPric"), "low": g("LwPric"), "close": g("ClsPric"), "last": g("LastPric"),
                            "settle": g("SttlmPric"), "contracts": g("TtlTradgVol"), "ts": g("TradDt"), "_line": df._line})
    else:
        ot = "OPTION_TYP" if "OPTION_TYP" in df else "OPTIONTYPE"
        out = pd.DataFrame({"instr": df.INSTRUMENT, "symbol": df.SYMBOL, "expiry": df.EXPIRY_DT, "strike": df.get("STRIKE_PR"),
                            "opt": df.get(ot), "open": df.OPEN, "high": df.HIGH, "low": df.LOW, "close": df.CLOSE,
                            "last": None, "settle": df.get("SETTLE_PR"), "contracts": df.get("CONTRACTS"),
                            "ts": df.get("TIMESTAMP"), "_line": df._line})
    for c in out.columns:
        if out[c].dtype == object:
            out[c] = out[c].astype("string").str.strip()
    out["exp_iso"] = pd.to_datetime(out.expiry, errors="coerce", dayfirst=True, format="mixed").dt.strftime("%Y-%m-%d")
    for c in ("strike", "open", "high", "low", "close", "last", "settle", "contracts"):
        out[c] = pd.to_numeric(out[c].astype("string").str.replace(",", ""), errors="coerce")
    return out


def year(y):
    api, rid = hf_sync.api, hf_sync.repo_id()
    flg = pd.read_csv(retry(hf_hub_download, rid, "integrity_report/final/audit/flagged_records.csv", repo_type="dataset",
                            token=api.token), dtype=str, keep_default_na=False)
    fy = flg[(flg.dataset == "fo_bhav") & (flg.date.str[:4] == str(y))]
    ohlc = fy[fy.check == "ohlc_inconsistent"]
    opt = fy[fy.check == "invalid_option_type"]
    exp = fy[fy.check == "expiry_before_trade_date"]
    paths = set(ohlc.path) | set(exp.path) | (set(f"history/{y}/fo_bhav/*") if len(opt) else set())
    if y == 2002:
        paths |= {"history/2002/fo_bhav/fo_bhav_20020926.csv.zip"}
    res = {"ohlc": [], "opt_files": [], "expiry": []}
    if not paths:
        return save(y, res)
    local = retry(snapshot_download, rid, repo_type="dataset", token=api.token, local_dir=f"/tmp/f{y}", allow_patterns=sorted(paths))
    cache = {}

    def frame(p):
        if p not in cache:
            fp = os.path.join(local, p)
            b = open(fp, "rb").read()
            cache[p] = (hashlib.sha256(b).hexdigest(), norm(raw_text(fp)))
        return cache[p]

    # 4A OHLC
    for _, r in ohlc.iterrows():
        sha, df = frame(r.path)
        k = r.record_key.split("|")
        instr, sym, ex = k[0], k[1], k[2]
        m = df[(df.instr == instr) & (df.symbol == sym) & (df.exp_iso == ex)]
        if instr.startswith("OPT") and len(k) > 4:
            m = m[(m.strike - float(k[3])).abs() < 1e-6]
            # stock options were American until 2011 and NSE writes them CA/PA; the unified data maps them to CE/PE
            m = m[(m.opt.str.upper().str[0] == k[4][0]).fillna(False)]
        row = {"date": r.date, "source_file": r.path, "source_sha256": sha, "record_key": r.record_key}
        if len(m) != 1:
            row.update({"raw_line_no": "", "classification": "unresolved", "correction_type": "quarantine",
                        "reason": f"{len(m)} matching raw rows"})
            res["ohlc"].append(row); continue
        x = m.iloc[0]
        close_eq_settle = pd.notna(x.settle) and abs(x.close - x.settle) <= 0.005
        row.update({"raw_line_no": int(x._line), "raw_option_type": x.opt, "open": x.open, "high": x.high, "low": x.low, "close": x.close,
                    "settle": x.settle, "last": x["last"], "contracts": x.contracts, "close_equals_settle": close_eq_settle})
        if instr.startswith("FUT") and close_eq_settle:
            row.update({"classification": "legitimate_exception", "correction_type": "documented_exception", "reason": FUT_RULE})
        elif instr.startswith("FUT"):
            row.update({"classification": "unresolved", "correction_type": "quarantine",
                        "reason": "futures close differs from settle price and lies outside high-low"})
        else:
            row.update({"classification": "unresolved", "correction_type": "quarantine",
                        "reason": "option close outside high-low; no documented NSE rule found" +
                                  ("; close equals settle price" if close_eq_settle else "")})
        res["ohlc"].append(row)
    # 4B option type: per file, which option-type values appear on futures and on options
    if len(opt):
        for fp in sorted(glob.glob(f"{local}/history/{y}/fo_bhav/*")):
            p = os.path.relpath(fp, local)
            sha, df = frame(p)
            fut = df[df.instr.str.startswith("FUT", na=False)]
            op = df[df.instr.str.startswith("OPT", na=False)]
            res["opt_files"].append({"date": p[-16:-8], "source_file": p, "source_sha256": sha,
                                     "futures_rows": len(fut), "futures_opt_values": "|".join(f"{k}:{v}" for k, v in fut.opt.fillna("<empty>").value_counts().items()),
                                     "options_opt_values": "|".join(f"{k}:{v}" for k, v in op.opt.fillna("<empty>").value_counts().items())})
            cache.pop(p, None)
    # 4C expiry before trade date
    for (path, day), g in exp.groupby(["path", "date"]):
        sha, df = frame(path)
        exps = sorted(set(g.value.str.replace("expiry=", "")))
        for e in exps:
            rows = df[df.exp_iso == e]
            rec = {"date": day, "source_file": path, "source_sha256": sha, "expiry_label": e, "records": int((g.value == f"expiry={e}").sum()),
                   "rows_in_raw": len(rows), "rows_with_contracts": int((rows.contracts > 0).sum()),
                   "timestamps_in_file": "|".join(sorted(set(df.ts.dropna())))[:60]}
            if e in CLOSED:
                rec.update({"classification": "valid_holiday_adjusted", "correction_type": "documented_exception", "reason": CLOSED[e]})
            else:
                prev = f"history/{e[:4]}/fo_bhav/fo_bhav_{e.replace('-', '')}.csv.zip"
                same = None
                if os.path.exists(os.path.join(local, prev)):
                    s2, d2 = frame(prev)
                    same = s2 == sha
                    a = rows[["instr", "symbol", "exp_iso", "strike", "opt", "close", "settle", "contracts"]].reset_index(drop=True)
                    b = d2[d2.exp_iso == e][["instr", "symbol", "exp_iso", "strike", "opt", "close", "settle", "contracts"]].reset_index(drop=True)
                    rec["same_rows_as_expiry_day_file"] = len(a) == len(b) and a.equals(b)
                rec.update({"expiry_day_file_identical": same, "classification": "unresolved", "correction_type": "quarantine",
                            "reason": "expired contracts listed on the next session; NSE was open on the expiry day"})
            res["expiry"].append(rec)
    return save(y, res)


def save(y, res):
    os.makedirs("fo", exist_ok=True)
    ops = []
    for k, rows in res.items():
        n = f"fo/{k}_{y}.csv"
        pd.DataFrame(rows).to_csv(n, index=False)
        ops.append(CommitOperationAdd(path_in_repo=f"repair/04_fo/years/{k}_{y}.csv", path_or_fileobj=n))
    retry(hf_sync.api.create_commit, hf_sync.repo_id(), repo_type="dataset", operations=ops, commit_message=f"phase 4 F&O {y}")
    print(f"{y}: ohlc {len(res['ohlc'])}, option-type files {len(res['opt_files'])}, expiry groups {len(res['expiry'])}")


def summary():
    api, rid = hf_sync.api, hf_sync.repo_id()
    local = retry(snapshot_download, rid, repo_type="dataset", token=api.token, local_dir="/tmp/fs",
                  allow_patterns=["repair/04_fo/years/*", "integrity_report/final/audit/flagged_records.csv"])
    cat = lambda k: pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{local}/repair/04_fo/years/{k}_*.csv"))
                               if os.path.getsize(f) > 2], ignore_index=True)
    o, of, e = cat("ohlc"), cat("opt_files"), cat("expiry")
    flg = pd.read_csv(f"{local}/integrity_report/final/audit/flagged_records.csv", dtype=str, keep_default_na=False)
    ot = flg[flg.check == "invalid_option_type"]
    ins = flg[(flg.check == "invalid_instrument") & (flg.dataset == "fo_bhav")]
    os.makedirs("fs", exist_ok=True)
    o.to_csv("fs/fo_ohlc_validation.csv", index=False)
    of.to_csv("fs/fo_option_type_by_file.csv", index=False)
    e.to_csv("fs/fo_expiry_validation.csv", index=False)
    # option-type: FF only ever on futures rows, and the files using FF carry no XX for futures
    ff_files = of[of.futures_opt_values.fillna("").str.contains("FF:")]
    ff_mixed = ff_files[ff_files.futures_opt_values.str.contains("XX:")]
    ff_on_options = of[of.options_opt_values.fillna("").str.contains("FF:")]
    s = {
        "4A_ohlc": {"total": len(o), **o.groupby("classification").size().astype(int).to_dict(),
                    "by_instrument": o.record_key.str.split("|").str[0].value_counts().astype(int).to_dict(),
                    "by_correction_type": o.correction_type.value_counts().astype(int).to_dict()},
        "4B_option_type": {"total": len(ot), "FF": int(ot.value.str.endswith("=FF").sum()),
                           "UNDINT": int(ot.record_key.str.contains("UNDINT").sum()),
                           "instruments": ot.record_key.str.split("|").str[0].value_counts().astype(int).to_dict(),
                           "files_using_FF_for_futures": len(ff_files), "files_mixing_FF_and_XX": len(ff_mixed),
                           "files_with_FF_on_options": len(ff_on_options),
                           "invalid_instrument_lines": ins.value.value_counts().head(10).astype(int).to_dict()},
        "4C_expiry": {"total": int(e.records.sum()) if len(e) else 0,
                      "by_classification": e.groupby("classification").records.sum().astype(int).to_dict() if len(e) else {}},
    }
    json.dump(s, open("fs/summary.json", "w"), indent=1, default=str)
    api.create_commit(rid, repo_type="dataset", commit_message="phase 4 F&O summary",
                      operations=[CommitOperationAdd(path_in_repo=f"repair/04_fo/{n}", path_or_fileobj=f"fs/{n}")
                                  for n in ("fo_ohlc_validation.csv", "fo_option_type_by_file.csv", "fo_expiry_validation.csv", "summary.json")])
    print("summary:", json.dumps({k: {kk: vv for kk, vv in v.items() if not isinstance(vv, dict)} for k, v in s.items()}))


if __name__ == "__main__":
    {"year": lambda: year(int(sys.argv[2])), "summary": summary}[sys.argv[1]]()
