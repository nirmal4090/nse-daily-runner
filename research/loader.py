"""Phase 7A: versioned, fail-closed research loader.

Every read goes through an input lock (research/<version>/manifests/input_lock.json) that pins the HF revision and, per
file, SHA-256, bytes, rows, schema and date range, plus one research cutoff date. The loader:
  - refuses paths that are not in the approved layer (L1 files that still hold quarantined rows, unaudited datasets);
  - fails closed on: missing source, hash mismatch, schema change, duplicate keys, row-count change, stale derived
    series (cm_adjusted vs cm_unified), incompatible adjustment version, requests past the cutoff, and point-in-time
    references it cannot establish;
  - applies every quarantine from its log (CM spikes and Phase 3 OHLC rows, index exclusion lines, participant fields);
  - never changes a value: it removes quarantined rows, nulls quarantined fields, and adds labels;
  - records every check, warning, exclusion and override for the run manifest.
Integrity failures cannot be overridden. Restrictions (e.g. pre-2005 windows) can be acknowledged with a documented
override (reason, operator, version), which is written to the manifest.
"""
import csv, hashlib, io, json, os, time
from dataclasses import dataclass, asdict
import pandas as pd
from . import config as C


# ----------------------------------------------------------------------------------------------------- errors
class LoaderError(Exception):
    code = "loader_error"

    def __init__(self, msg, **detail):
        super().__init__(f"[{self.code}] {msg}")
        self.detail = detail


class MissingSource(LoaderError): code = "missing_source"
class HashMismatch(LoaderError): code = "hash_mismatch"
class SchemaChange(LoaderError): code = "schema_change"
class DuplicateKey(LoaderError): code = "duplicate_key"
class RowCountChange(LoaderError): code = "row_count"
class StaleDerived(LoaderError): code = "stale_derived"
class VersionIncompatible(LoaderError): code = "version_incompatible"
class AfterCutoff(LoaderError): code = "after_cutoff"
class RefusedPath(LoaderError): code = "refused_path"
class PITUnestablishable(LoaderError): code = "pit_unestablishable"
class Restricted(LoaderError): code = "restricted"
class Unenforceable(LoaderError): code = "unenforceable_restriction"


@dataclass(frozen=True)
class Override:
    check: str          # e.g. "restriction:OI-CA-001"
    reason: str
    operator: str
    version: str = C.RESEARCH_VERSION


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def schema_of(df):
    return {c: str(t) for c, t in df.dtypes.items()}


def arrow_schema(local):
    import pyarrow.parquet as pq
    return {f.name: str(f.type) for f in pq.read_schema(local)}


def dstr(s):
    return s.astype(str).str[:10]


# ----------------------------------------------------------------------------------------------------- loader
class ResearchLoader:
    def __init__(self, lock, fetch, overrides=(), run_id=None):
        """lock: dict (input_lock.json). fetch: callable(path, revision) -> local file path (raises on failure)."""
        self.lock = lock
        self.fetch = fetch
        self.cutoff = lock["cutoff_date"]
        self.revision = lock["hf_revision"]
        self.run_id = run_id or time.strftime("run-%Y%m%dT%H%M%SZ", time.gmtime())
        if lock.get("problems"):
            raise LoaderError(f"input lock has {len(lock['problems'])} unresolved problems; refusing to load")
        body = json.dumps({k: v for k, v in lock.items() if k != "lock_sha256"}, indent=1, sort_keys=True)
        if lock.get("lock_sha256") != hashlib.sha256(body.encode()).hexdigest():
            raise HashMismatch("input lock content does not match its lock_sha256")
        self.overrides = {o.check: o for o in overrides}
        for o in overrides:
            if o.check in C.NON_OVERRIDABLE or not o.reason or not o.operator:
                raise LoaderError(f"override not allowed or undocumented: {o.check}")
        self.checks, self.warnings, self.exclusions, self.used_overrides, self.files_read = [], [], [], [], {}
        self._cache = {}

    # -------------------------------------------------------------- bookkeeping
    def _check(self, name, ok, **detail):
        self.checks.append({"check": name, "passed": bool(ok), **detail})
        return ok

    def warn(self, issue_id, msg, **detail):
        w = {"issue_id": issue_id, "message": msg, **detail}
        if w not in self.warnings:
            self.warnings.append(w)

    OPERATIONS = ("source_row_exclusion", "price_row_quarantine", "field_nullification", "return_exclusion",
                  "multi_session_return_exclusion", "research_window_restriction")

    def exclude(self, dataset, reason, issue_id, rows, keys=None, operation=None):
        if operation not in self.OPERATIONS:
            raise ValueError(f"exclusion operation must be one of {self.OPERATIONS}")
        self.exclusions.append({"operation": operation, "dataset": dataset, "reason": reason, "issue_id": issue_id, "rows": int(rows),
                                "keys": keys if keys is not None and len(keys) <= 50 else None})

    def require(self, restriction, issue_id, msg):
        """A RESTRICTED condition: passes only with a documented override."""
        key = f"restriction:{issue_id}"
        if key in self.overrides:
            o = self.overrides[key]
            if asdict(o) not in self.used_overrides:
                self.used_overrides.append(asdict(o))
            self.warn(issue_id, f"restriction acknowledged by override: {msg}", operator=o.operator)
            rec = {"operation": "research_window_restriction", "dataset": "request", "reason": f"acknowledged:{msg}", "issue_id": issue_id,
                   "rows": 0, "keys": None, "operator": o.operator}
            if rec not in self.exclusions:
                self.exclusions.append(rec)
            return
        raise Restricted(f"{issue_id}: {msg} (needs an override with reason and operator)", issue_id=issue_id)

    # -------------------------------------------------------------- file level
    def _refuse(self, path):
        for p, why in C.REFUSED_FOR_RESEARCH.items():
            if path.startswith(p):
                raise RefusedPath(f"{path}: {why}", path=path)

    def file(self, path):
        """Verified local path of a locked file."""
        self._refuse(path)
        meta = self.lock["files"].get(path)
        if meta is None:
            raise MissingSource(f"{path} is not in the input lock", path=path)
        if path in self.files_read:
            return self.files_read[path]
        try:
            rev = meta.get("revision", self.revision)
            local = self.fetch(path, rev)
        except Exception as e:
            raise MissingSource(f"{path} could not be fetched at {meta.get('revision', self.revision)}: {type(e).__name__}", path=path)
        if not local or not os.path.exists(local):
            raise MissingSource(f"{path} missing locally", path=path)
        got = sha256(local)
        if not self._check("hash", got == meta["sha256"], path=path):
            raise HashMismatch(f"{path}: sha256 {got[:12]} != locked {meta['sha256'][:12]}", path=path)
        self.files_read[path] = local
        return local

    def _verify_frame(self, path, df, key):
        meta = self.lock["files"][path]
        if not self._check("schema", schema_of(df) == meta["schema"], path=path):
            raise SchemaChange(f"{path}: schema differs from lock", path=path,
                               added=sorted(set(df.columns) - set(meta["schema"])), removed=sorted(set(meta["schema"]) - set(df.columns)))
        if not self._check("rows", len(df) == meta["rows"], path=path):
            raise RowCountChange(f"{path}: {len(df)} rows, locked {meta['rows']}", path=path)
        if key:
            k = [c for c in key if c in df.columns]
            dup = int(df.duplicated(k).sum())
            if not self._check("unique_key", dup == 0, path=path, key=k, duplicates=dup):
                raise DuplicateKey(f"{path}: {dup} duplicate keys on {k}", path=path)

    def table(self, name):
        """A pinned reference / audit CSV (strings, no NA parsing)."""
        path = C.REFERENCE_FILES[name]
        if path in self._cache:
            return self._cache[path]
        df = pd.read_csv(self.file(path), dtype=str, keep_default_na=False, encoding=self.lock["files"][path].get("encoding", "utf-8"))
        self._verify_frame(path, df, None)
        self._cache[path] = df
        return df

    def _window(self, start, end):
        end = end or self.cutoff
        if end > self.cutoff:
            raise AfterCutoff(f"requested end {end} is after the research cutoff {self.cutoff}", end=end)
        return start or "2000-01-01", end

    def _years(self, ds, start, end):
        return [y for y in C.DATASETS[ds]["years"] if int(start[:4]) <= y <= int(end[:4])]

    def _parquet(self, ds, year, columns=None):
        """Schema (arrow) and row count are checked from the file itself; key uniqueness on the key columns."""
        import pyarrow.parquet as pq
        path = C.DATASETS[ds]["pattern"].format(year=year)
        local = self.file(path)
        meta = self.lock["files"][path]
        sch = arrow_schema(local)
        if not self._check("schema", sch == meta["schema"], path=path):
            raise SchemaChange(f"{path}: schema differs from lock", path=path,
                               added=sorted(set(sch) - set(meta["schema"])), removed=sorted(set(meta["schema"]) - set(sch)))
        key = C.DATASETS[ds]["key"]
        cols = None if columns is None else list(dict.fromkeys(list(columns) + [k for k in key if k in sch]))
        df = pq.read_table(local, columns=cols).to_pandas()
        if not self._check("rows", len(df) == meta["rows"], path=path):
            raise RowCountChange(f"{path}: {len(df)} rows, locked {meta['rows']}", path=path)
        dup = int(df.duplicated([k for k in key if k in df.columns]).sum())
        if not self._check("unique_key", dup == 0, path=path, duplicates=dup):
            raise DuplicateKey(f"{path}: {dup} duplicate keys on {key}", path=path)
        df["date"] = dstr(df["date"])
        after = df["date"] > self.cutoff
        if after.any():
            self.exclude(ds, "after_research_cutoff", "OI-PL-001", after.sum(), operation="research_window_restriction")
            df = df[~after]
        return df[columns] if columns else df

    # -------------------------------------------------------------- version / staleness
    def check_adjustment(self):
        if "adj_ok" in self._cache:
            return
        meta = json.load(open(self.file(C.DATASETS["cm_adjusted"]["meta"])))
        if not self._check("adjustment_version", meta.get("version") == C.ADJUSTMENT_VERSION and meta.get("parser_version") == C.PARSER_VERSION,
                           found=meta.get("version")):
            raise VersionIncompatible(f"cm_adjusted version {meta.get('version')} / {meta.get('parser_version')}; need {C.ADJUSTMENT_VERSION}")
        fpath = C.REFERENCE_FILES["adjustment_factors"]
        fa = self.table("adjustment_factors")
        if not self._check("factor_table_version", set(fa["version"]) == {C.ADJUSTMENT_VERSION} and set(fa["parser_version"]) == {C.PARSER_VERSION}):
            raise VersionIncompatible("adjustment_factors.csv carries another version")
        if not self._check("cm_adjusted_built_from_locked_factors", meta.get("factors_sha256") == self.lock["files"][fpath]["sha256"]):
            raise StaleDerived("cm_adjusted was built from a different factor table")
        for y, b in meta["built_from_cm_unified"].items():
            p = C.DATASETS["cm"]["pattern"].format(year=y)
            lk = self.lock["files"].get(p, {}).get("sha256")
            if lk is None:
                raise MissingSource(f"{p} (source of cm_adjusted {y}) is not in the input lock", path=p)
            if not self._check("cm_adjusted_fresh", lk == b["cm_unified_sha256"], year=y):
                raise StaleDerived(f"cm_adjusted {y} was built from cm_unified {b['cm_unified_sha256'][:12]}, locked {str(lk)[:12]}", year=y)
        self._cache["adj_ok"] = True

    # -------------------------------------------------------------- CM prices (7C)
    def cm(self, start=None, end=None, series=C.DEFAULT_SERIES, symbols=None):
        """Raw and Stage 1 adjusted prices, quarantines removed, labels attached. Never fills a missing value."""
        start, end = self._window(start, end)
        if start < "2005-01-01":
            self.require("pre_2005", "OI-CA-001", "window touches 2000-2004, where corporate-action history is incomplete")
        self.check_adjustment()
        out = []
        for y in self._years("cm_adjusted", start, end):
            a = self._parquet("cm_adjusted", y)
            raw = self._parquet("cm", y, ["date", "symbol", "series", "open", "high", "low", "close", "prev_close", "volume"])
            # raw columns inside cm_adjusted must equal the locked cm_unified file (cell by cell)
            m = a[["date", "symbol", "series", "open", "high", "low", "close", "prev_close", "volume"]].merge(
                raw, on=["date", "symbol", "series"], how="outer", suffixes=("", "_u"), indicator=True)
            same = (m["_merge"] == "both").all() and all(
                ((m[c] == m[c + "_u"]) | (m[c].isna() & m[c + "_u"].isna())).all() for c in ("open", "high", "low", "close", "prev_close", "volume"))
            if not self._check("cm_adjusted_raw_equals_cm_unified", same, year=y):
                raise StaleDerived(f"cm_adjusted {y} raw columns differ from cm_unified")
            out.append(a)
            self._cache.setdefault("sessions", set()).update(a.date.unique())
        df = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
        df = df[(df.date >= start) & (df.date <= end)]
        if series:
            df = df[df.series.isin(series)]
        if symbols is not None:
            df = df[df.symbol.isin(symbols)]
        df = self._cm_quarantine(df)
        df = self._cm_labels(df)
        cols = {"open": "raw_open", "high": "raw_high", "low": "raw_low", "close": "raw_close", "prev_close": "raw_prev_close",
                "adj_open": "adjusted_open", "adj_high": "adjusted_high", "adj_low": "adjusted_low", "adj_close": "adjusted_close",
                "adj_factor": "adjustment_factor"}
        df = df.rename(columns=cols)
        keep = ["date", "symbol", "series", "isin", "raw_open", "raw_high", "raw_low", "raw_close", "raw_prev_close", "volume",
                "value_rs", "adjusted_open", "adjusted_high", "adjusted_low", "adjusted_close", "adjustment_factor",
                "adjustment_version", "adjustment_coverage_status", "quality_flags"]
        self.warn("OI-CA-010", "Stage 1 price-return series: splits, bonuses and consolidations only; not total return")
        self.warn("OI-PL-007", "Prices carry no K1 return exclusions: compute returns with ResearchLoader.returns(), never from these prices")
        if C.REFERENCE_FILES["symbol_continuity"] not in self.lock["files"]:
            self.warn("OI-CA-014", "factor links outside approved continuity could not be checked: symbol_continuity is not in this lock")
            hit = []
        else:
            links = self.unapproved_factor_links()
            hit = sorted(set(df.symbol) & set(links.extra_symbol)) if len(df) else []
        if hit:
            self.warn("OI-CA-014", "adjusted prices of these symbols include factors of another symbol joined through a shared CM ISIN, "
                      "not through approved continuity", symbols=hit[:50], count=len(hit))
        return df[[c for c in keep if c in df.columns]].sort_values(["symbol", "series", "date"]).reset_index(drop=True)

    def unapproved_factor_links(self):
        """Factor rows whose apply_symbols include a symbol not linked by approved continuity (OI-CA-014)."""
        if "unapproved_links" not in self._cache:
            from . import pit
            self._cache["unapproved_links"] = pit.unapproved_factor_links(self.table("adjustment_factors"), self.table("symbol_continuity"))
        return self._cache["unapproved_links"]

    def _cm_quarantine(self, df):
        q = self.table("cm_spike_quarantine")[["date", "symbol", "series"]]
        r = self.table("register_records")
        r = r[r.issue_id == "P3-unresolved_cm_ohlc"]
        r = pd.DataFrame({"date": r.date, "symbol": r.contract_or_key.str.split("|").str[0], "series": r.contract_or_key.str.split("|").str[1]})
        for qq, reason, iid in ((q, "quarantine:unresolved_one_day_spike", "OI-CM-004"), (r, "quarantine:unresolved_cm_ohlc", "OI-CM-005")):
            k = df.merge(qq.drop_duplicates(), on=["date", "symbol", "series"], how="left", indicator=True)["_merge"].eq("both").values
            if k.any():
                self.exclude("cm", reason, iid, k.sum(), df.loc[k, ["date", "symbol", "series"]].astype(str).agg("|".join, axis=1).tolist(), operation="price_row_quarantine")
                df = df[~k]
        return df

    def _cm_labels(self, df):
        lab = self.table("cm_extreme_move_labels")[["date", "symbol", "series", "label"]]
        lab = lab[~lab.label.str.startswith("quarantine")]
        pc = self.table("prev_close_2001_07_02")[["date", "symbol", "series", "label"]]
        cand = self.table("candidate_unrecorded_ca")[["date", "symbol", "series"]].assign(label="candidate_unrecorded_ca")
        allf = pd.concat([lab, pc.assign(label="prev_close_base_2001_07_02"), cand]).groupby(["date", "symbol", "series"])["label"].agg(lambda s: ";".join(sorted(set(s)))).reset_index()
        df = df.merge(allf.rename(columns={"label": "quality_flags"}), on=["date", "symbol", "series"], how="left")
        df["quality_flags"] = df["quality_flags"].fillna("")
        noca = set(self.table("ca_coverage_by_symbol").query("no_ca_records == 'True'").symbol)
        fa = self.table("adjustment_factors")
        unapplied = set()
        for r in fa[fa.applied != "True"].itertuples():
            unapplied |= set((r.apply_symbols or r.symbol).split("|"))
        st = pd.Series("stage1_recorded_events_applied", index=df.index)
        st[df.symbol.isin(unapplied)] = "has_unapplied_stage1_event"
        st[df.symbol.isin(noca)] = "no_ca_record_for_symbol"
        st[df.date < "2005-01-01"] = "incomplete_pre_2005"
        df["adjustment_coverage_status"] = st
        return df

    # -------------------------------------------------------------- returns (7C + K1): the standard research return path
    def return_exclusion_events(self):
        """K1 events from the locked factor table, candidate list and continuity table (hash-checked by table())."""
        if "k1_events" not in self._cache:
            from . import pit
            fpath, cpath = C.REFERENCE_FILES["adjustment_factors"], C.REFERENCE_FILES["candidate_unrecorded_ca"]
            fa, cand, cont = self.table("adjustment_factors"), self.table("candidate_unrecorded_ca"), self.table("symbol_continuity")
            self._cache["k1_events"] = pit.return_exclusion_events(fa, cand, cont, self.lock["files"][fpath]["sha256"],
                                                                   self.lock["files"][cpath]["sha256"], fpath, cpath,
                                                                   isin_obs=self.k1_isin_observations())
        return self._cache["k1_events"]

    def k1_isin_observations(self):
        """K1-2 identity evidence: locked CM rows (date, symbol, series, isin) of the symbols 6C-2 joined to a K1 factor event
        through the event ISIN, for the event year and the years either side (hash-checked like every CM read)."""
        if "k1_isin_obs" not in self._cache:
            from . import pit
            cands = pit.shared_isin_candidates(self.table("adjustment_factors"), self.table("symbol_continuity"))
            syms = {c[0] for c in cands}
            years = sorted({y for c in cands for y in (int(c[1][:4]) - 1, int(c[1][:4]), int(c[1][:4]) + 1)}
                           & set(C.DATASETS["cm"]["years"]))
            parts = []
            for y in years:
                if C.DATASETS["cm"]["pattern"].format(year=y) not in self.lock["files"]:
                    continue
                d = self._parquet("cm", y, ["date", "symbol", "series", "isin"])
                parts.append(d[d.symbol.isin(syms)])
            self._cache["k1_isin_obs"] = (pd.concat(parts, ignore_index=True) if parts
                                          else pd.DataFrame(columns=["date", "symbol", "series", "isin"]))
        return self._cache["k1_isin_obs"]

    def returns(self, start=None, end=None, series=C.DEFAULT_SERIES, symbols=None, price_col="adjusted_close", universe=None):
        """Close-to-close returns with every K1 exclusion applied (no opt-out). universe: optional set of (date, symbol)
        pairs; rows outside it are dropped before returns are computed (e.g. index members on each date). Prices in the
        output are exactly the loader's cm() values. Every applied and every not-applicable exclusion goes to the manifest."""
        from . import pit
        if price_col not in ("adjusted_close", "raw_close"):
            raise Unenforceable(f"returns on {price_col} are not supported")
        px = self.cm(start, end, series=series, symbols=symbols)
        if universe is not None:
            keep = [(d, s) in universe for d, s in zip(px.date, px.symbol)]
            px = px[keep]
        sessions = sorted(self._cache.get("sessions", set()))
        ev = self.return_exclusion_events()
        r = pit.returns(px, sessions, price_col=price_col, exclusion_events=ev)
        hits = pit.interval_hits(r, ev)
        log = []
        if len(hits):
            for h in hits.sort_values(["event_id", "_row"]).to_dict("records"):
                rr = r.loc[h["_row"]]
                log.append({"event_id": h["event_id"], "issue_id": h["issue_id"], "symbol": rr.symbol, "series": rr.series,
                            "event_date": h["event_date"], "previous_observation_date": rr.prev_date, "return_end_date": rr.date,
                            "status": "applied", "return_status": rr.return_status})
        # events inside the window for requested symbols that no returned interval contains, or whose mapping is unknown
        lo, hi = (r.date.min(), r.date.max()) if len(r) else (None, None)
        if lo is not None:
            cand = ev[(ev.event_date > lo) & (ev.event_date <= hi) & ev.symbol.isin(set(r.symbol))]
            applied = {x["event_id"] for x in log}
            for e in cand.itertuples():
                if e.event_id in applied:
                    continue
                why = (e.mapping_status if e.mapping_status not in pit.APPLYING_MAPPINGS
                       else "no_returned_interval_contains_event (first observation in window, series not requested, or no row)")
                log.append({"event_id": e.event_id, "issue_id": e.issue_id, "symbol": e.symbol, "series": e.series, "event_date": e.event_date,
                            "previous_observation_date": None, "return_end_date": None, "status": "not_applied", "reason": why})
                if e.mapping_status == "mapping_unestablished":
                    self.warn(e.issue_id, f"exclusion for {e.symbol} not applied: symbol mapping to {e.event_symbol} not established", event_id=e.event_id)
                elif e.mapping_status.startswith(pit.SHARED_ISIN_UNVERIFIED):
                    self.warn(e.issue_id, f"exclusion for {e.symbol} not applied: shared ISIN with {e.event_symbol} not historically "
                              f"verified ({e.mapping_status.split(':', 1)[1]}); {e.mapping_evidence}", event_id=e.event_id)
        for iss in sorted({x["issue_id"] for x in log if x["status"] == "applied"}):
            k = [f"{x['symbol']}|{x['series']}|{x['previous_observation_date']}..{x['return_end_date']}" for x in log
                 if x["status"] == "applied" and x["issue_id"] == iss]
            self.exclude("cm", f"return_excluded:{iss}", iss, len(set(k)), sorted(set(k)), operation="return_exclusion")
        self.return_exclusion_log = getattr(self, "return_exclusion_log", []) + log
        self.warn("K1", pit.K1_RULE, rule_version=pit.K1_RULE_VERSION)
        return r

    def multi_session_return(self, r, symbol, series, start, end):
        """Compounded return over (start, end] from loader.returns() output. (None, reason) unless every component is usable;
        an exclusion caused by K1 is recorded in the manifest."""
        from . import pit
        w = r[(r.symbol == symbol) & (r.series == series) & (r.date > start) & (r.date <= end)]
        v = pit.multi_session_return(r, symbol, series, start, end)
        if v is not None:
            return v, "ok"
        bad = sorted(set(w.return_status) - {"ok"}) if len(w) else ["no_rows"]
        if any(b.startswith("excluded:") for b in bad):
            self.exclude("cm", "multi_session_component_excluded", ";".join(b for b in bad if b.startswith("excluded:")), 1,
                         [f"{symbol}|{series}|{start}..{end}"], operation="multi_session_return_exclusion")
        return None, ";".join(bad)

    # -------------------------------------------------------------- other datasets
    def fo(self, start=None, end=None, instruments=None, symbols=None, columns=None):
        start, end = self._window(start, end)
        out = []
        for y in self._years("fo", start, end):
            d = self._parquet("fo", y, columns)
            d = d[(d.date >= start) & (d.date <= end)]
            if instruments:
                d = d[d.instrument.isin(instruments)]
            if symbols is not None:
                d = d[d.symbol.isin(symbols)]
            out.append(d)
        self.warn("OI-FO-006", "futures 'close' is NSE's daily settlement price; option settle on untraded strikes is theoretical")
        return pd.concat(out, ignore_index=True) if out else pd.DataFrame()

    def delivery(self, start=None, end=None):
        start, end = self._window(start, end)
        out = [self._parquet("delivery", y) for y in self._years("delivery", start, end)]
        df = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
        df = df[(df.date >= start) & (df.date <= end)].copy()
        bad = df.label.astype(str).str.contains("unresolved_percentage_mismatch")
        if bad.any():
            df["deliverable_pct_published"] = df["deliverable_pct"]
            df.loc[bad, "deliverable_pct"] = None
            self.exclude("delivery", "field_nulled:unresolved_percentage_mismatch", "OI-DL-003", bad.sum(), operation="field_nullification")
        return df

    def participant(self, start=None, end=None):
        start, end = self._window(start, end)
        out = [self._parquet("participant", y) for y in self._years("participant", start, end)]
        df = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
        df = df[(df.date >= start) & (df.date <= end)].copy()
        q = self.table("participant_quarantine")
        q = q.assign(date=q.date.str[:4] + "-" + q.date.str[4:6] + "-" + q.date.str[6:8])
        for r in q.itertuples():
            m = (df.date == r.date) & (df.kind == r.kind)
            if r.quarantined_fields == "all":
                n = int(m.sum())
                df = df[~m]
                if n:
                    self.exclude("participant", r.label, "OI-PT-001", n, operation="source_row_exclusion")
            else:
                mm = m & (df.client_type.str.lower() == r.client_type.lower())
                for f in r.quarantined_fields.split("|"):
                    if f in df.columns and mm.any():
                        df.loc[mm, f] = None
                        self.exclude("participant", f"field_nulled:{r.label}:{f}", "OI-PT-001", mm.sum(), operation="field_nullification")
        return df

    def index(self, name, start=None, end=None):
        """Index levels from index_history with the 6A exclusion lines removed (by raw line number)."""
        start, end = self._window(start, end)
        path = C.DATASETS["index_history"]["pattern"].format(name=name)
        local = self.file(path)
        lines = open(local, encoding=self.lock["files"][path].get("encoding", "utf-8")).read().splitlines()
        ex = self.table("index_exclusions")
        drop = {int(x) for x in ex[ex.path == path].raw_line}
        keep = [ln for i, ln in enumerate(lines, 1) if i not in drop]
        if drop:
            self.exclude("index_history", "quarantine:index_history_scale_inconsistency", "OI-IDV-001", len(drop), operation="source_row_exclusion")
        df = pd.read_csv(io.StringIO("\n".join(keep)), dtype={"date": str})
        meta = self.lock["files"][path]
        if not self._check("schema_columns", list(df.columns) == list(meta["schema"]), path=path):
            raise SchemaChange(f"{path}: columns differ from lock", path=path)
        if not self._check("rows", len(df) == meta["rows"] - len(drop), path=path):
            raise RowCountChange(f"{path}: rows changed")
        if not self._check("unique_key", not df.date.duplicated().any(), path=path):
            raise DuplicateKey(f"{path}: duplicate dates")
        df = df[(df.date >= start) & (df.date <= end)]
        return df.reset_index(drop=True)

    def read_path(self, path):
        """Guard for ad hoc reads: refuses L1 / unaudited paths, then requires the path to be locked."""
        self._refuse(path)
        return self.file(path)

    # -------------------------------------------------------------- manifest
    def manifest(self):
        return {
            "run_id": self.run_id, "research_version": C.RESEARCH_VERSION, "hf_revision": self.revision,
            "cutoff_date": self.cutoff, "lock_sha256": self.lock.get("lock_sha256"),
            "adjustment_version": C.ADJUSTMENT_VERSION,
            "files_read": {p: self.lock["files"][p]["sha256"] for p in sorted(self.files_read)},
            "checks_run": len(self.checks), "checks_failed": [c for c in self.checks if not c["passed"]],
            "warnings": self.warnings, "exclusions": self.exclusions, "overrides": self.used_overrides,
            "exclusions_by_operation": {op: sum(e["rows"] for e in self.exclusions if e["operation"] == op) for op in self.OPERATIONS},
            "return_exclusion_log": getattr(self, "return_exclusion_log", []),
            "file_revisions": {p: self.lock["files"][p].get("revision", self.revision) for p in sorted(self.files_read)},
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
