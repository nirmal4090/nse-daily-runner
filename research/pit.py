"""Phase 7B-7F: point-in-time reference builders. Pure functions over DataFrames (no I/O), so they are testable offline.
Nothing here fills, interpolates or invents a date or value: unknown stays unknown and is labelled.
"""
import json
import numpy as np
import pandas as pd

UNKNOWN = None


# ============================================================================================ 7E security master
def security_master(continuity, cm_symbols):
    """Chain symbols linked by approved symbol changes (status linked:*) into one security_id.
    Ambiguous changes (102) are never joined: both sides stay separate securities, flagged.
    continuity: symbol_continuity.csv; cm_symbols: DataFrame symbol, first_date, last_date (CM EQ/BE/BZ observations)."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    links = continuity[continuity.status.str.startswith("linked")]
    for r in links.itertuples():
        a, b = find(r.old_symbol), find(r.new_symbol)
        if a != b:
            parent[b] = a
    amb = continuity[continuity.status.str.startswith("ambiguous")]
    amb_syms = set(amb.old_symbol) | set(amb.new_symbol)
    rows = []
    for r in cm_symbols.itertuples():
        root = find(r.symbol)
        rows.append({"symbol": r.symbol, "root": root, "first_cm_date": r.first_date, "last_cm_date": r.last_date})
    sm = pd.DataFrame(rows)
    # security id = root symbol + first date of the chain (stable, readable, not a market value)
    first = sm.groupby("root").first_cm_date.min()
    sm["security_id"] = sm.root.map(lambda x: f"SEC:{x}:{first.get(x, '')}")
    sm["mapping_status"] = np.where(sm.symbol.isin(amb_syms), "ambiguous_unresolved_not_joined",
                                    np.where(sm.groupby("root").symbol.transform("count") > 1, "linked", "single_symbol"))
    ev = {}
    for r in links.itertuples():
        ev[r.old_symbol] = ev.get(r.old_symbol, []) + [f"to {r.new_symbol} eff {r.effective_date} ({r.status.split(':', 1)[1]})"]
        ev[r.new_symbol] = ev.get(r.new_symbol, []) + [f"from {r.old_symbol} eff {r.effective_date} ({r.status.split(':', 1)[1]})"]
    sm["link_evidence"] = sm.symbol.map(lambda s: "; ".join(ev.get(s, [])) or None)
    sm["identity_basis"] = np.where(sm.first_cm_date < "2011-07-01", "symbol_based_pre_isin", "isin_available")
    return sm.drop(columns="root").sort_values(["security_id", "first_cm_date"]).reset_index(drop=True)


def symbol_spells(continuity, sm):
    """Symbol validity spells per security: a symbol is valid from its first CM observation (or the change's effective
    date for a new symbol) to the session before the next symbol's effective date. Dates come only from data."""
    eff = {}
    for r in continuity[continuity.status.str.startswith("linked")].itertuples():
        eff[r.new_symbol] = r.effective_date
    sp = sm.copy()
    sp["valid_from"] = sp.apply(lambda r: min(r.first_cm_date, eff[r.symbol]) if r.symbol in eff and eff[r.symbol] else r.first_cm_date, axis=1)
    sp = sp.sort_values(["security_id", "valid_from"])
    sp["valid_to"] = sp.groupby("security_id").valid_from.shift(-1)
    sp["valid_to_rule"] = np.where(sp.valid_to.isna(), "last_cm_observation", "next_symbol_effective_date_exclusive")
    sp["valid_to"] = sp.valid_to.fillna(sp.last_cm_date)
    return sp[["security_id", "symbol", "valid_from", "valid_to", "valid_to_rule", "mapping_status", "link_evidence"]]


def resolve(spells, symbol, as_of):
    """As-of resolver: security_id for a symbol on a date, using only spells valid on that date. None if unknown."""
    m = spells[(spells.symbol == symbol) & (spells.valid_from <= as_of) &
               (((spells.valid_to_rule == "last_cm_observation") & (spells.valid_to >= as_of)) |
                ((spells.valid_to_rule != "last_cm_observation") & (spells.valid_to > as_of)))]
    return None if m.empty else m.iloc[0].security_id


def symbol_on(spells, security_id, as_of):
    m = spells[(spells.security_id == security_id) & (spells.valid_from <= as_of)]
    return None if m.empty else m.sort_values("valid_from").iloc[-1].symbol


# ============================================================================================ 7B universe
def cm_universe(obs, sessions, quarantined, delisted, renamed_from):
    """Daily status for every (symbol, series) between its first and last CM observation, plus edge spells.
    obs: DataFrame date, symbol, series (rows present in CM, before quarantine); sessions: sorted list of sessions;
    quarantined: set of (date, symbol, series); delisted: dict symbol -> NSE delisting date text (may be unparsed);
    renamed_from: set of old symbols with an approved link to a new symbol.
    Statuses (in-life): traded / quarantined_row / absent_traded_other_series / absent_unknown_reason.
    Edge spells: before_first_observation (listing date unknown) / after_last_observation with an end reason."""
    s_idx = {d: i for i, d in enumerate(sessions)}
    obs = obs.assign(i=obs.date.map(s_idx))
    other = {k: v for k, v in obs.groupby(["date", "symbol"]).series.agg(set).items()}
    daily, spells = [], []
    for (sym, ser), g in obs.groupby(["symbol", "series"]):
        idx = np.sort(g.i.values)
        lo, hi = idx[0], idx[-1]
        present = set(idx)
        for i in range(lo, hi + 1):
            d = sessions[i]
            if i in present:
                st = "quarantined_row" if (d, sym, ser) in quarantined else "traded"
            elif other.get((d, sym)):
                st = "absent_traded_other_series"
            else:
                st = "absent_unknown_reason"
            if st != "traded":
                daily.append((d, sym, ser, st))
        if sym in renamed_from:
            end = "renamed_continues_under_new_symbol"
        elif sym in delisted:
            end = "nse_delisted_list"
        elif hi == len(sessions) - 1:
            end = "observed_on_last_session"
        else:
            end = "ended_reason_unknown"
        spells.append({"symbol": sym, "series": ser, "first_observed": sessions[lo], "last_observed": sessions[hi],
                       "sessions_in_life": int(hi - lo + 1), "sessions_traded": len(present),
                       "listing_date": None, "listing_date_rule": "unknown: first observation is not a listing date",
                       "end_reason": end, "nse_delisted_date_text": delisted.get(sym)})
    nd = pd.DataFrame(daily, columns=["date", "symbol", "series", "status"])
    return pd.DataFrame(spells), nd


# ============================================================================================ 7B index membership
def membership_table(mem, sessions):
    """Nifty 50 spells in the Phase 7 field layout. Effective and announcement dates stay separate."""
    nxt = {sessions[i]: sessions[i + 1] for i in range(len(sessions) - 1)}
    t = pd.DataFrame({
        "index_name": mem["index"], "symbol": mem.symbol, "isin": mem["isin"],
        "membership_start_date": mem.effective_start,
        "membership_end_date": mem.effective_end_exclusive.replace("", None),
        "membership_end_rule": np.where(mem.effective_end_exclusive == "", "open (member at cutoff)", "exclusive: first session not a member"),
        "announcement_date": mem.start_announcement_date.replace("", None),
        "effective_date": np.where(mem.start_event == "coverage_start", None, mem.effective_start),
        "available_for_backtest_from": mem.available_for_backtest_from.replace("", None),
        "end_announcement_date": mem.end_announcement_date.replace("", None),
        "end_available_for_backtest_from": mem.end_information_available_session.replace("", None),
        "source_document": mem.start_release_pdf.replace("", None),
        "source_hash": mem.start_release_sha256.replace("", None),
        "end_source_document": mem.end_release_pdf.replace("", None),
        "end_source_hash": mem.end_release_sha256.replace("", None),
        "revision_reference": (mem.start_revision_pdf + "|" + mem.end_revision_pdf).str.strip("|").replace("", None),
        "verification_status": mem.validation_status,
        "start_event": mem.start_event, "renamed_from_or_to": mem.renamed_from_or_to.replace("", None),
    })
    return t


def members_on(t, d):
    """Effective members on session d (end exclusive)."""
    return set(t[(t.membership_start_date <= d) & (t.membership_end_date.isna() | (t.membership_end_date > d))].symbol)


def known_members(t, d):
    """Membership a researcher could know at the close of d: starts announced and available by d count, and ends
    only count once available. Before coverage start the answer is unknown (raise)."""
    if d < t.membership_start_date.min():
        raise ValueError("before membership coverage")
    started = t[(t.membership_start_date <= d) | (t.available_for_backtest_from.notna() & (t.available_for_backtest_from <= d))]
    ended = started[started.membership_end_date.notna() & (started.membership_end_date <= d)]
    return set(started.symbol) - set(ended.symbol)


# ============================================================================================ 7D corporate-action events
STAGE1_STATUS = [("applied", "applied"), ("not_applied:held_pending_review", "held"), ("not_applied:boundary_inconsistent", "rejected_boundary"),
                 ("not_applied:no_cm_prices_around_ex_date", "no_prices"), ("not_applied:unparsed:bonus", "non_equity"),
                 ("not_applied:unparsed", "unparsed")]


def ca_events(cls, factors, retrieval_date):
    """All 43,060 NSE corporate-action records as an event table with separate date fields. Stage 1 status and factor
    are joined from the 6C-2 factor table. Unknown dates stay empty: no announcement or availability timestamp exists."""
    ev = cls.rename(columns={"exDate": "ex_date_text", "subject": "nse_subject"}).copy()
    ev["ex_date"] = pd.to_datetime(ev.ex_date_text, format="%d-%b-%Y", errors="coerce").dt.strftime("%Y-%m-%d")
    ev["event_id"] = "CA:" + ev.nse_row.astype(str)
    ev["announcement_date"] = None
    ev["announcement_timestamp"] = None
    ev["available_date"] = None
    ev["available_timestamp"] = None
    ev["availability_rule"] = "unknown before ex_date (no announcement date in source); usable only on or after ex_date"
    ev["source_retrieval_date"] = retrieval_date
    ev["stage1_in_scope"] = ev.v2_in_scope == "True"
    f = factors.copy()
    f["stage1_status"] = None
    for pre, lab in STAGE1_STATUS:
        f.loc[f.stage1_status.isna() & f.status.str.startswith(pre), "stage1_status"] = lab
    f = f[["symbol", "ex_date", "isin", "record_date", "factor", "status", "stage1_status", "applied", "apply_symbols",
           "ex_session", "version", "parser_version"]].rename(columns={"status": "factor_status", "ex_session": "effective_date",
                                                                        "version": "factor_version"})
    ev = ev.merge(f, on=["symbol", "ex_date"], how="left", suffixes=("", "_f"))
    ev["record_date"] = ev.record_date.where(ev.record_date.notna() & (ev.record_date != ""), None)
    ev.loc[ev.stage1_in_scope & ev.stage1_status.isna(), "stage1_status"] = "in_scope_no_factor_row"
    cols = ["event_id", "symbol", "isin", "nse_subject", "stage1_in_scope", "stage1_status", "factor", "factor_status",
            "factor_version", "parser_version", "applied", "apply_symbols", "announcement_date", "announcement_timestamp",
            "available_date", "available_timestamp", "availability_rule", "ex_date", "record_date", "effective_date",
            "source_retrieval_date", "v2_components", "v2_reason"]
    return ev[[c for c in cols if c in ev.columns]]


def events_known_as_of(ev, d):
    """Events a researcher may use at the close of d: only those with ex_date <= d (announcement unknown)."""
    return ev[ev.ex_date.notna() & (ev.ex_date <= d)]


def factor_product(factors, sym_dates):
    """Independent recomputation of the Stage 1 cumulative factor: product of applied factors with
    effective (ex) session > row date, over apply_symbols. sym_dates: DataFrame symbol, date."""
    f = factors[factors.applied == "True"]
    ev = {}
    for r in f.itertuples():
        for s in r.apply_symbols.split("|"):
            ev.setdefault(s, []).append((r.ex_session, float(r.factor)))
    out = np.ones(len(sym_dates))
    sy, dt = sym_dates.symbol.values.astype(str), sym_dates.date.values.astype(str)
    order = np.argsort(sy, kind="stable")
    ss = sy[order]
    uniq, starts = np.unique(ss, return_index=True)
    ends = np.append(starts[1:], len(ss))
    for s, a, b in zip(uniq, starts, ends):
        lst = ev.get(s)
        if not lst:
            continue
        idx = order[a:b]
        d = dt[idx]
        f = np.ones(len(idx))
        for xs, fv in lst:
            f[d < xs] *= fv
        out[idx] = f
    return out


# ============================================================================================ 7C returns
def returns(px, sessions, price_col="adjusted_close", excluded_event_dates=None):
    """Close-to-close returns per (symbol, series). A return is computed only between consecutive observed rows;
    gap_sessions counts sessions skipped. return_status explains every non-usable return. Missing is never 0."""
    s_idx = {d: i for i, d in enumerate(sessions)}
    px = px.sort_values(["symbol", "series", "date"]).copy()
    px["_i"] = px.date.map(s_idx)
    g = px.groupby(["symbol", "series"], sort=False)
    prev_p, prev_i, prev_d = g[price_col].shift(1), g["_i"].shift(1), g["date"].shift(1)
    px["prev_date"] = prev_d
    px["gap_sessions"] = (px._i - prev_i - 1).astype("Int64")
    px["ret"] = px[price_col] / prev_p - 1
    st = pd.Series("ok", index=px.index)
    st[prev_p.isna()] = "first_observation"
    st[(px.gap_sessions > 0).fillna(False)] = "gap_missing_sessions"
    st[px[price_col].isna() | (prev_p.isna() & ~prev_d.isna())] = "missing_price"
    if excluded_event_dates is not None and len(excluded_event_dates):
        e = excluded_event_dates[["symbol", "date", "reason"]].drop_duplicates(["symbol", "date"])
        k = px[["symbol", "date"]].merge(e, on=["symbol", "date"], how="left")["reason"].values
        hit = pd.notna(k) & (st.values == "ok")
        st[hit] = ["excluded:" + str(x) for x in k[hit]]
    px["return_status"] = st
    px.loc[st != "ok", "ret"] = np.nan
    return px.drop(columns="_i")


def multi_session_return(r, symbol, series, start, end):
    """Compounded return over (start, end]; None unless every daily return in the window is usable."""
    w = r[(r.symbol == symbol) & (r.series == series) & (r.date > start) & (r.date <= end)]
    if w.empty or (w.return_status != "ok").any():
        return None
    return float(np.prod(1 + w.ret.values) - 1)


# ============================================================================================ 7F F&O reference
LOT_STATUS = {"verified_published": "verified_published", "derived_unverified": "derived_unverified"}
EXPIRY_CATEGORY = {"expiry_is_trading_session": "published", "holiday_expiry_label": "holiday_adjusted",
                   "closure_adjusted_expiry": "closure_adjusted", "expiry_redated": "re_dated",
                   "ended_early_no_successor": "unresolved", "future_expiry": "not_yet_checkable"}


def expiry_table(exp, early):
    e = exp.copy()
    e["expiry_category"] = e.primary_outcome.map(EXPIRY_CATEGORY).fillna("unresolved")
    sc = set(early[early.label == "documented_exception:symbol_change_contract_ended"].symbol)
    m = (e.primary_outcome == "ended_early_no_successor") & e.symbol.isin(sc)
    e.loc[m, "expiry_category"] = "ended_early_symbol_change"
    e["effective_last_session"] = e.last_seen
    return e


def lot_on(lots, symbol, expiry, instrument, d):
    """Lot in force for a contract on d: the range containing d. Never a later (current) lot. None if unavailable."""
    m = lots[(lots.symbol == symbol) & (lots.expiry == expiry) & (lots.instrument == instrument) & (lots.from_date <= d) & (lots.to_date >= d)]
    if m.empty:
        return None, "unavailable"
    if m.lot_size.nunique() > 1:
        return None, "unresolved"
    r = m.iloc[0]
    return int(float(r.lot_size)), LOT_STATUS.get(r.verification_status, "unresolved")


def eligibility_spells(fut_dates, sessions, max_gap=0):
    """F&O stock eligibility spells from observed FUTSTK sessions per symbol (source: bhavcopy observation, not circulars).
    A spell breaks when a session passes with no FUTSTK row for the symbol."""
    s_idx = {d: i for i, d in enumerate(sessions)}
    out = []
    for sym, g in fut_dates.groupby("symbol"):
        idx = np.sort(np.unique(g.date.map(s_idx).dropna().astype(int).values))
        start = prev = idx[0]
        for i in idx[1:]:
            if i - prev > 1 + max_gap:
                out.append((sym, sessions[start], sessions[prev]))
                start = i
            prev = i
        out.append((sym, sessions[start], sessions[prev]))
    sp = pd.DataFrame(out, columns=["symbol", "first_session", "last_session"])
    sp["source"] = "observed_futstk_rows"
    sp["announcement_date"] = None
    sp["available_for_signal_from"] = sp.first_session
    return sp
