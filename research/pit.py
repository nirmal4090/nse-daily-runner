"""Phase 7B-7F: point-in-time reference builders. Pure functions over DataFrames (no I/O), so they are testable offline.
Nothing here fills, interpolates or invents a date or value: unknown stays unknown and is labelled.
"""
import json
import re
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
def returns(px, sessions, price_col="adjusted_close", excluded_event_dates=None, exclusion_events=None):
    """Close-to-close returns per (symbol, series). A return is computed only between consecutive observed rows;
    gap_sessions counts sessions skipped. return_status explains every non-usable return. Missing is never 0.
    Low-level function: research code must use ResearchLoader.returns(), which always passes the K1 exclusion events.
    exclusion_events: output of return_exclusion_events(); a return is excluded when its interval (prev_date, date]
    contains an event date of the same symbol (series '*' = every series of the symbol)."""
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
    px["return_exclusions"] = ""
    if exclusion_events is not None and len(exclusion_events):
        hits = interval_hits(px, exclusion_events)
        if len(hits):
            ids = hits.groupby("_row").event_id.agg(lambda x: ";".join(sorted(set(x))))
            iss = hits.groupby("_row").issue_id.agg(lambda x: ";".join(sorted(set(x))))
            px.loc[ids.index, "return_exclusions"] = ids.values
            ok = st.loc[iss.index] == "ok"
            st.loc[iss.index[ok.values]] = ["excluded:" + v for v in iss[ok.values].values]
    px["return_status"] = st
    px.loc[st != "ok", "ret"] = np.nan
    return px.drop(columns="_i")


def interval_hits(r, events):
    """(return row, event) pairs where the event date lies in the return interval (prev_date, date] of the same symbol
    and series ('*' = any series). Only events whose mapping is in APPLYING_MAPPINGS are applied."""
    ev = events[events.mapping_status.isin(APPLYING_MAPPINGS)][["event_id", "issue_id", "symbol", "series", "event_date"]]
    rr = pd.DataFrame({"_row": r.index, "symbol": r.symbol.values, "rseries": r.series.values, "date": r.date.values,
                       "prev_date": r.prev_date.values})
    rr = rr[rr.symbol.isin(set(ev.symbol)) & rr.prev_date.notna()]
    if rr.empty:
        return rr.assign(event_id=[], issue_id=[], event_date=[])
    m = rr.merge(ev, on="symbol")
    m = m[((m.series == "*") | (m.series == m.rseries)) & (m.prev_date < m.event_date) & (m.event_date <= m.date)]
    return m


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


# ============================================================================================ 7C K1 return exclusions
# K1 rule versions. K1-1 (7-1.1): factor events exclude returns of the event symbol and of symbols linked to it by approved
# continuity. K1-2 (7-1.2, approved by Nirmal 2026-12-11): also of an apply_symbol that 6C-2 joined to the event through a
# shared CM ISIN, when that exact ISIN is historically valid for the symbol at the event (its CM rows on the last observation
# before and the first observation on/after the event date carry exactly the event ISIN). Mapping status
# shared_isin_not_continuous; histories are never joined. If validity cannot be established the exclusion is not propagated
# and a warning is recorded. There is no user option: the loader always uses K1_RULE_VERSION; K1-1 is kept only so the
# two rules can be reconciled on the same inputs.
K1_RULES = ("K1-1", "K1-2")
K1_RULE_VERSION = "K1-2"
SHARED_ISIN_VALID = "shared_isin_not_continuous"
SHARED_ISIN_UNVERIFIED = "shared_isin_unverified"          # prefix; the reason follows after ':'
APPLYING_MAPPINGS = ("event_symbol", "linked_by_approved_continuity", SHARED_ISIN_VALID)
ISIN_RX = re.compile(r"^IN[A-Z0-9]{9}[0-9]$")


def shared_isin_validity(symbol, event_date, isin, isin_obs):
    """(mapping_status, evidence) for a symbol that 6C-2 joined to a factor event only through the event ISIN.
    isin_obs: date, symbol, isin rows of the CM file (any series). Valid only when the event ISIN is an exact 12-character
    ISIN and the symbol's CM rows carry exactly that ISIN (and no other) on its last observation before the event date and
    on its first observation on/after it."""
    isin = str(isin or "").strip()
    if not ISIN_RX.match(isin):
        return f"{SHARED_ISIN_UNVERIFIED}:event_isin_not_exact", f"event ISIN '{isin}' is not a 12-character ISIN"
    if isin_obs is None:
        return f"{SHARED_ISIN_UNVERIFIED}:no_cm_isin_evidence", "CM ISIN observations not available"
    o = isin_obs[isin_obs.symbol == symbol]
    before, after = o[o.date < event_date], o[o.date >= event_date]
    if before.empty or after.empty:
        return (f"{SHARED_ISIN_UNVERIFIED}:no_observation_around_event",
                f"{symbol}: CM rows before {event_date}: {len(before)}, on/after: {len(after)} (in the years read)")
    days = []
    for d in (before.date.max(), after.date.min()):
        vals = sorted({str(x).strip() for x in o[o.date == d]["isin"].fillna("")})
        days.append((d, vals))
    ev = "; ".join(f"{symbol} CM ISIN on {d}: {'|'.join(v) or '(empty)'}" for d, v in days)
    if any(v == [""] or not [x for x in v if x] for d, v in days):
        return f"{SHARED_ISIN_UNVERIFIED}:isin_missing_in_cm", ev
    if all(v == [isin] for d, v in days):
        return SHARED_ISIN_VALID, ev + f"; equals event ISIN {isin}"
    return f"{SHARED_ISIN_UNVERIFIED}:isin_differs_at_event", ev + f"; event ISIN {isin}"


def shared_isin_candidates(factors, continuity):
    """(symbol, event_date, isin) for every K1 factor event whose apply_symbols hold a symbol not linked by approved continuity
    while the factor row has an ISIN: the symbols whose CM ISIN history K1-2 must read."""
    root = linked_root(continuity)
    out = []
    for issue, pat, why in K1_FACTOR_ISSUES:
        for r in factors[factors.status.astype(str).str.contains(pat, regex=True)].to_dict("records"):
            if not str(r.get("isin") or "").strip():
                continue
            ev_date = str(r.get("ex_session") or "") or str(r["ex_date"])
            for sym in str(r.get("apply_symbols") or "").split("|"):
                if sym and sym != r["symbol"] and root(sym) != root(r["symbol"]):
                    out.append((sym, ev_date, str(r["isin"]).strip()))
    return sorted(set(out))


# (issue, factor-table status pattern, reason) -- the selectors are the register's own selectors for these issues
K1_FACTOR_ISSUES = (
    ("OI-CA-002", r"^not_applied:held_pending_review", "held_event"),
    ("OI-CA-003", r"^not_applied:boundary_inconsistent", "boundary_rejected_event"),
    ("OI-CA-004", r"^not_applied:unparsed:(?:no_stage1_ratio_in_text|fv_change_values_not_found|spl_abbreviation_without_face_values)",
     "unparsed_event"),
)
K1_RULE = ("A daily close-to-close return is excluded when its interval (previous observation, this observation] contains the "
           "event date for the same symbol. Factor-table events (held, boundary-rejected, unparsed) apply to every requested series "
           "of the event symbol and of the other symbols in its apply_symbols: those linked by approved continuity and (K1-2) those "
           "6C-2 joined through a shared CM ISIN that is historically valid for the symbol at the event (exact ISIN on its CM rows "
           "on the last observation before and the first on/after the event; mapping shared_isin_not_continuous; otherwise not "
           "propagated and warned); histories are never joined; event date = ex_session, or "
           "ex_date where no ex_session exists. Candidate unrecorded events (OI-CA-009) apply only to the registered symbol and "
           "series; event date = the candidate date. Multi-session returns are unusable when any component is excluded. "
           "Prices are never changed or removed.")


def linked_root(continuity):
    """Root symbol per approved continuity chain (status linked:*). Ambiguous pairs are never joined."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    if continuity is not None and len(continuity):
        for r in continuity[continuity.status.str.startswith("linked")].itertuples():
            a, b = find(r.old_symbol), find(r.new_symbol)
            if a != b:
                parent[max(a, b)] = min(a, b)
    return find


def return_exclusion_events(factors, candidates, continuity, factors_sha=None, candidates_sha=None,
                            factors_path="repair/06c/adjustment_factors.csv",
                            candidates_path="repair/06c/candidate_unrecorded_corporate_actions.csv", rule=None, isin_obs=None):
    """K1 event list (one row per event x affected symbol). Deterministic: sorted, ids built from content.
    rule: K1_RULE_VERSION unless reconciling rules. isin_obs: CM (date, symbol, isin) rows for shared_isin_candidates()."""
    rule = rule or K1_RULE_VERSION
    if rule not in K1_RULES:
        raise ValueError(f"unknown K1 rule {rule}")
    root = linked_root(continuity)
    rows = []
    for issue, pat, why in K1_FACTOR_ISSUES:
        sub = factors[factors.status.astype(str).str.contains(pat, regex=True)]
        for r in sub.to_dict("records"):
            exs = str(r.get("ex_session") or "")
            ev_date = exs or str(r["ex_date"])
            syms = [x for x in str(r.get("apply_symbols") or r["symbol"]).split("|") if x]
            for sym in sorted(set(syms) | {r["symbol"]}):
                mev = ""
                if sym == r["symbol"]:
                    ms = "event_symbol"
                elif root(sym) == root(r["symbol"]):
                    ms = "linked_by_approved_continuity"
                elif rule == "K1-2" and str(r.get("isin") or "").strip():
                    ms, mev = shared_isin_validity(sym, ev_date, r.get("isin"), isin_obs)
                else:
                    ms = "mapping_unestablished"
                subj = str(r.get("nse_subject") or "").strip()
                rows.append({"issue_id": issue, "event_symbol": r["symbol"], "symbol": sym, "series": "*", "event_date": ev_date,
                             "event_date_basis": "ex_session" if exs else "ex_date (no ex_session recorded)",
                             "exclusion_reason": f"{why}:{r['status']}", "classification": "nse_recorded_event_not_applied",
                             "mapping_status": ms, "mapping_evidence": mev,
                             "source_evidence": f"{factors_path}: {r['symbol']} ex_date {r['ex_date']} '{subj}' status {r['status']}",
                             "source_file": factors_path, "source_hash": factors_sha})
    if candidates is not None and len(candidates):
        for r in candidates.to_dict("records"):
            rows.append({"issue_id": "OI-CA-009", "event_symbol": r["symbol"], "symbol": r["symbol"], "series": r["series"],
                         "event_date": str(r["date"])[:10], "event_date_basis": "candidate date (session of the ratio-like close)",
                         "exclusion_reason": f"candidate_unrecorded_ca:{r.get('pattern', '')}|{r.get('outcome', '')}",
                         "classification": "candidate_unresolved_not_a_confirmed_corporate_action", "mapping_status": "event_symbol",
                         "mapping_evidence": "",
                         "source_evidence": f"{candidates_path}: {r['symbol']} {r['series']} {str(r['date'])[:10]} {r.get('pattern', '')}",
                         "source_file": candidates_path, "source_hash": candidates_sha})
    cols = ["event_id", "issue_id", "event_symbol", "symbol", "series", "event_date", "event_date_basis", "exclusion_reason",
            "classification", "mapping_status", "mapping_evidence", "source_evidence", "source_file", "source_hash", "exclusion_rule_version"]
    ev = pd.DataFrame(rows, columns=[c for c in cols if c not in ("event_id", "exclusion_rule_version")])
    ev["event_id"] = ("K1:" + ev.issue_id + ":" + ev.event_symbol + ":" + ev.event_date + ":" + ev.symbol + ":" + ev.series.str.replace("*", "ALL", regex=False))
    ev["exclusion_rule_version"] = rule
    ev = ev.drop_duplicates("event_id").sort_values(["issue_id", "event_date", "event_symbol", "symbol", "series"]).reset_index(drop=True)
    return ev[cols]


def return_exclusion_table(events, obs, sessions, security_ids=None):
    """Full-history K1 table: for each event and each affected symbol-series, the daily return whose interval contains
    the event. obs: date, symbol, series (the rows research returns are computed from). Every event appears at least
    once; an event with no spanning return is listed with applies=False and the reason."""
    s_idx = {d: i for i, d in enumerate(sessions)}
    if "mapping_evidence" not in events.columns:
        events = events.assign(mapping_evidence="")
    o = obs[obs.symbol.isin(set(events.symbol))].sort_values(["symbol", "series", "date"])
    dates = {k: g.date.values for k, g in o.groupby(["symbol", "series"])}
    by_sym = {}
    for (sy, se) in dates:
        by_sym.setdefault(sy, []).append(se)
    out = []
    for e in events.to_dict("records"):
        sers = sorted(by_sym.get(e["symbol"], [])) if e["series"] == "*" else [e["series"]]
        hit = False
        for se in sers:
            d = dates.get((e["symbol"], se))
            if d is None:
                continue
            i = int(np.searchsorted(d, e["event_date"], side="left"))   # first obs >= event date
            if i == 0 or i >= len(d):
                continue
            prev, end = str(d[i - 1]), str(d[i])
            ok = e["mapping_status"] in APPLYING_MAPPINGS
            why_not = None if ok else (
                "mapping_unestablished: symbol not linked to the event symbol by approved continuity" if e["mapping_status"] == "mapping_unestablished"
                else f"{e['mapping_status']}: shared ISIN not historically verified for this symbol; exclusion not propagated")
            out.append({**e, "series_matched": se, "previous_observation_date": prev, "return_end_date": end,
                        "gap_sessions": (s_idx[end] - s_idx[prev] - 1) if prev in s_idx and end in s_idx else None,
                        "applies": ok, "not_applied_reason": why_not})
            hit = True
        if not hit:
            have = by_sym.get(e["symbol"])
            why = ("no CM observation for this symbol" if not have else
                   "no return interval contains the event (no observation before it, or none on/after it)")
            out.append({**e, "series_matched": None, "previous_observation_date": None, "return_end_date": None, "gap_sessions": None,
                        "applies": False, "not_applied_reason": why})
    t = pd.DataFrame(out)
    t["series"] = np.where(t.series_matched.notna(), t.series_matched, t.series)
    t["exclusion_id"] = np.where(t.return_end_date.notna(),
                                 "RX:" + t.issue_id + ":" + t.symbol + ":" + t.series.astype(str) + ":" + t.return_end_date.fillna("") + ":" + t.event_date,
                                 "RX:" + t.issue_id + ":" + t.symbol + ":" + t.series.astype(str) + ":none:" + t.event_date)
    t["security_id"] = t.symbol.map(security_ids) if security_ids is not None else None
    cols = ["exclusion_id", "event_id", "issue_id", "symbol", "security_id", "series", "event_symbol", "event_date", "event_date_basis",
            "previous_observation_date", "return_end_date", "gap_sessions", "applies", "not_applied_reason", "exclusion_reason",
            "classification", "mapping_status", "mapping_evidence", "source_evidence", "source_file", "source_hash", "exclusion_rule_version"]
    return t[cols].sort_values(["issue_id", "event_date", "symbol", "series"]).reset_index(drop=True)


# ============================================================================================ 7-1.2 review outputs
def unapproved_factor_links(factors, continuity):
    """Factor rows whose apply_symbols contain a symbol that approved continuity does not link to the event symbol
    (6C-2 adds every CM symbol sharing the event ISIN). One row per (event, extra symbol). Nothing is changed."""
    root = linked_root(continuity)
    st = {}
    for r in continuity.to_dict("records"):
        st[(r["old_symbol"], r["new_symbol"])] = st[(r["new_symbol"], r["old_symbol"])] = r["status"]
    out = []
    for r in factors.to_dict("records"):
        for x in [y for y in str(r.get("apply_symbols") or "").split("|") if y]:
            if x == r["symbol"] or root(x) == root(r["symbol"]):
                continue
            out.append({"event_symbol": r["symbol"], "ex_date": r["ex_date"], "ex_session": r.get("ex_session"), "factor": r.get("factor"),
                        "status": r.get("status"), "applied": str(r.get("applied")), "extra_symbol": x, "event_isin": r.get("isin"),
                        "continuity_status_between": st.get((r["symbol"], x), "no_direct_continuity_row")})
    cols = ["event_symbol", "ex_date", "ex_session", "factor", "status", "applied", "extra_symbol", "event_isin", "continuity_status_between"]
    return pd.DataFrame(out, columns=cols).sort_values(["event_symbol", "ex_date", "extra_symbol"]).reset_index(drop=True)


LOT_DISCREPANCY_CAUSES = ("contract_identity_mismatch", "effective_date_mismatch", "incorrect_historical_derivation",
                          "source_or_archive_problem", "unresolved")


def lot_discrepancies(cmp_, snaps, lots):
    """Register of dated lot comparisons that disagree (7-1.1 independent check), with a cause assigned only from evidence in
    the NSE files and the table itself; ratios alone are never used. The stored lot values are not changed."""
    lt = lots[lots.instrument == "FUT"].copy()
    lt["mon"] = pd.to_datetime(lt.expiry).dt.strftime("%b-%y").str.upper()
    sh = dict(zip(snaps.source, snaps.get("sha256", pd.Series("", index=snaps.index)).fillna("")))
    sha_dates = {}
    for src, d in zip(snaps.source, snaps.snapshot_date):
        if sh.get(src):
            sha_dates.setdefault(sh[src], set()).add(d)
    disc = cmp_[cmp_.result == "discrepancy"].sort_values(["snapshot_date", "symbol", "month", "snapshot"]).reset_index(drop=True)
    out = []
    for i, d in enumerate(disc.to_dict("records"), 1):
        rows = lt[(lt.symbol == d["symbol"]) & (lt.mon == d["month"])].sort_values("from_date")
        inr = rows[(rows.from_date <= d["snapshot_date"]) & (rows.to_date >= d["snapshot_date"])]
        same = cmp_[(cmp_.snapshot == d["snapshot"]) & (cmp_.symbol == d["symbol"])]
        other = cmp_[(cmp_.symbol == d["symbol"]) & (cmp_.month == d["month"])]
        nse_vals = set(other.nse_lot)
        seq = list(rows.lot_size)
        flips = sum(1 for a, b in zip(seq, seq[1:]) if a != b)
        n_exp = rows.expiry.nunique()
        try:
            close = abs(float(d["nse_lot"]) - float(d["table_lot"])) <= 0.05 * float(d["nse_lot"])
        except ValueError:
            close = False
        evid = []
        if n_exp > 1:
            cause = "contract_identity_mismatch"
            evid.append(f"{n_exp} expiries in {d['month']} for {d['symbol']}; the NSE file keys lots by month")
        elif str(int(float(d["table_lot"]))) in nse_vals:
            cause = "effective_date_mismatch"
            evid.append("the table lot appears in an NSE file for the same contract on another date: the lot changed during the contract's life and the table carries it for the wrong period")
        elif same.nse_lot.nunique() > 1:
            cause = "incorrect_historical_derivation"
            evid.append("the NSE file lists different lots for different months of this symbol on the snapshot date; the derivation gives one lot per symbol per day")
        elif flips >= 2:
            cause = "incorrect_historical_derivation"
            evid.append(f"the derived lot for this contract changes {flips} times (unstable OI-multiple derivation)")
        elif close:
            cause = "incorrect_historical_derivation"
            evid.append("the derived value is within 5% of NSE's value and never appears in an NSE file (OI-multiple rounding)")
        else:
            cause = "unresolved"
            evid.append("no evidence in the NSE files or the table explains the difference")
        dup = sorted(sha_dates.get(sh.get(d["snapshot"], ""), set()) - {d["snapshot_date"]})
        verified = str(d.get("capture_date_verified", "")).lower() == "true"
        archive_flag = bool(dup) or ("capture_date_verified" in d and not verified)
        out.append({"disc_id": f"LD-{i:03d}", "symbol": d["symbol"], "contract_month": d["month"], "expiries": "|".join(sorted(set(rows.expiry))),
                    "comparison_date": d["snapshot_date"], "nse_lot": d["nse_lot"], "stored_lot": d["table_lot"], "stored_status": d["table_status"],
                    "stored_row_from": "|".join(inr.from_date), "stored_row_to": "|".join(inr.to_date),
                    "stored_rows_for_contract": ";".join(f"{a}..{b}:{c}" for a, b, c in zip(rows.from_date, rows.to_date, rows.lot_size)),
                    "nse_source": d["snapshot"], "nse_source_sha256": sh.get(d["snapshot"], ""),
                    "nse_values_same_contract_other_dates": ";".join(f"{a}:{b}" for a, b in sorted(zip(other.snapshot_date, other.nse_lot)) if a),
                    "cause": cause, "cause_evidence": "; ".join(evid),
                    "archive_content_date_uncertain": archive_flag,
                    "archive_note": "; ".join(x for x in [("identical file content captured on " + ",".join(dup)) if dup else "",
                                                           "capture date not verified (requested Wayback timestamp; the served capture was not recorded)"
                                                           if "capture_date_verified" in d and not verified else ""] if x),
                    "found_in_runs": d.get("found_in_runs", ""),
                    "resolution": "unresolved: stored value kept; contract restricted for P&L and position sizing",
                    "confidence_after_review": "discrepant_with_dated_nse_file"})
    return pd.DataFrame(out)


def absence_evidence(unknown, suspensions, delivery_present, spells):
    """Evidence attached to absent_unknown_reason security-days without changing their status.
    unknown: date, symbol, series; suspensions: symbol, suspension_date (NSE current list, retrospective);
    delivery_present: date, symbol, series rows present in the NSE delivery file; spells: universe spells."""
    u = unknown.copy()
    dp = set(zip(delivery_present.date, delivery_present.symbol, delivery_present.series))
    u["nse_delivery_file_has_row"] = [(a, b, c) in dp for a, b, c in zip(u.date, u.symbol, u.series)]
    sd = dict(zip(suspensions.symbol, suspensions.suspension_date))
    u["nse_suspension_list_date"] = u.symbol.map(sd)
    u["on_or_after_listed_suspension_date"] = [bool(x) and d >= x for d, x in zip(u.date, u.nse_suspension_list_date.fillna(""))]
    u["classification"] = "absent_unknown_reason"
    u["evidence_class"] = np.where(u.nse_delivery_file_has_row, "other_nse_file_records_trading (possible CM omission; not confirmed)",
                                   np.where(u.on_or_after_listed_suspension_date,
                                            "after_nse_listed_suspension_date (retrospective list; not confirmed: symbol traded again later)",
                                            "none"))
    ev = u[u.evidence_class != "none"].reset_index(drop=True)
    sp = spells.copy()
    sp["nse_suspension_list_date"] = sp.symbol.map(sd)
    sp["end_evidence"] = [
        "nse_suspension_list: suspended within 5 calendar days after last observation (retrospective list)"
        if x and lo <= x and (pd.Timestamp(x) - pd.Timestamp(lo)).days <= 5 else ""
        for x, lo in zip(sp.nse_suspension_list_date.fillna(""), sp.last_observed)]
    return ev, sp[["symbol", "series", "last_observed", "end_reason", "nse_suspension_list_date", "end_evidence"]]
