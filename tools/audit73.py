"""Phase 7-1.3: OI-CA-014 shared-ISIN corporate-action link audit (decision preparation only).

Reads locked inputs only. Changes nothing: no factor, symbol mapping, exclusion, raw price or adjusted price is written.
The hypothetical 'without this factor' series is computed in memory for the impact table only and is never published as data.

Each applied 6C-2 factor event whose apply_symbols contain a symbol that approved continuity does not link to the event
symbol is one audit pair. For every pair the audit collects four independent evidence lines and applies one documented
decision rule (DECISION_RULE below). A shared ISIN alone never yields APPROVE_ADJUSTMENT_LINK.

Readers here are written independently of repair_6c (own NSE ratio parser, own apply_symbols reconstruction, own
adjustment recomputation from raw prices) so that agreement with the published tables is a real cross-check."""
import bisect, hashlib, json, math, re
from collections import defaultdict, deque
import numpy as np
import pandas as pd

AUDIT_VERSION = "7-1.3"
ISSUE = "OI-CA-014"
EQ_SERIES = ("EQ", "BE", "BZ", "SM", "ST")          # the series 6C-2 used to build ISIN membership and boundary prices
SERIES_PRI = {"EQ": 0, "BE": 1, "BZ": 2, "SM": 3, "ST": 4}
ISIN_RX = re.compile(r"^IN[A-Z0-9]{9}[0-9]$")
CM_ISIN_FROM = "2011-07-01"                          # NSE CM bhavcopy carries ISIN from July 2011 (unified.py data dictionary)
MAX_HANDOVER_GAP_SESSIONS = 10                       # longer gaps between old-last and new-first trading need explanation
MAX_RECORD_LAG_SESSIONS = 5                          # new symbol must start trading within this many sessions of the NSE effective date
DECISIONS = ("APPROVE_ADJUSTMENT_LINK", "REJECT_ADJUSTMENT_LINK", "HOLD_INSUFFICIENT_EVIDENCE", "REQUIRES_ADDITIONAL_SOURCE")

DECISION_RULE = """\
Evidence lines per pair (all computed, none typed in):
  CA   the NSE corporate-action record exists for (event symbol, ex-date) and the factor recomputed from its text by an
       independent parser equals the 6C-2 factor.
  ID   identity chain from the older to the newer of (extra symbol, event symbol). The chain is the NSE symbol-change path
       when one exists, otherwise the symbols that carried the event ISIN (or the same issuer's equity ISIN) ordered by first
       trade. For every link a->b: contemporaneous CM ISIN on a's last row vs b's first row, overlap of trading dates,
       sessions between a's last and b's first trade, NSE symbol-change record a->b and whether its effective date agrees
       with the trading dates.
  TR   trading at the event: which symbols traded on the pre- and ex-session; for a crossing pair (extra symbol traded on
       both sides) the extra symbol's own CM ISIN before vs on the ex-session and whether the event symbol also traded then.
  ADJ  the rows that received the factor are exactly the extra symbol's rows before the ex-session; adj_factor equals the
       product of the applicable applied factors recomputed from raw prices; adj_close = close x adj_factor;
       adj_volume = volume / adj_factor.  Price-ratio agreement is reported but never used as identity evidence.
Decision (first matching rule):
  R1 REJECT_ADJUSTMENT_LINK      a chain link is contradicted by contemporaneous evidence: the two symbols traded on the same
                                 dates with different exact ISINs, or the handover ISINs are exact and belong to different
                                 issuers, or (crossing pair) the event symbol traded on the ex-session with an ISIN different
                                 from the extra symbol's.
  R2 HOLD_INSUFFICIENT_EVIDENCE  CA or ADJ fails (the link cannot be judged while the factor or its application is in doubt).
  R3 APPROVE_ADJUSTMENT_LINK     every link has (a) contemporaneous ISIN agreement (exact, or same issuer-equity ISIN stem
                                 with a serial change), (b) no overlapping trading, (c) a handover gap of at most
                                 MAX_HANDOVER_GAP_SESSIONS, (d) an NSE symbol-change record a->b whose effective date agrees
                                 with trading (a's last < effective <= b's first, b's first within MAX_RECORD_LAG_SESSIONS);
                                 and for a crossing pair the event symbol did not trade on the ex-session.
  R4 REQUIRES_ADDITIONAL_SOURCE  (a)-(c) hold for every link and nothing contradicts, but at least one link has no NSE
                                 symbol-change record: an exchange or company source for that change is needed.
  R5 HOLD_INSUFFICIENT_EVIDENCE  anything else (no contemporaneous ISIN, NSE effective date inconsistent with trading,
                                 long gap, overlap with the same ISIN, or no chain).
Confidence: HIGH when every applicable line is exact (no serial change, no lag); MEDIUM when an ISIN serial change or a
record lag is involved; LOW for HOLD/REQUIRES decisions without contemporaneous ISIN.
Materiality: HIGH when the factor changes at least one within-symbol return (crossing pair); MEDIUM when it rescales
price levels of 1+ rows uniformly (returns of that symbol unchanged); NONE when it scales no row."""


# ------------------------------------------------------------------------------------------------ small helpers
def sha_text(s):
    return hashlib.sha256(s.encode()).hexdigest()


def pair_id(event_symbol, ex_date, extra_symbol):
    """Stable identifier: issue, event symbol, NSE ex-date, extra symbol (all from the locked factor table)."""
    return f"CA014:{event_symbol}:{ex_date}:{extra_symbol}"


def isin_relation(a, b):
    """exact | same_issuer_equity (same 9-char stem IN+E+issuer code+security type, different serial) | different | missing."""
    a, b = str(a or "").strip(), str(b or "").strip()
    if not a or not b:
        return "missing"
    if a == b:
        return "exact"
    if ISIN_RX.match(a) and ISIN_RX.match(b) and a[:9] == b[:9]:
        return "same_issuer_equity"
    return "different"


def different_issuer(a, b):
    a, b = str(a or ""), str(b or "")
    return bool(ISIN_RX.match(a) and ISIN_RX.match(b) and a[:7] != b[:7])


def parse_nse_date(v):
    t = pd.to_datetime(str(v).strip(), format="%d-%b-%Y", errors="coerce")
    return "" if pd.isna(t) else t.strftime("%Y-%m-%d")


# ------------------------------------------------------------------------------------------------ independent ratio reader
_NUM = r"(\d+(?:\.\d+)?)"
_CUR = r"(?:rs\.?|re\.?|inr|rupees?)?\s*"
_BONUS = re.compile(r"\b(?:bonus|bon)\b[^0-9;|]{0,25}?(\d+)\s*:\s*(\d+)", re.I)
_FV_KEY = re.compile(r"\b(?:split|sub[\s-]?division|sub[\s-]?divided|consolidation|consolidated|spl|face\s*value)\b", re.I)
_FV_PAIR = re.compile(r"(?:from\s*)?" + _CUR + _NUM + r"\s*(?:/-)?\s*(?:each|per\s*share|ps)?\s*(?:-\s*)?to\s*" + _CUR + _NUM, re.I)
_NON_EQ = re.compile(r"\b(?:preference|pref|debentures?|deb|ncds?|ncrps|ocrps|crps|rps|warrants?|bonds?|redeemable)\b", re.I)


def independent_factor(subject):
    """Audit reader of an NSE subject: bonus a:b -> b/(a+b); face value X -> Y -> Y/X. Returns (factor|None, components, note).
    Written separately from repair_6c.parse_components; disagreement is reported, never resolved silently."""
    s = str(subject or "")
    comp, notes = {}, []
    for part in re.split(r"\|\||/(?=\s*[A-Za-z])|;", s):
        p = part.strip()
        if not p:
            continue
        bon = _BONUS.findall(p)
        if bon:
            if _NON_EQ.search(p):
                notes.append("bonus of non-equity security ignored")
            else:
                for a, b in set(bon):
                    a, b = int(a), int(b)
                    if a > 0 and b > 0:
                        comp.setdefault("bonus", set()).add(round(b / (a + b), 12))
        k = _FV_KEY.search(p)
        if k:
            m = _FV_PAIR.search(p[k.start():])
            if m:
                x, y = float(m.group(1)), float(m.group(2))
                if x > 0 and y > 0 and x != y:
                    comp.setdefault("fv", set()).add(round(y / x, 12))
    if any(len(v) > 1 for v in comp.values()):
        return None, {k: sorted(v) for k, v in comp.items()}, "conflicting ratios"
    if not comp:
        return None, {}, "; ".join(notes) or "no ratio found"
    f = math.prod(next(iter(v)) for v in comp.values())
    return f, {k: sorted(v) for k, v in comp.items()}, "; ".join(notes)


# ------------------------------------------------------------------------------------------------ population
def company_symbols(sym, isin, links_back, isin_syms):
    """Audit re-implementation of the 6C-2 apply_symbols rule (approved continuity predecessors + every CM symbol on the ISIN)."""
    out, todo = {sym}, [sym]
    while todo:
        x = todo.pop()
        for y in links_back.get(x, ()):
            if y not in out:
                out.add(y)
                todo.append(y)
    out |= isin_syms.get(isin, set())
    return sorted(out)


def linked_root_map(continuity):
    parent = {}
    for r in continuity[continuity.join_histories.astype(str) == "True"].to_dict("records"):
        parent[r["old_symbol"]] = r["new_symbol"]

    def root(s, seen=None):
        seen = seen or set()
        while s in parent and s not in seen:
            seen.add(s)
            s = parent[s]
        return s
    return root


def population(factors, continuity, isin_holders):
    """All (event, extra symbol) pairs: rebuilt from the factor table and, independently, from CM ISIN membership."""
    root = linked_root_map(continuity)
    st = {}
    for r in continuity.to_dict("records"):
        st[(r["old_symbol"], r["new_symbol"])] = st[(r["new_symbol"], r["old_symbol"])] = r["status"]
    links_back = defaultdict(set)
    for r in continuity[continuity.join_histories.astype(str) == "True"].to_dict("records"):
        links_back[r["new_symbol"]].add(r["old_symbol"])
    isin_syms = defaultdict(set)
    for r in isin_holders.to_dict("records"):
        isin_syms[r["isin"]].add(r["symbol"])
    rows, recon = [], []
    for r in factors.to_dict("records"):
        table = [y for y in str(r.get("apply_symbols") or "").split("|") if y]
        rebuilt = company_symbols(r["symbol"], r.get("isin", ""), links_back, isin_syms)
        if sorted(table) != rebuilt:
            recon.append({"event_symbol": r["symbol"], "ex_date": r["ex_date"], "apply_symbols_table": "|".join(table),
                          "apply_symbols_rebuilt": "|".join(rebuilt)})
        for x in table:
            if x == r["symbol"] or root(x) == root(r["symbol"]):
                continue
            rows.append({"pair_id": pair_id(r["symbol"], r["ex_date"], x), "event_symbol": r["symbol"], "ex_date": r["ex_date"],
                         "ex_session": r.get("ex_session") or "", "pre_session": r.get("pre_session") or "", "factor": r.get("factor"),
                         "factor_status": r.get("status"), "applied": str(r.get("applied")) == "True", "extra_symbol": x,
                         "event_isin": r.get("isin", ""), "continuity_status_between": st.get((r["symbol"], x), "no_direct_continuity_row"),
                         "extra_in_isin_membership": x in isin_syms.get(r.get("isin", ""), set()),
                         "extra_via_approved_link": x in company_symbols(r["symbol"], "", links_back, {})})
    cols = ["pair_id", "event_symbol", "ex_date", "ex_session", "pre_session", "factor", "factor_status", "applied", "extra_symbol",
            "event_isin", "continuity_status_between", "extra_in_isin_membership", "extra_via_approved_link"]
    pop = pd.DataFrame(rows, columns=cols).sort_values(["event_symbol", "ex_date", "extra_symbol"]).reset_index(drop=True)
    return pop, pd.DataFrame(recon, columns=["event_symbol", "ex_date", "apply_symbols_table", "apply_symbols_rebuilt"])


def isin_holders_from_cm(cm):
    g = cm[cm.series.isin(EQ_SERIES) & (cm["isin"].fillna("").astype(str) != "")]
    return (g.groupby(["isin", "symbol"]).date.agg(first="min", last="max", rows="size").reset_index()
            .sort_values(["isin", "first", "symbol"]).reset_index(drop=True))


# ------------------------------------------------------------------------------------------------ evidence
class Market:
    """Raw CM rows of the symbols under audit (equity series, one row per symbol-day by series priority) and the session calendar."""

    def __init__(self, cm, sessions):
        c = cm.copy()
        c["date"] = c.date.astype(str).str[:10]
        c["isin"] = c["isin"].fillna("").astype(str)
        self.all = c
        e = c[c.series.isin(EQ_SERIES)].copy()
        e["p"] = e.series.map(SERIES_PRI)
        e = e.sort_values(["symbol", "date", "p"], kind="mergesort").drop_duplicates(["symbol", "date"])
        self.eq = {s: g.reset_index(drop=True) for s, g in e.groupby("symbol")}
        self.sessions = sorted(set(sessions))

    def daily(self, s):
        return self.eq.get(s, pd.DataFrame(columns=["date", "symbol", "series", "isin", "close", "volume", "p"]))

    def span(self, s):
        d = self.daily(s)
        return (d.date.iloc[0], d.date.iloc[-1]) if len(d) else ("", "")

    def sessions_between(self, a, b):
        """Sessions strictly between dates a and b (a < b)."""
        if not a or not b:
            return None
        return max(0, bisect.bisect_left(self.sessions, b) - bisect.bisect_right(self.sessions, a))

    def last_before(self, s, d):
        g = self.daily(s)
        g = g[g.date < d]
        return g.iloc[-1].to_dict() if len(g) else None

    def first_on_after(self, s, d):
        g = self.daily(s)
        g = g[g.date >= d]
        return g.iloc[0].to_dict() if len(g) else None

    def on(self, s, d):
        g = self.daily(s)
        g = g[g.date == d]
        return g.iloc[0].to_dict() if len(g) else None

    def isin_spells(self, s):
        g = self.daily(s)
        out, cur = [], None
        for r in g.itertuples():
            v = r.isin or "(none)"
            if cur and cur[0] == v:
                cur[2], cur[3] = r.date, cur[3] + 1
            else:
                if cur:
                    out.append(cur)
                cur = [v, r.date, r.date, 1]
        if cur:
            out.append(cur)
        return out


def symbolchange_graph(sc):
    g = defaultdict(list)
    for r in sc.to_dict("records"):
        g[r["old"]].append(r)
    return g


def chain_path(older, newer, graph, max_hops=5):
    """Directed NSE symbol-change path older -> newer (BFS). Returns [records] or None."""
    q, seen = deque([(older, [])]), {older}
    while q:
        s, path = q.popleft()
        if s == newer and path:
            return path
        if len(path) >= max_hops:
            continue
        for r in graph.get(s, ()):
            if r["new"] not in seen:
                seen.add(r["new"])
                q.append((r["new"], path + [r]))
    return None


def chain_symbols(older, newer, event_isin, holders, mkt, graph):
    """Symbols from older to newer. Prefer the NSE record path; otherwise symbols that carried the event ISIN (or the same
    issuer-equity stem) and first traded between the two, ordered by first trade. Returns (symbols, basis)."""
    p = chain_path(older, newer, graph)
    if p:
        return [older] + [r["new"] for r in p], "nse_symbolchange_path"
    stem = str(event_isin)[:9] if ISIN_RX.match(str(event_isin or "")) else None
    h = holders[(holders["isin"] == event_isin) | (holders["isin"].str[:9] == stem)] if stem else holders[holders["isin"] == event_isin]
    o_first, n_first = mkt.span(older)[0], mkt.span(newer)[0]
    mids = sorted({(mkt.span(s)[0], s) for s in set(h.symbol) - {older, newer} if o_first < mkt.span(s)[0] < n_first})
    return [older] + [s for _, s in mids] + [newer], ("cm_isin_order" if mids else "direct")


def link_evidence(a, b, mkt, sc_rows):
    """Evidence for one chain link a (older) -> b (newer)."""
    a_first, a_last = mkt.span(a)
    b_first, b_last = mkt.span(b)
    ra = mkt.on(a, a_last) if a_last else None
    rb = mkt.on(b, b_first) if b_first else None
    a_isin, b_isin = (ra or {}).get("isin", ""), (rb or {}).get("isin", "")
    da, db = mkt.daily(a), mkt.daily(b)
    common = sorted(set(da.date) & set(db.date))
    ov_diff = 0
    if common:
        ia = dict(zip(da.date, da["isin"]))
        ib = dict(zip(db.date, db["isin"]))
        ov_diff = sum(1 for d in common if ISIN_RX.match(ia[d] or "") and ISIN_RX.match(ib[d] or "") and ia[d] != ib[d])
    recs = [r for r in sc_rows if r["old"] == a and r["new"] == b]
    rev = [r for r in sc_rows if r["old"] == b and r["new"] == a]
    rec_eval = []
    for r in recs:
        eff = r["effective"]
        lag = mkt.sessions_between(eff, b_first) if eff and b_first and b_first > eff else 0
        ok = bool(eff) and bool(a_last) and bool(b_first) and a_last < eff <= b_first and (lag or 0) <= MAX_RECORD_LAG_SESSIONS
        rec_eval.append({"nse_line": r["nse_line"], "company": r["company"], "effective": eff, "timing_ok": ok, "lag_sessions": lag})
    contemporaneous = bool(a_last and b_first and a_last >= CM_ISIN_FROM and b_first >= CM_ISIN_FROM and a_isin and b_isin)
    return {"from": a, "to": b, "from_first": a_first, "from_last": a_last, "to_first": b_first, "to_last": b_last,
            "from_last_isin": a_isin, "to_first_isin": b_isin, "isin_relation": isin_relation(a_isin, b_isin),
            "different_issuer": different_issuer(a_isin, b_isin), "isin_contemporaneous": contemporaneous,
            "overlap_days": len(common), "overlap_days_different_isin": ov_diff,
            "gap_sessions": mkt.sessions_between(a_last, b_first) if a_last and b_first and b_first > a_last else None,
            "nse_records": rec_eval, "nse_reverse_records": [r["nse_line"] for r in rev]}


# ------------------------------------------------------------------------------------------------ adjustment check
def applied_events_by_symbol(factors):
    ev = defaultdict(list)
    for r in factors[factors.applied.astype(str) == "True"].to_dict("records"):
        for s in str(r["apply_symbols"]).split("|"):
            if s:
                ev[s].append((r["ex_session"], float(r["factor"]), r["symbol"], r["ex_date"]))
    return ev


def adjustment_check(p, adj, ev_by_sym):
    """Rows that received this pair's factor, and whether the published adjusted rows equal a recomputation from raw prices."""
    x, exs, f = p["extra_symbol"], p["ex_session"], float(p["factor"])
    g = adj[adj.symbol == x].copy()
    g["date"] = g.date.astype(str).str[:10]
    scaled = g[g.date < exs] if p["applied"] else g.iloc[0:0]
    evs = ev_by_sym.get(x, [])
    exp = np.array([math.prod(fv for xs, fv, _, _ in evs if d < xs) for d in g.date], dtype=float) if len(g) else np.array([])
    af = pd.to_numeric(g.adj_factor, errors="coerce").to_numpy(dtype=float)
    close = pd.to_numeric(g.close, errors="coerce").to_numpy(dtype=float)
    adjc = pd.to_numeric(g.adj_close, errors="coerce").to_numpy(dtype=float)
    vol = pd.to_numeric(g.volume, errors="coerce").to_numpy(dtype=float)
    adjv = pd.to_numeric(g.adj_volume, errors="coerce").to_numpy(dtype=float) if "adj_volume" in g else np.full(len(g), np.nan)
    tol = lambda a, b: np.isclose(a, b, rtol=1e-9, atol=1e-12) | (np.isnan(a) & np.isnan(b))
    fac_bad = int((~tol(af, exp)).sum()) if len(g) else 0
    px_bad = int((~tol(adjc, close * af)).sum()) if len(g) else 0
    vol_bad = int((~tol(adjv, vol / af)).sum()) if len(g) else 0
    m = (g.date < exs).to_numpy() if p["applied"] else np.zeros(len(g), dtype=bool)
    # the factor is in adj_factor of exactly the rows before ex_session: rows on/after must not carry it
    has_f = np.array([any(d < xs and abs(fv - f) < 1e-12 and xs == exs for xs, fv, _, _ in evs) for d in g.date], dtype=bool) if len(g) else np.array([], dtype=bool)
    interval_ok = bool((has_f == m).all()) if len(g) else True
    hyp = adjc / f                              # audit-only: same rows without this pair's factor
    lvl = (adjc - hyp)[m]
    eqm = g.series.isin(EQ_SERIES).to_numpy()
    # within-symbol returns spanning the ex-session (only these change when the factor is removed)
    ge = g[eqm].sort_values("date", kind="mergesort").drop_duplicates("date")
    span_ret = []
    if p["applied"] and len(ge):
        b = ge[ge.date < exs]
        a = ge[ge.date >= exs]
        if len(b) and len(a):
            pr, nx = b.iloc[-1], a.iloc[0]
            r_cur = float(nx.adj_close) / float(pr.adj_close) - 1 if float(pr.adj_close) else float("nan")
            r_raw = float(nx.close) / float(pr.close) - 1 if float(pr.close) else float("nan")
            span_ret.append({"from": pr.date, "to": nx.date, "return_current_adjusted": r_cur, "return_without_factor": (1 + r_cur) * f - 1,
                             "return_raw": r_raw})
    return {"rows_scaled": int(m.sum()), "sessions_scaled": int(g[m].date.nunique()),
            "rows_scaled_equity_series": int((m & eqm).sum()), "rows_scaled_other_series": int((m & ~eqm).sum()),
            "series_scaled": "|".join(f"{k}:{v}" for k, v in sorted(g[m].series.value_counts().items())),
            "first_scaled_date": g[m].date.min() if m.any() else "", "last_scaled_date": g[m].date.max() if m.any() else "",
            "rows_on_or_after_ex_session": int((g.date >= exs).sum()), "adj_factor_mismatch_rows_symbol": fac_bad,
            "adj_close_mismatch_rows_symbol": px_bad, "adj_volume_mismatch_rows_symbol": vol_bad, "interval_ok": interval_ok,
            "level_diff_mean_abs": float(np.nanmean(np.abs(lvl))) if len(lvl) else 0.0,
            "level_diff_max_abs": float(np.nanmax(np.abs(lvl))) if len(lvl) else 0.0,
            "level_diff_last_scaled_row": float(lvl[-1]) if len(lvl) else 0.0,
            "relative_level_diff": (f - 1.0) if m.any() else 0.0,
            "returns_changed_within_symbol": len(span_ret), "return_spans": span_ret}


# ------------------------------------------------------------------------------------------------ decision
def decide(p, ca_ok, adj_ok, links, crossing, cross):
    sup, con, trace = [], [], []
    rule = None
    for L in links:
        tag = f"{L['from']}->{L['to']}"
        if L["overlap_days_different_isin"] > 0:
            con.append(f"{tag}: traded on {L['overlap_days_different_isin']} same dates with different exact ISINs")
            rule = rule or "R1"
        if L["isin_relation"] in ("exact", "same_issuer_equity") and L["isin_contemporaneous"]:
            sup.append(f"{tag}: CM ISIN {L['from_last_isin']} on {L['from_last']} vs {L['to_first_isin']} on {L['to_first']} ({L['isin_relation']}, contemporaneous)")
        elif L["isin_relation"] == "different" and L["different_issuer"] and L["isin_contemporaneous"]:
            con.append(f"{tag}: handover ISINs {L['from_last_isin']} / {L['to_first_isin']} belong to different issuers")
            rule = rule or "R1"
        elif L["isin_relation"] == "different":
            con.append(f"{tag}: handover ISINs differ ({L['from_last_isin']} / {L['to_first_isin']})")
        else:
            con.append(f"{tag}: no contemporaneous CM ISIN at the handover ({L['from_last']} / {L['to_first']})")
        if L["overlap_days"] and not L["overlap_days_different_isin"]:
            con.append(f"{tag}: both symbols traded on {L['overlap_days']} same dates")
        for r in L["nse_records"]:
            (sup if r["timing_ok"] else con).append(f"{tag}: NSE symbolchange line {r['nse_line']} effective {r['effective']} "
                                                    f"({'agrees with' if r['timing_ok'] else 'inconsistent with'} trading {L['from_last']} / {L['to_first']}; lag {r['lag_sessions']} sessions)")
        if not L["nse_records"]:
            con.append(f"{tag}: no NSE symbol-change record")
        if L["nse_reverse_records"]:
            con.append(f"{tag}: NSE record in the reverse direction (lines {L['nse_reverse_records']})")
        if L["gap_sessions"] is not None and L["gap_sessions"] > MAX_HANDOVER_GAP_SESSIONS:
            con.append(f"{tag}: {L['gap_sessions']} sessions without trading between the two symbols")
    if crossing:
        if cross["event_symbol_trades_on_ex_session"]:
            if cross["isin_relation_event_vs_extra_on_ex"] == "different":
                con.append(f"event symbol {p['event_symbol']} also traded on {p['ex_session']} with a different ISIN")
                rule = rule or "R1"
            else:
                con.append(f"event symbol {p['event_symbol']} also traded on {p['ex_session']}")
        else:
            sup.append(f"{p['extra_symbol']} was the only one of the two trading on the ex-session {p['ex_session']}")
        if cross["extra_isin_change_at_ex"] == "different":
            con.append(f"{p['extra_symbol']} CM ISIN changes to a different issuer's ISIN across the ex-session "
                       f"({cross['extra_isin_pre']} -> {cross['extra_isin_ex']})")
        if cross["extra_isin_change_at_ex"] in ("exact", "same_issuer_equity"):
            sup.append(f"{p['extra_symbol']} CM ISIN {cross['extra_isin_pre']} -> {cross['extra_isin_ex']} across the ex-session "
                       f"({'unchanged' if cross['extra_isin_change_at_ex'] == 'exact' else 'new serial of the same issuer-equity stem on the ex-session'})")
    if rule is None and not (ca_ok and adj_ok):
        rule = "R2"
        con.append("corporate-action record or factor application not verified")
    isin_ok = bool(links) and all(L["isin_relation"] in ("exact", "same_issuer_equity") and L["isin_contemporaneous"] for L in links)
    no_ov = all(L["overlap_days"] == 0 for L in links)
    gap_ok = all(L["gap_sessions"] is None or L["gap_sessions"] <= MAX_HANDOVER_GAP_SESSIONS for L in links)
    rec_ok = bool(links) and all(L["nse_records"] and any(r["timing_ok"] for r in L["nse_records"]) for L in links)
    rec_missing = any(not L["nse_records"] for L in links)
    rec_bad = any(L["nse_records"] and not any(r["timing_ok"] for r in L["nse_records"]) for L in links)
    cross_ok = (not crossing) or (not cross["event_symbol_trades_on_ex_session"] and cross["extra_isin_change_at_ex"] in ("exact", "same_issuer_equity"))
    if rule is None and isin_ok and no_ov and gap_ok and rec_ok and cross_ok:
        rule = "R3"
    if rule is None and isin_ok and no_ov and gap_ok and cross_ok and rec_missing and not rec_bad:
        rule = "R4"
    rule = rule or "R5"
    dec = {"R1": "REJECT_ADJUSTMENT_LINK", "R2": "HOLD_INSUFFICIENT_EVIDENCE", "R3": "APPROVE_ADJUSTMENT_LINK",
           "R4": "REQUIRES_ADDITIONAL_SOURCE", "R5": "HOLD_INSUFFICIENT_EVIDENCE"}[rule]
    serial = any(L["isin_relation"] == "same_issuer_equity" for L in links)
    lag = any(r["lag_sessions"] for L in links for r in L["nse_records"])
    if rule in ("R1",):
        conf = "HIGH"
    elif rule == "R3":
        conf = "MEDIUM" if (serial or lag) else "HIGH"
    elif rule == "R4":
        conf = "MEDIUM"
    else:
        conf = "LOW" if not isin_ok else "MEDIUM"
    trace = {"rule": rule, "isin_contemporaneous_all_links": isin_ok, "no_overlap": no_ov, "gap_ok": gap_ok,
             "nse_record_all_links_timing_ok": rec_ok, "nse_record_missing": rec_missing, "nse_record_timing_inconsistent": rec_bad,
             "crossing_ok": cross_ok, "ca_ok": ca_ok, "adjustment_ok": adj_ok}
    return dec, conf, sup, con, trace


def unresolved_question(dec, p, links, trace):
    if dec == "APPROVE_ADJUSTMENT_LINK":
        return "", "Record as an approved adjustment link in a separately approved 6C change (no factor value change)."
    if dec == "REJECT_ADJUSTMENT_LINK":
        return (f"Why does 6C-2 apply {p['event_symbol']}'s factor to {p['extra_symbol']} when contemporaneous evidence shows a distinct security?",
                f"Propose removing {p['extra_symbol']} from apply_symbols of this event in a separately approved 6C change.")
    miss = [f"{L['from']}->{L['to']}" for L in links if not L["nse_records"]]
    bad = [f"{L['from']}->{L['to']}" for L in links if L["nse_records"] and not any(r["timing_ok"] for r in L["nse_records"])]
    noisin = [f"{L['from']}->{L['to']}" for L in links if not (L["isin_relation"] in ("exact", "same_issuer_equity") and L["isin_contemporaneous"])]
    gap = [f"{L['from']}->{L['to']} ({L['gap_sessions']} sessions)" for L in links if L["gap_sessions"] and L["gap_sessions"] > MAX_HANDOVER_GAP_SESSIONS]
    q = []
    if miss:
        q.append(f"Is there an exchange record of the symbol change {', '.join(miss)} (NSE/BSE circular or company filing) with its effective date?")
    if bad:
        q.append(f"Why does the NSE effective date of {', '.join(bad)} disagree with the trading dates?")
    if noisin:
        q.append(f"What was the ISIN of the security at the handover {', '.join(noisin)} (no contemporaneous CM ISIN agreement)?")
    if gap:
        q.append(f"What happened during the trading gap {', '.join(gap)} (suspension, relisting or a different security)?")
    if not trace["crossing_ok"]:
        q.append(f"Which security did the event apply to, given that {p['event_symbol']} also traded on the ex-session?")
    if not (trace["ca_ok"] and trace["adjustment_ok"]):
        q.append("Does the factor recomputed from the NSE text and its applied interval agree with 6C-2?")
    if any(L["overlap_days"] for L in links):
        q.append("Why did both symbols trade on the same dates?")
    nxt = ("Obtain the exchange symbol-change circular or company filing for the missing link; keep the 6C-2 factor and the OI-CA-014 warning unchanged until then."
           if dec == "REQUIRES_ADDITIONAL_SOURCE" else
           "Keep the 6C-2 factor and the OI-CA-014 warning unchanged; collect the missing evidence named in the question before any 6C decision.")
    return " ".join(q) or "Evidence lines incomplete.", nxt


# ------------------------------------------------------------------------------------------------ audit
def run_audit(inp):
    """inp: factors, continuity, nse_ca (with nse_row), nse_ca_sha256, symchg (nse_line, company, old, new, effective),
    namechg (DataFrame, any columns; symbol in first column), isin_changes, delisted, cm (raw rows of symbols under audit),
    adj (adjusted rows of the extra symbols), sessions, holders (isin, symbol, first, last, rows over the whole market),
    published (7-1.2 factor_links_outside_continuity) and optionally published_rows (7-1.2 review affected rows).
    Returns dict of DataFrames and a summary dict. Deterministic: inputs sorted, no clock, no randomness."""
    fa = inp["factors"].copy()
    fa["applied"] = fa.applied.astype(str)
    pop_all, recon = population(fa, inp["continuity"], inp["holders"])
    pop = pop_all[pop_all.applied].reset_index(drop=True)
    excluded = pop_all[~pop_all.applied].reset_index(drop=True)
    mkt = Market(inp["cm"], inp["sessions"])
    graph = symbolchange_graph(inp["symchg"])
    sc_rows = inp["symchg"].to_dict("records")
    ev_by_sym = applied_events_by_symbol(fa)
    ca = inp["nse_ca"].copy()
    ca["exd"] = [parse_nse_date(v) for v in ca.exDate]
    nm = inp["namechg"]
    nm_sym_col = nm.columns[0] if len(nm.columns) else None
    holders = inp["holders"]
    adj = inp["adj"]

    dec_rows, isin_rows, ca_rows, imp_rows, unr_rows = [], [], [], [], []
    for p in pop.to_dict("records"):
        pid, s, x, exs, exd, ei = p["pair_id"], p["event_symbol"], p["extra_symbol"], p["ex_session"], p["ex_date"], p["event_isin"]
        frow = fa[(fa.symbol == s) & (fa.ex_date == exd)].iloc[0].to_dict()
        # ---- A. corporate-action evidence
        recs = ca[(ca.symbol == s) & (ca.exd == exd)]
        merged = defaultdict(set)
        for r in recs.to_dict("records"):
            fi, comp, note = independent_factor(r.get("subject", ""))
            for k_, v_ in comp.items():
                merged[k_] |= set(v_)
            ca_rows.append({"pair_id": pid, "nse_row": r["nse_row"], "record_symbol": r.get("symbol", ""), "record_series": r.get("series", ""),
                            "company": r.get("comp", ""), "record_isin": r.get("isin", ""), "subject": r.get("subject", ""),
                            "ex_date": r.get("exDate", ""), "record_date": r.get("recDate", ""), "broadcast_date": r.get("caBroadcastDate", ""),
                            "face_value": r.get("faceVal", ""), "independent_components": json.dumps(comp, sort_keys=True),
                            "independent_factor_this_record": "" if fi is None else round(fi, 10), "independent_note": note,
                            "factor_6c2": frow.get("factor"), "factor_6c2_derivation": frow.get("derivation"),
                            "record_identifies_symbol": r.get("symbol", ""), "record_isin_vs_event_isin": isin_relation(r.get("isin", ""), ei),
                            "source_file": "repair/06b_audit/sources/nse_corporate_actions/all.csv", "source_sha256": inp["nse_ca_sha256"],
                            "source_nature": "NSE corporate-actions API, retrieved retrospectively (Phase 6B); symbol and ISIN are as NSE reports them at retrieval, not necessarily as of the ex-date"})
        ev_f = math.prod(next(iter(v_)) for v_ in merged.values()) if merged and all(len(v_) == 1 for v_ in merged.values()) else None
        ca_ok = ev_f is not None and math.isclose(ev_f, float(frow["factor"]), rel_tol=1e-6)
        for r_ in ca_rows:
            if r_["pair_id"] == pid:
                r_["independent_event_factor"] = "" if ev_f is None else round(ev_f, 10)
                r_["event_factor_agrees_6c2"] = ca_ok
        lo_, hi_ = ((pd.Timestamp(exd) + pd.DateOffset(days=k_)).strftime("%Y-%m-%d") for k_ in (-30, 30))
        extra_recs = ca[(ca.symbol == x) & (ca.exd >= lo_) & (ca.exd <= hi_)]
        # ---- B. historical identity
        s_first, x_first = mkt.span(s)[0], mkt.span(x)[0]
        older, newer = (x, s) if (x_first and (not s_first or x_first <= s_first)) else (s, x)
        chain, basis = chain_symbols(older, newer, ei, holders, mkt, graph)
        links = [link_evidence(a, b, mkt, sc_rows) for a, b in zip(chain, chain[1:])]
        for sym, role in ((s, "event_symbol"), (x, "extra_symbol")):
            lb, oa, nx = mkt.last_before(sym, exs), mkt.on(sym, exs), None
            g = mkt.daily(sym)
            after = g[g.date > exs]
            nx = after.iloc[0].to_dict() if len(after) else None
            sp = mkt.isin_spells(sym)
            others = holders[(holders["isin"] == ei) & (holders.symbol != sym)]
            isin_rows.append({"pair_id": pid, "symbol": sym, "role": role, "event_isin": ei, "first_trade": mkt.span(sym)[0], "last_trade": mkt.span(sym)[1],
                              "last_before_ex_date": (lb or {}).get("date", ""), "isin_before": (lb or {}).get("isin", ""),
                              "isin_on_ex_session": (oa or {}).get("isin", ""), "first_after_ex_session": (nx or {}).get("date", ""),
                              "isin_after": (nx or {}).get("isin", ""),
                              "isin_before_vs_event": isin_relation((lb or {}).get("isin", ""), ei),
                              "isin_on_ex_vs_event": isin_relation((oa or {}).get("isin", ""), ei),
                              "isin_after_vs_event": isin_relation((nx or {}).get("isin", ""), ei),
                              "isin_changed_around_event": len({v for v in ((lb or {}).get("isin", ""), (oa or {}).get("isin", ""), (nx or {}).get("isin", "")) if v}) > 1,
                              "evidence_nature": ("contemporaneous CM bhavcopy ISIN" if any(v for v in ((lb or {}).get("isin", ""), (oa or {}).get("isin", ""), (nx or {}).get("isin", "")))
                                                  else "none: CM carries no ISIN for these rows (before July 2011 or blank)"),
                              "isin_spells": " ; ".join(f"{v} {a}..{b} ({n})" for v, a, b, n in sp),
                              "other_symbols_with_event_isin": " ; ".join(f"{r.symbol} {r.first}..{r.last} ({r.rows})" for r in others.itertuples()),
                              "nse_symbolchange_lines": "|".join(str(r["nse_line"]) for r in sc_rows if sym in (r["old"], r["new"])),
                              "nse_namechange_rows": int((nm[nm_sym_col].astype(str).str.strip().str.upper() == sym).sum()) if nm_sym_col else 0,
                              "in_nse_delisted": bool((inp["delisted"].astype(str) == sym).any().any()) if len(inp["delisted"]) else False,
                              "isin_change_file_rows": "|".join(f"{r.old_symbol}->{r.new_symbol} {r.isin}" for r in inp["isin_changes"].itertuples()
                                                               if sym in (r.old_symbol, r.new_symbol))})
        # ---- C. trading evidence
        xb, xo = mkt.last_before(x, exs), mkt.on(x, exs)
        xa = mkt.first_on_after(x, exs)
        sb, so = mkt.last_before(s, exs), mkt.on(s, exs)
        crossing = bool(xb) and bool(xa)
        cross = {"event_symbol_trades_on_ex_session": so is not None,
                 "isin_relation_event_vs_extra_on_ex": isin_relation((so or {}).get("isin", ""), (xa or {}).get("isin", "")),
                 "extra_isin_pre": (xb or {}).get("isin", ""), "extra_isin_ex": (xa or {}).get("isin", ""),
                 "extra_isin_change_at_ex": isin_relation((xb or {}).get("isin", ""), (xa or {}).get("isin", ""))}
        pre_src = [y for y in (s, x) if mkt.on(y, p["pre_session"])]
        ex_src = [y for y in (s, x) if mkt.on(y, exs)]
        # ---- D. adjustment
        ad = adjustment_check(p, adj, ev_by_sym)
        adj_ok = ad["interval_ok"] and ad["adj_factor_mismatch_rows_symbol"] == 0 and ad["adj_close_mismatch_rows_symbol"] == 0 and ad["adj_volume_mismatch_rows_symbol"] == 0
        scen = ("no_rows_scaled" if ad["rows_scaled"] == 0 else "crossing_ex_session" if crossing else "extra_symbol_ends_before_ex_session")
        dec, conf, sup, con, trace = decide(p, ca_ok, adj_ok, links, crossing, cross)
        if ad["returns_changed_within_symbol"]:
            mat = "HIGH"
        elif ad["rows_scaled"]:
            mat = "MEDIUM"
        else:
            mat = "NONE"
        sup.append(f"NSE record(s) {list(recs.nse_row)} for {s} ex {exd}; independent factor {'agrees' if ca_ok else 'DOES NOT agree'} with 6C-2 {frow['factor']}")
        if ad["rows_scaled"]:
            (sup if adj_ok else con).append(f"{ad['rows_scaled']} rows of {x} before {exs} carry the factor; recomputation mismatches "
                                            f"factor/close/volume = {ad['adj_factor_mismatch_rows_symbol']}/{ad['adj_close_mismatch_rows_symbol']}/{ad['adj_volume_mismatch_rows_symbol']}")
        if ad["rows_scaled_other_series"]:
            con.append(f"{ad['rows_scaled_other_series']} scaled rows of {x} are in non-equity series ({ad['series_scaled']})")
        q, nxt = unresolved_question(dec, p, links, trace)
        dec_rows.append({"pair_id": pid, "event_symbol": s, "ex_date": exd, "ex_session": exs, "extra_symbol": x, "event_isin": ei,
                         "factor": frow["factor"], "continuity_status_6c2": p["continuity_status_between"], "scenario": scen,
                         "chain": " -> ".join(chain), "chain_basis": basis, "decision": dec, "confidence": conf, "materiality": mat,
                         "rule": trace["rule"], "supporting_evidence": " | ".join(sup), "contradicting_evidence": " | ".join(con),
                         "unresolved_question": q, "recommended_next_action": nxt,
                         "separate_6c_decision_required": dec in ("APPROVE_ADJUSTMENT_LINK", "REJECT_ADJUSTMENT_LINK"),
                         "rows_scaled": ad["rows_scaled"], "price_ratio_note": "boundary price agreement is reported in 05 only; not identity evidence",
                         "pre_session_symbols": "|".join(pre_src), "ex_session_symbols": "|".join(ex_src),
                         "extra_rows_on_or_after_ex_session": ad["rows_on_or_after_ex_session"], "nse_records_for_extra_symbol_within_30d": len(extra_recs),
                         "rule_trace": json.dumps(trace, sort_keys=True), "links": json.dumps(links, sort_keys=True, default=str)})
        sr = ad.pop("return_spans")
        imp_rows.append(dict({"pair_id": pid, "event_symbol": s, "extra_symbol": x, "ex_session": exs, "factor": frow["factor"], "decision": dec,
                              "boundary_pre_close": frow.get("pre_close", ""), "boundary_ex_close": frow.get("ex_close", ""),
                              "boundary_residual_after_factor": frow.get("residual_move_after_factor", ""),
                              "return_span": json.dumps(sr, sort_keys=True)}, **ad))
        if dec != "APPROVE_ADJUSTMENT_LINK":
            unr_rows.append({"pair_id": pid, "decision": dec, "materiality": mat, "question": q, "evidence_needed": nxt,
                             "blocks": "6C link decision for this pair; P7-10 stays PARTIAL while any pair is unresolved",
                             "current_handling": "6C-2 factor unchanged; loader warning OI-CA-014 stays"})
    D = pd.DataFrame(dec_rows)
    I = pd.DataFrame(isin_rows)
    A = pd.DataFrame(ca_rows)
    M = pd.DataFrame(imp_rows)
    U = pd.DataFrame(unr_rows, columns=["pair_id", "decision", "materiality", "question", "evidence_needed", "blocks", "current_handling"])
    # ---- reconciliation with the published 7-1.2 table and 7-1.2 review rows
    pub = inp["published"].copy()
    pub["pair_id"] = [pair_id(a, b, c) for a, b, c in zip(pub.event_symbol, pub.ex_date, pub.extra_symbol)]
    rc = {"pairs_rebuilt": len(pop_all), "pairs_published_7_1_2": len(pub),
          "pairs_missing_from_rebuild": sorted(set(pub.pair_id) - set(pop_all.pair_id)),
          "pairs_not_in_published": sorted(set(pop_all.pair_id) - set(pub.pair_id)),
          "applied_pairs": len(pop), "applied_events": int(pop[["event_symbol", "ex_date"]].drop_duplicates().shape[0]),
          "applied_extra_symbols": int(pop.extra_symbol.nunique()), "not_applied_pairs": excluded.pair_id.tolist(),
          "row_event_pairs": int(M.rows_scaled.sum()) if len(M) else 0,
          "distinct_rows_scaled": 0, "apply_symbols_rebuild_mismatch_events": len(recon)}
    if len(M):
        seen = set()
        for x, g in pop.groupby("extra_symbol"):
            ad_ = adj[adj.symbol == x]
            d_ = ad_.date.astype(str).str[:10]
            mx = max(g.ex_session)
            seen |= set(zip(ad_.symbol[d_ < mx], ad_.series[d_ < mx], d_[d_ < mx]))
        rc["distinct_rows_scaled"] = len(seen)
    pubm = pub.merge(M[["pair_id", "rows_scaled"]], on="pair_id", how="left") if len(M) else pub
    pubm["rows_before_published"] = pd.to_numeric(pubm.extra_symbol_rows_before_ex_session, errors="coerce")
    app_pub = pubm[pubm.factor_scales_extra_symbol_rows.astype(str) == "True"]
    rc["row_event_pairs_published"] = int(app_pub.rows_before_published.sum())
    rc["pairs_row_count_mismatch"] = pubm[(pubm.applied.astype(str) == "True") & (pubm.rows_scaled.fillna(-1) != pubm.rows_before_published)].pair_id.tolist()
    if inp.get("published_rows") is not None:
        pr = inp["published_rows"]
        rc["published_review_rows"] = len(pr)
    summ = {"audit_version": AUDIT_VERSION, "issue": ISSUE, "decision_rule": DECISION_RULE, "reconciliation": rc,
            "decisions": D.decision.value_counts().to_dict() if len(D) else {},
            "by_decision": {k: {"pairs": int(len(g)), "rows_scaled": int(g.rows_scaled.sum()), "events": int(g[["event_symbol", "ex_date"]].drop_duplicates().shape[0]),
                                "extra_symbols": sorted(set(g.extra_symbol)), "materiality": g.materiality.value_counts().to_dict()}
                            for k, g in D.groupby("decision")} if len(D) else {},
            "materiality": D.materiality.value_counts().to_dict() if len(D) else {}}
    return {"02_pair_by_pair_decisions.csv": D, "03_historical_isin_evidence.csv": I, "04_corporate_action_source_evidence.csv": A,
            "05_adjustment_impact.csv": M, "06_unresolved_evidence_register.csv": U, "00_population.csv": pop_all,
            "00_apply_symbols_rebuild_mismatches.csv": recon}, summ


def parse_symbolchange(text):
    import csv, io
    rows = list(csv.reader(io.StringIO(text)))
    out = []
    for i, r in enumerate(rows[1:], 2):
        if len(r) >= 4:
            out.append({"nse_line": i, "company": r[0].strip(), "old": r[1].strip().upper(), "new": r[2].strip().upper(),
                        "eff_raw": r[3].strip(), "effective": parse_nse_date(r[3])})
    return pd.DataFrame(out, columns=["nse_line", "company", "old", "new", "eff_raw", "effective"])
