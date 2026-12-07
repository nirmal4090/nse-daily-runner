#!/usr/bin/env python3
"""Reference tables for backtests, derived from fo_unified/ (raw files untouched). Output in reference/ on HF.

  python reference.py year 2019    # reference/parts/expiries_2019.csv, lots_2019.csv (per-day lot per symbol)
  python reference.py finish       # reference/expiries.csv, reference/lot_sizes.csv, README.md, checks

Expiry calendar: every (symbol, instrument group, expiry) seen in the bhavcopy, with weekday and type:
  weekly    an expiry that is not the last one of its calendar month for that symbol
  monthly   the last expiry of the month (NSE's monthly contract)
  long_dated  a monthly-type expiry first listed more than 100 days before expiry (quarterly/half-yearly options)

Lot size per symbol and contract expiry:
  2024-07-08 onward: NSE's published lot (NewBrdLotQty in the bhavcopy)       method = published
  before:  open interest and its change are whole multiples of the lot, so the lot divides the greatest common
           divisor (GCD) of all of a symbol's OI and change-in-OI figures that day. Futures traded value / (contracts x
           close) gives the lot approximately. The lot is the divisor of the GCD nearest that estimate.   method = derived
"""
import json
import math
import os
import sys
from functools import reduce

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

import hf_sync

api = hf_sync.api
OUT = "reference_out"
INDEX = {"NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "NIFTYNXT50", "NIFTYIT", "CNXIT", "NIFTYCPSE", "NIFTYINFRA",
         "NIFTYMID50", "NIFTYPSE", "CNX100", "NFTYMCAP50", "CNXINFRA", "CNXPSE", "MINIFTY", "BANKEX", "SENSEX",
         "INDIAVIX", "NIFTYFPI", "NIFTYJR", "JUNIOR", "CNXJUNIOR", "S&P500", "DJIA", "FTSE100"}


def load(y, cols):
    p = hf_hub_download(hf_sync.repo_id(), f"fo_unified/fo_{y}.parquet", repo_type="dataset", token=api.token)
    return pd.read_parquet(p, columns=cols)


def divisors(n):
    n = int(n)
    small = [d for d in range(1, int(math.isqrt(n)) + 1) if n % d == 0]
    return sorted(set(small + [n // d for d in small]))


def gcd_all(vals):
    v = [int(abs(x)) for x in vals if x and not math.isnan(x) and abs(x) >= 1]
    return reduce(math.gcd, v) if v else 0


def year(y):
    df = load(y, ["date", "instrument", "symbol", "expiry", "strike", "close", "contracts", "value_lakh", "oi",
                  "chg_oi", "lot_size"])
    df = df[df.instrument.str.match(r"^(FUT|OPT)(IDX|STK|IVX)$", na=False)]
    df["group"] = np.where(df.instrument.str.endswith("STK"), "stock", "index")
    # Expiries: first and last date each contract series appeared, and last date it traded
    e = df.groupby(["symbol", "group", "expiry"], observed=True).agg(
        first_seen=("date", "min"), last_seen=("date", "max"),
        has_options=("instrument", lambda s: s.str.startswith("OPT").any()),
        has_futures=("instrument", lambda s: s.str.startswith("FUT").any())).reset_index()
    traded = df[df.contracts > 0].groupby(["symbol", "group", "expiry"], observed=True).date.max().rename("last_traded")
    e = e.merge(traded, on=["symbol", "group", "expiry"], how="left")
    os.makedirs(f"{OUT}/parts", exist_ok=True)
    e.to_csv(f"{OUT}/parts/expiries_{y}.csv", index=False)
    # Lot size per contract expiry: NSE can change a symbol's lot for new expiries while old ones keep the old lot,
    # so the lot is worked out per (session, symbol, expiry) and then agreed per (symbol, expiry)
    fut_all = df[df.instrument.str.startswith("FUT") & (df.contracts > 0) & (df.close > 0)]
    sym_est = (fut_all.value_lakh * 1e5).groupby([fut_all.date, fut_all.symbol], observed=True).sum() / \
        (fut_all.contracts * fut_all.close).groupby([fut_all.date, fut_all.symbol], observed=True).sum()
    rows, val_hit, val_tot = [], 0, 0
    # Futures and options of one expiry are separate contracts and can carry different lots (long-dated options
    # listed years ahead keep their listing lot while the same month's futures, listed later, get the current one)
    df["fo"] = pd.Categorical.from_codes(np.where(df.instrument.str.startswith("FUT"), 0, 1).astype("int8"),
                                         ["FUT", "OPT"])
    for (d, sym, ex, fo), g in df.groupby(["date", "symbol", "expiry", "fo"], observed=True):
        G = gcd_all(np.concatenate([g.oi.values, g.chg_oi.values]))
        fut = g[g.instrument.str.startswith("FUT") & (g.contracts > 0) & (g.close > 0)]
        own = len(fut) > 0
        est = float((fut.value_lakh * 1e5).sum() / (fut.contracts * fut.close).sum()) if own else \
            (float(sym_est[(d, sym)]) if (d, sym) in sym_est.index else None)
        has_fut = fo == "FUT"
        if G and est:
            der = min(divisors(G), key=lambda x: abs(x - est))
            # only the contract's own futures pin the lot; another contract's estimate can carry a different lot
            conf = ("high" if own else "symbol_est") if abs(der - est) / est < 0.1 else "low"
        elif G:
            der, conf = G, "gcd_only"
        elif est:
            der, conf = int(round(est)), "value_only"
        else:
            der, conf = None, None
        pub = g.lot_size.dropna()
        if len(pub):
            p = int(pub.mode().iloc[0])
            if der is not None and conf == "high":
                val_tot += 1
                val_hit += int(der == p)
            rows.append((d, sym, ex, p, "published", "published", G, has_fut, fo))
        elif der is not None:
            rows.append((d, sym, ex, int(der), "derived", conf, G, has_fut, fo))
    lots = pd.DataFrame(rows, columns=["date", "symbol", "expiry", "lot_size", "method", "confidence", "gcd",
                                       "has_fut", "instrument"])
    lots.to_csv(f"{OUT}/parts/lots_{y}.csv", index=False)
    val = {"compared": val_tot, "derived_equals_published": val_hit} if val_tot else {}
    st = {"year": y, "expiries": len(e), "lot_rows": len(lots),
          "confidence": lots.confidence.value_counts().to_dict(), "validation": val}
    json.dump(st, open(f"{OUT}/parts/stats_{y}.json", "w"), indent=1, default=str)
    api.upload_folder(repo_id=hf_sync.repo_id(), repo_type="dataset", folder_path=f"{OUT}/parts",
                      path_in_repo="reference/parts", allow_patterns=[f"*_{y}.*"], commit_message=f"reference parts {y}")
    print(json.dumps(st, default=str))


README = """# reference: expiry calendar and lot-size history

Derived by `reference.py` from `fo_unified/` (NSE F&O bhavcopy, 2000 to today). Rebuilt daily.

## expiries.csv

One row per symbol and expiry date that ever appeared in NSE's F&O bhavcopy.

| Column | Meaning |
|---|---|
| symbol, group | underlying; index or stock |
| expiry, weekday | expiry date and its day of week (moves earlier when the usual day is a holiday) |
| kind | weekly, monthly (last expiry of the calendar month), long_dated (monthly-type expiry listed >100 days ahead) |
| has_futures, has_options | which instruments existed for that expiry |
| first_seen, last_seen | first and last session the expiry appeared in the bhavcopy |
| last_traded | last session with at least one contract traded |

## lot_sizes.csv

Lot size per contract (symbol + expiry + FUT or OPT) as date ranges. Futures and options of the same expiry are
listed separately and can have different lots (for example long-dated options listed years ahead keep their old lot). A contract's lot can change during its life (NSE revises
lots for far-month and long-dated contracts), and different expiries of one symbol can have different lots on the
same day, so this is the exact table for P&L.

| Column | Meaning |
|---|---|
| symbol, expiry, instrument | the contract (instrument FUT or OPT) |
| from_date, to_date, lot_size | the lot in force for that contract between those sessions |
| method | published (NSE's NewBrdLotQty, from 2024-07-08) or derived |
| confidence | published; or for derived: high (the contract's own futures give a traded-value estimate within 10% of the OI-based lot), symbol_est (estimate taken from another contract of the symbol), low, gcd_only or value_only. Sessions that are not high take a lot the symbol really had (from published or high sessions of futures contracts) that divides the contract's OI GCD, preferring the lot in force when the contract was listed |
| sessions | sessions in the range |

## lot_sizes_current.csv

The lot for fresh positions: on each session, the lot of the symbol's newest (farthest) futures contract whose lot is
pinned (published, or derived with high confidence), as date
ranges. When NSE revises a lot, contracts already listed keep the old lot until they expire, while new contracts get
the new one, so this file shows each revision once, on the day it took effect for new contracts.

## lot_sizes_near_month.csv

The lot of each symbol's nearest futures expiry, as date ranges (symbol, from_date, to_date, lot_size). In the last days before a monthly expiry this can show an older lot, because the expiring contract may have been listed before a revision (long-dated June and December options are listed years ahead and keep their original lot).

How derived lots work: open interest and its daily change are always whole multiples of the lot, so the lot
divides the greatest common divisor of all of a symbol's OI and change-in-OI figures that session; futures traded
value / (contracts x close) gives an approximate lot; the lot is the divisor nearest that estimate.
"""


def resolve(rows, hist, newest):
    """For each row: a lot from the symbol's pinned history that divides the row's OI GCD. First choice the lot for
    new contracts on the contract's listing day, else the most recently seen such lot. Returns (pick, listing_lot)."""
    pick = pd.Series(np.nan, index=rows.index)
    lst = pd.merge_asof(rows[["symbol", "first_seen"]].reset_index().sort_values("first_seen"),
                        newest.sort_values("dt"), left_on="first_seen", right_on="dt", by="symbol",
                        direction="backward").set_index("index").new_lot.reindex(rows.index)
    for sym, r in rows.groupby("symbol"):
        h = hist[hist.symbol == sym]
        if h.empty:
            continue
        d = r.dt.values.astype("datetime64[D]").astype(np.int64)
        g = r.gcd.fillna(0).astype(np.int64).values
        L0 = lst.loc[r.index].values
        best, score = np.full(len(r), np.nan), np.full(len(r), -np.inf)
        for L, hd in h.groupby("lot_size").dt:
            hd = np.sort(hd.values.astype("datetime64[D]").astype(np.int64))
            i = np.searchsorted(hd, d, side="right") - 1
            ok = (g > 0) & (g % int(L) == 0) & (i >= 0)
            sc = np.where(ok, hd[np.clip(i, 0, None)], -np.inf)
            sc = np.where(ok & (L0 == L), np.inf, sc)
            upd = sc > score
            best[upd], score[upd] = L, sc[upd]
        pick.loc[r.index] = best
    return pick.values, lst.values


def finish():
    rid = hf_sync.repo_id()
    files = api.list_repo_files(rid, repo_type="dataset")
    get = lambda f: hf_hub_download(rid, f, repo_type="dataset", token=api.token)
    ex = pd.concat([pd.read_csv(get(f)) for f in sorted(files) if f.startswith("reference/parts/expiries_")])
    for c in ("first_seen", "last_seen", "last_traded"):
        ex[c] = pd.to_datetime(ex[c])
    ex = ex.groupby(["symbol", "group", "expiry"]).agg(
        first_seen=("first_seen", "min"), last_seen=("last_seen", "max"), last_traded=("last_traded", "max"),
        has_options=("has_options", "max"), has_futures=("has_futures", "max")).reset_index()
    ex["expiry_dt"] = pd.to_datetime(ex.expiry)
    ex["weekday"] = ex.expiry_dt.dt.day_name()
    ex["ym"] = ex.expiry_dt.dt.to_period("M")
    last_in_month = ex.groupby(["symbol", "group", "ym"]).expiry_dt.transform("max")
    ex["kind"] = np.where(ex.expiry_dt == last_in_month, "monthly", "weekly")
    lead = (ex.expiry_dt - ex.first_seen).dt.days
    ex.loc[(ex.kind == "monthly") & (lead > 100), "kind"] = "long_dated"
    ex = ex[["symbol", "group", "expiry", "weekday", "kind", "has_futures", "has_options", "first_seen", "last_seen",
             "last_traded"]].sort_values(["group", "symbol", "expiry"])
    lots = pd.concat([pd.read_csv(get(f)) for f in sorted(files) if f.startswith("reference/parts/lots_")])
    lots["has_fut"] = lots.has_fut.astype(str).str.lower().eq("true")
    lots["instrument"] = lots.instrument.fillna("ALL") if "instrument" in lots else "ALL"
    C = ["symbol", "expiry", "instrument"]
    lots = lots.sort_values(C + ["date"]).reset_index(drop=True)
    # A contract's lot can change during its life (NSE revises far-month lots), so keep it per session.
    lots["dt"] = pd.to_datetime(lots.date)
    lots["first_seen"] = lots.groupby(C).dt.transform("min")
    # A derived lot seen in fewer than 5 confident sessions of the symbol is treated as a coincidence (an OI GCD that
    # also happens to be divisible by a near number, e.g. 51 instead of 50) and resolved like other unsure sessions.
    hi = lots.confidence.eq("high")
    n = lots[hi].groupby(["symbol", "lot_size"]).size().rename("n_seen")
    lots = lots.merge(n, on=["symbol", "lot_size"], how="left")
    lots.loc[hi.values & (lots.n_seen.fillna(0) < 5).values, "confidence"] = "low"
    lots = lots.drop(columns="n_seen").sort_values(C + ["date"]).reset_index(drop=True)
    good = lots.confidence.isin(["published", "high"])
    anchor = good & lots.has_fut
    # Lot for new contracts on each day: the lot of the farthest futures contract with a pinned lot.
    newest = lots[anchor].sort_values(["symbol", "dt", "expiry"]).groupby(["symbol", "dt"]).tail(1)[
        ["symbol", "dt", "lot_size"]].rename(columns={"lot_size": "new_lot"})
    lots["pick"], lots["listing_lot"] = resolve(lots, lots[anchor], newest)
    lots["lot"] = lots.lot_size.where(good)
    # Derived sessions without their own futures answer: a lot the symbol actually had that divides the contract's
    # OI GCD, preferring the lot in force when the contract was listed (contracts keep their listing lot), else the
    # most recent one. Checked below against NSE's published lots for option-only contracts.
    lots["lot"] = lots.lot.fillna(lots.pick)
    # Then the same contract's nearest resolved session, then same-symbol lots that session, then the last one.
    lots["lot"] = lots.groupby(C).lot.transform(lambda s: s.ffill().bfill())
    if lots.lot.isna().any():
        conf_day = lots[good].groupby(["symbol", "date"]).lot_size.agg(lambda s: s.mode().iloc[0]).rename("day_lot")
        lots = lots.merge(conf_day, on=["symbol", "date"], how="left")
        lots["lot"] = lots.lot.fillna(lots.day_lot)
        lots = lots.drop(columns="day_lot").sort_values(C + ["date"]).reset_index(drop=True)
        good = lots.confidence.isin(["published", "high"])
    lots["filled"] = ~good & lots.lot.notna()
    lots["lot"] = lots.lot.fillna(lots.lot_size).astype(int)
    k = C
    chg = (lots[k] != lots[k].shift()).any(axis=1) | (lots.lot != lots.lot.shift()) | (lots.method != lots.method.shift())
    lots["run"] = chg.cumsum()
    rng = lots.groupby("run").agg(symbol=("symbol", "first"), expiry=("expiry", "first"), instrument=("instrument", "first"), from_date=("date", "min"),
                                  to_date=("date", "max"), lot_size=("lot", "first"), method=("method", "first"),
                                  confidence=("confidence", lambda s: s.mode().iloc[0]),
                                  sessions=("date", "size")).reset_index(drop=True)
    # Near-month view: the lot of each symbol's nearest expiry on each session, as date ranges
    nm = lots[lots.has_fut & (lots.expiry >= lots.date)].sort_values(["symbol", "date", "expiry"]).groupby(["symbol", "date"]).head(1)
    c2 = (nm.symbol != nm.symbol.shift()) | (nm.lot != nm.lot.shift())
    nm = nm.assign(run=c2.cumsum()).groupby("run").agg(
        symbol=("symbol", "first"), from_date=("date", "min"), to_date=("date", "max"), lot_size=("lot", "first"),
        method=("method", "first"), sessions=("date", "size")).reset_index(drop=True)
    # Current lot: the lot of the farthest futures expiry on each session, i.e. the newest futures contract.
    # NSE applies a revised lot to newly listed contracts first, so this shows the lot for fresh positions.
    far = lots[lots.has_fut].groupby(["symbol", "date"]).expiry.max().rename("far")
    cur = lots[lots.has_fut & lots.confidence.isin(["published", "high"])].sort_values(["symbol", "date", "expiry"]).groupby(
        ["symbol", "date"]).tail(1).merge(far, on=["symbol", "date"])
    # sessions where the farthest futures contract has no pinned lot are skipped (the previous range carries on)
    cur = cur[cur.expiry == cur.far].sort_values(["symbol", "date"])
    c3 = (cur.symbol != cur.symbol.shift()) | (cur.lot != cur.lot.shift())
    cur = cur.assign(run=c3.cumsum()).groupby("run").agg(
        symbol=("symbol", "first"), from_date=("date", "min"), to_date=("date", "max"), lot_size=("lot", "first"),
        method=("method", "first"), sessions=("date", "size")).reset_index(drop=True)
    os.makedirs(OUT, exist_ok=True)
    cur.to_csv(f"{OUT}/lot_sizes_current.csv", index=False)
    ex.to_csv(f"{OUT}/expiries.csv", index=False)
    rng.to_csv(f"{OUT}/lot_sizes.csv", index=False)
    nm.to_csv(f"{OUT}/lot_sizes_near_month.csv", index=False)
    stats = [json.load(open(get(f))) for f in sorted(files) if f.startswith("reference/parts/stats_")]
    val = [s for s in stats if s.get("validation")]
    lines = ["", "## Checks", ""]
    for s in val:
        v = s["validation"]
        lines.append(f"- {s['year']}: derived lot equals NSE's published lot on {v['derived_equals_published']:,} of "
                     f"{v['compared']:,} symbol-days ({100 * v['derived_equals_published'] / max(v['compared'], 1):.2f}%)")
    pv = lots[(lots.method == "published") & ~lots.has_fut & lots.pick.notna()]
    if len(pv):
        lines.append(f"- options contracts (no own futures, so no traded-value estimate), 2024-07 onward: the lot picked "
                     f"from the symbol's history and the OI GCD equals NSE's published lot on "
                     f"{int((pv.pick == pv.lot_size).sum()):,} of {len(pv):,} contract-days "
                     f"({100 * (pv.pick == pv.lot_size).mean():.2f}%)")
    d = lots[lots.method == "derived"]
    lines.append(f"- derived contract-sessions: {len(d):,}; high confidence {int((d.confidence == 'high').sum()):,}; "
                 f"from the symbol's lot history and OI GCD {int((~d.confidence.isin(['high']) & d.pick.notna()).sum()):,}; "
                 f"filled from neighbours {int((d.filled & d.pick.isna()).sum()):,}; "
                 f"left as estimated {int((~d.confidence.isin(['high']) & ~d.filled).sum()):,}")
    idx = ex[(ex.group == "index") & ex.symbol.isin(["NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "SENSEX"])]
    t = idx.assign(year=idx.expiry.str[:4]).pivot_table(index="year", columns=["symbol", "kind"], values="expiry",
                                                         aggfunc="count", fill_value=0)
    lines += ["", "## Index expiries per year", "", "```", t.to_string(), "```"]
    wd = idx[idx.kind == "weekly"].assign(year=idx.expiry.str[:4]).groupby(["symbol", "year"]).weekday.agg(
        lambda s: ", ".join(f"{k} {v}" for k, v in s.value_counts().items()))
    lines += ["", "## Weekly expiry weekdays", "", "```", wd.to_string(), "```"]
    nl = nm[nm.symbol.isin(["NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY"])]
    lines += ["", "## Index lot sizes (near-month contract)", "", "```", nl.to_string(index=False), "```"]
    cl = cur[cur.symbol.isin(["NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY"])]
    lines += ["", "## Index lot sizes (current lot: newest futures contract)", "", "```", cl.to_string(index=False), "```"]
    open(f"{OUT}/README.md", "w").write(README + "\n".join(lines) + "\n")
    api.upload_folder(repo_id=rid, repo_type="dataset", folder_path=OUT, path_in_repo="reference",
                      allow_patterns=["README.md", "expiries.csv", "lot_sizes.csv", "lot_sizes_near_month.csv", "lot_sizes_current.csv"], commit_message="reference tables")
    print(f"expiries {len(ex):,}, lot ranges {len(rng):,}")
    print(f"{len(lines)} check lines written to reference/README.md on HF")


if __name__ == "__main__":
    year(int(sys.argv[2])) if sys.argv[1] == "year" else finish()
