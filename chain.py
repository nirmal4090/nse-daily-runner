#!/usr/bin/env python3
"""End-of-day option chains from the F&O bhavcopy (no Kite, no NSE API).

NSE's live option-chain API refuses GitHub runners, but the F&O bhavcopy lists every option contract each
session with its close, settlement price, OI, change in OI, volume and the underlying's close. This script
turns it into chains: one row per (symbol, expiry, strike) with CE and PE side by side.

  python chain.py --missing                         # build chain files for every day lacking them:
                                                    #   chain_<INDEX>.csv  nearest 2 expiries, strikes within 8% (viewable on GitHub)
                                                    #   index_option_chain.csv.gz  every expiry and strike
  python chain.py NIFTY --date 2026-12-03           # print the nearest NIFTY expiry
  python chain.py RELIANCE --date 2026-12-03 --expiry 2026-12-29 --out reliance.csv
"""
import argparse
import glob
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
COLS = {"ClsPric": "close", "LastPric": "ltp", "SttlmPric": "settle", "OpnIntrst": "oi",
        "ChngInOpnIntrst": "chg_oi", "TtlTradgVol": "volume", "TtlTrfVal": "turnover"}


def load(day_dir):
    return pd.read_csv(os.path.join(day_dir, "fo_bhav.csv.gz"), low_memory=False)


def chains(fo: pd.DataFrame, kinds=("IDO", "STO")) -> pd.DataFrame:
    o = fo[fo["FinInstrmTp"].isin(kinds)].copy()
    o = o.rename(columns={"TckrSymb": "symbol", "XpryDt": "expiry", "StrkPric": "strike", "OptnTp": "type",
                          "UndrlygPric": "underlying", "TradDt": "date", "NewBrdLotQty": "lot", **COLS})
    keys = ["date", "symbol", "expiry", "strike"]
    wide = o.pivot_table(index=keys, columns="type", values=list(COLS.values()), aggfunc="first")
    wide.columns = [f"{t.lower()}_{c}" for c, t in wide.columns]
    meta = o.groupby(keys)[["underlying", "lot"]].first()
    out = meta.join(wide).reset_index().sort_values(["symbol", "expiry", "strike"])
    order = ["date", "symbol", "expiry", "strike", "underlying", "lot"]
    order += [f"ce_{c}" for c in COLS.values()] + [f"pe_{c}" for c in COLS.values()]
    return out.reindex(columns=order)


def near(c: pd.DataFrame, expiries=2, band=0.08) -> pd.DataFrame:
    """The nearest expiries, strikes within +/-band of the underlying: small enough for GitHub's table view."""
    keep = sorted(c["expiry"].unique())[:expiries]
    c = c[c["expiry"].isin(keep)]
    return c[(c["strike"] - c["underlying"]).abs() <= band * c["underlying"]]


def lot_sizes(fo: pd.DataFrame) -> pd.DataFrame:
    """Lot size of every F&O underlying and expiry that day (the bhavcopy's NewBrdLotQty)."""
    t = fo.rename(columns={"TckrSymb": "symbol", "XpryDt": "expiry", "NewBrdLotQty": "lot", "TradDt": "date"})
    return (t.groupby(["date", "symbol", "expiry"])["lot"].first().reset_index()
             .sort_values(["symbol", "expiry"]))


def build_missing():
    n = 0
    for f in sorted(glob.glob(os.path.join(ROOT, "data", "*", "*", "*", "fo_bhav.csv.gz"))):
        d = os.path.dirname(f)
        full = os.path.join(d, "index_option_chain.csv.gz")
        lots = os.path.join(d, "lot_sizes.csv")
        if os.path.exists(full) and glob.glob(os.path.join(d, "chain_*.csv")) and os.path.exists(lots):
            continue
        fo = load(d)
        lot_sizes(fo).to_csv(lots, index=False)
        c = chains(fo, kinds=("IDO",))
        c.to_csv(full, index=False, compression="gzip")
        for sym, part in c.groupby("symbol"):
            near(part).to_csv(os.path.join(d, f"chain_{sym}.csv"), index=False)
        print("built chains for", os.path.relpath(d, ROOT))
        n += 1
    print(f"{n} day(s) of chains built")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("symbol", nargs="?")
    ap.add_argument("--date")
    ap.add_argument("--expiry", help="YYYY-MM-DD (default: nearest)")
    ap.add_argument("--out")
    ap.add_argument("--missing", action="store_true")
    a = ap.parse_args()
    if a.missing:
        return build_missing()
    if not (a.symbol and a.date):
        ap.error("give SYMBOL and --date, or --missing")
    y, m, dd = a.date.split("-")
    c = chains(load(os.path.join(ROOT, "data", y, m, dd)))
    c = c[c["symbol"] == a.symbol.upper()]
    if c.empty:
        sys.exit(f"no options for {a.symbol} on {a.date}")
    c = c[c["expiry"] == (a.expiry or c["expiry"].min())]
    c.to_csv(a.out or sys.stdout, index=False)


if __name__ == "__main__":
    main()
