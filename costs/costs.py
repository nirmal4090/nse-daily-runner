#!/usr/bin/env python3
"""Statutory trading costs on NSE for any date since 2000, from costs/rates.csv (brokerage is yours to add).

    from costs.costs import charges
    charges("2024-11-05", "options", "sell", premium_value=7_500)            # one Nifty lot sold at 100 x 75
    charges("2019-03-01", "futures", "buy", turnover=1_000_000, brokerage=20)

Segments: equity_delivery, equity_intraday, futures, options. For options pass premium_value (premium x qty);
for an exercised option also pass exercise_value (intrinsic value x qty from 2016-06, settlement value x qty before).
Exchange fee = NSE's top slab (what retail brokers pass on); IPFT from 2023-04; GST/service tax on brokerage +
exchange fee + SEBI fee. Rows marked low confidence in rates.csv (pre-2009 exchange fees, pre-2017 SEBI fee,
pre-Jul-2020 state stamp duty) are approximations; the result says which rows were used.
"""
import os
from functools import lru_cache

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


@lru_cache(maxsize=1)
def table():
    t = pd.read_csv(os.path.join(HERE, "rates.csv"), dtype={"from_date": str, "to_date": str})
    t["to_date"] = t.to_date.fillna("9999-12-31")
    return t


def rate(charge, segment, side, date):
    t = table()
    seg_alias = {"equity_delivery": ["equity_delivery", "equity", "all"], "equity_intraday": ["equity_intraday", "equity", "all"],
                 "futures": ["futures", "all"], "options": ["options", "all"], "options_exercise": ["options_exercise"]}
    m = t[(t.charge == charge) & t.segment.isin(seg_alias[segment]) & (t.from_date <= date) & (t.to_date >= date)
          & ((t.side == side) | (t.side == "both"))]
    if m.empty:
        return 0.0, None
    r = m.iloc[0]
    return float(r.rate_pct) / 100, r


def charges(date, segment, side, turnover=None, premium_value=None, exercise_value=None, brokerage=0.0):
    date = str(date)[:10]
    used, out = [], {}
    if segment == "options":
        r, row = rate("stt", "options", side, date)
        base = premium_value
        if row is not None and row.basis == "notional":
            base = turnover if turnover is not None else premium_value   # before Jun 2008: strike + premium value
        out["stt"] = r * (base or 0)
        value = premium_value or 0
    else:
        r, row = rate("stt", segment, side, date)
        out["stt"] = r * (turnover or 0)
        value = turnover or 0
    used.append(row)
    if exercise_value:
        r, row = rate("stt", "options_exercise", "buy", date)
        out["stt"] += r * exercise_value
        used.append(row)
    for ch in ("exchange_txn", "ipft", "sebi_fee", "stamp_duty"):
        r, row = rate(ch, segment, side, date)
        out[ch] = r * value
        used.append(row)
    r, row = rate("tax_on_charges", segment, side, date)
    out["gst"] = r * (brokerage + out["exchange_txn"] + out["sebi_fee"])
    used.append(row)
    out["brokerage"] = brokerage
    out = {k: round(v, 4) for k, v in out.items()}
    out["total"] = round(sum(out.values()), 4)
    out["low_confidence"] = sorted({f"{u.charge}:{u.segment}" for u in used if u is not None and u.confidence == "low"})
    return out


if __name__ == "__main__":
    print(charges("2024-11-05", "options", "sell", premium_value=7500, brokerage=20))
    print(charges("2026-06-01", "options", "sell", premium_value=7500, brokerage=20))
    print(charges("2019-03-01", "futures", "sell", turnover=1_000_000, brokerage=20))
    print(charges("2007-03-01", "equity_delivery", "buy", turnover=100_000))
