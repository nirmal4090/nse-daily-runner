#!/usr/bin/env python3
"""FII and DII daily flows as shown on Moneycontrol's FII/DII page (provisional NSE figures, Rs crore).

The page lists the last ~30 sessions. Each run merges them into one growing file:
  moneycontrol/fii_dii.csv  date, fii_cash, dii_cash, fii_index_fut, fii_index_opt, fii_stock_fut, fii_stock_opt,
                            nifty_close, nifty_change_pct, sensex_close, sensex_change_pct
One page request per run, for personal research.
  python mc_fiidii.py --out moneycontrol
"""
import argparse
import csv
import json
import os
import re
import time

import requests

URL = "https://www.moneycontrol.com/markets/fii-dii-data/"
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128 Safari/537.36"
MAP = {"fii_cash": "fiiCM", "dii_cash": "diiCM", "fii_index_fut": "fiiIdxFut", "fii_index_opt": "fiiIdxOpt",
       "fii_stock_fut": "fiiStkFut", "fii_stock_opt": "fiiStkOpt", "nifty_close": "niftyClose",
       "nifty_change_pct": "niftyChangePer", "sensex_close": "sensexClose", "sensex_change_pct": "sensexChangePer"}
COLS = ["date"] + list(MAP) + ["fii_buy", "fii_sell", "dii_buy", "dii_sell"]
HIST = {"fii_buy": "fii_buy_cr", "fii_sell": "fii_sell_cr", "dii_buy": "dii_buy_cr", "dii_sell": "dii_sell_cr",
        "fii_cash": "fii_net_cr", "dii_cash": "dii_net_cr"}


def num(x):
    return str(x).replace(",", "").strip() if x not in (None, "", "-") else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="moneycontrol")
    ap.add_argument("--merge", help="older Moneycontrol history CSV (date, fii/dii buy, sell, net); fills gaps only")
    a = ap.parse_args()
    for i in range(3):   # the page sometimes answers 403 for a while; it keeps 30 sessions, so a later run catches up
        r = requests.get(URL, headers={"User-Agent": UA}, timeout=60)
        if r.ok:
            break
        print(f"Moneycontrol answered {r.status_code}, try {i + 1}/3", flush=True)
        time.sleep(30 * (i + 1))
    r.raise_for_status()
    m = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', r.text, re.S)
    if not m:
        raise SystemExit("Moneycontrol page layout changed: no __NEXT_DATA__")
    rows = json.loads(m.group(1))["props"]["pageProps"]["FiiDiiData"]["fiiDiiData"]
    new = {x["date"]: {"date": x["date"], **{k: num(x.get(v)) for k, v in MAP.items()}} for x in rows if x.get("date")}
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "fii_dii.csv")
    old = {r["date"]: r for r in csv.DictReader(open(path))} if os.path.exists(path) else {}
    for d, row in new.items():   # newer page values win (provisional figures can be revised)
        old[d] = {**old.get(d, {}), **{k: v for k, v in row.items() if v != ""}}
    if a.merge and os.path.exists(a.merge):
        mismatch = 0
        for h in csv.DictReader(open(a.merge)):
            t = old.setdefault(h["date"], {"date": h["date"]})
            for k, hk in HIST.items():
                hv = num(h.get(hk))
                if hv and not t.get(k):
                    t[k] = hv
                elif hv and k.endswith("cash") and abs(float(t[k]) - float(hv)) > 0.01:
                    mismatch += 1
        print(f"merged {a.merge}; {mismatch} net values differ from the page (page kept)")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        for d in sorted(old):
            w.writerow({c: old[d].get(c, "") for c in COLS})
    print(f"moneycontrol: {len(new)} sessions on the page ({min(new)} to {max(new)}), {len(old)} stored")


if __name__ == "__main__":
    main()
