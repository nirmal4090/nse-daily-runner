#!/usr/bin/env python3
"""Daily index history from niftyindices.com (NSE Indices), 2000 onward: one CSV per index.

  index_history/<INDEX>.csv   date, open, high, low, close, tri, tri_net, pe, pb, div_yield

NSE's ind_close_all archive only starts around 2012; this fills the years before (and checks the rest).
Blank fields mean NSE Indices doesn't publish that value for the date (e.g. Bank Nifty OHLC before ~2005).
  python index_history.py --out index_history [--start 2000] [--only "NIFTY 50"]
"""
import argparse
import csv
import json
import os
import time
from datetime import date, datetime, timedelta

import requests

UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128 Safari/537.36"
REF = "https://www.niftyindices.com/reports/historical-data"
BASE = "https://www.niftyindices.com/BackPage/"
INDICES = ["NIFTY 50", "NIFTY NEXT 50", "NIFTY 100", "NIFTY 200", "NIFTY 500", "NIFTY MIDCAP 50", "NIFTY MIDCAP 100",
           "NIFTY MIDCAP 150", "NIFTY SMALLCAP 100", "NIFTY SMALLCAP 250", "NIFTY BANK", "NIFTY FINANCIAL SERVICES",
           "NIFTY PRIVATE BANK", "NIFTY PSU BANK", "NIFTY IT", "NIFTY AUTO", "NIFTY FMCG", "NIFTY PHARMA",
           "NIFTY METAL", "NIFTY REALTY", "NIFTY ENERGY", "NIFTY INFRASTRUCTURE", "NIFTY MEDIA", "NIFTY MIDCAP SELECT",
           "NIFTY COMMODITIES", "NIFTY CPSE", "NIFTY PSE", "NIFTY SERVICES SECTOR", "NIFTY MNC", "NIFTY CONSUMPTION"]
COLS = ["date", "open", "high", "low", "close", "tri", "tri_net", "pe", "pb", "div_yield"]


def val(x):
    x = (x or "").replace(",", "").strip()
    return "" if x in ("", "-") else x


class NI:
    def __init__(self):
        self.s = requests.Session()
        self.s.headers.update({"User-Agent": UA})
        self.s.get(REF, timeout=30)

    def get(self, ep, name, start, end):
        body = {"cinfo": "{'name':'%s','startDate':'%s','endDate':'%s','indexName':'%s'}"
                % (name, start.strftime("%d-%b-%Y"), end.strftime("%d-%b-%Y"), name)}
        for i in range(3):
            try:
                r = self.s.post(BASE + ep, data=json.dumps(body), timeout=90,
                                headers={"Content-Type": "application/json; charset=utf-8",
                                         "X-Requested-With": "XMLHttpRequest", "Referer": REF})
                time.sleep(0.8)
                j = r.json()
                d = j.get("d", j) if isinstance(j, dict) else j
                return json.loads(d) if isinstance(d, str) else d
            except (requests.RequestException, ValueError):
                time.sleep(5 * (i + 1))
        raise RuntimeError(f"{ep} {name} {start} failed")


def day(s):
    return datetime.strptime(s.strip(), "%d %b %Y").date().isoformat()


def fetch_index(ni, name, start_year):
    rows = {}
    start = date(start_year, 1, 1)
    while start <= date.today():
        end = min(date(start.year, 12, 31), date.today())
        for x in ni.get("getHistoricaldatatabletoString", name, start, end):
            r = rows.setdefault(day(x["HistoricalDate"]), {})
            r.update(open=val(x.get("OPEN")), high=val(x.get("HIGH")), low=val(x.get("LOW")), close=val(x.get("CLOSE")))
        for x in ni.get("getTotalReturnIndexString", name, start, end):
            rows.setdefault(day(x["Date"]), {}).update(tri=val(x.get("TotalReturnsIndex")), tri_net=val(x.get("NTR_Value")))
        for x in ni.get("getpepbHistoricaldataDBtoString", name, start, end):
            rows.setdefault(day(x["DATE"]), {}).update(pe=val(x.get("pe")), pb=val(x.get("pb")),
                                                       div_yield=val(x.get("divYield")))
        start = end + timedelta(days=1)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="index_history")
    ap.add_argument("--start", type=int, default=2000)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ni = NI()
    summary = []
    for name in a.only or INDICES:
        try:
            rows = fetch_index(ni, name, a.start)
        except RuntimeError as e:
            print("FAILED", e)
            summary.append((name, 0, "", ""))
            continue
        if not rows:
            print(f"{name}: no data")
            summary.append((name, 0, "", ""))
            continue
        with open(os.path.join(a.out, name.replace(" ", "_") + ".csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLS)
            w.writeheader()
            for d in sorted(rows):
                w.writerow({"date": d, **{c: rows[d].get(c, "") for c in COLS[1:]}})
        first, last = min(rows), max(rows)
        print(f"{name}: {len(rows)} days {first} to {last}", flush=True)
        summary.append((name, len(rows), first, last))
    with open(os.path.join(a.out, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["index", "days", "first", "last"])
        w.writerows(summary)


if __name__ == "__main__":
    main()
