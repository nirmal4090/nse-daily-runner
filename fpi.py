#!/usr/bin/env python3
"""Daily FPI (FII) investment flows from NSDL, the official record, back to 2000.

NSDL's archive page returns every day of a month up to the date asked for, so one request per month is
enough. Saved to fpi/YYYY-MM.csv (one row per day, asset class and route):
  date, asset, route, gross_purchases_cr, gross_sales_cr, net_cr, net_usd_mn, usd_inr

  python fpi.py --out fpi                    # current month (and last month in the first days of a month)
  python fpi.py --out fpi --from 2000-01     # every month since then
NSDL doesn't publish DII flows; those only come from NSE (see mac/).
"""
import argparse
import csv
import os
import re
import time
from datetime import date, datetime, timedelta

import requests
from bs4 import BeautifulSoup

URL = "https://www.fpi.nsdl.co.in/web/Reports/Archive.aspx"
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128 Safari/537.36"
DATE = re.compile(r"^\d{2}-[A-Za-z]{3}-\d{4}$")
ROUTES = ("stock exchange", "primary market", "sub-total", "sub total")
COLS = ["date", "asset", "route", "gross_purchases_cr", "gross_sales_cr", "net_cr", "net_usd_mn", "usd_inr"]


def num(x):
    x = x.replace(",", "").replace("Rs.", "").replace("Rs", "").strip()
    neg = x.startswith("(") and x.endswith(")")
    x = x.strip("()").strip()
    try:
        v = float(x)
    except ValueError:
        return None
    return -v if neg else v


def parse(html, month_prefix):
    """Rows of the FPI investments table (the first table with 'Gross Purchases')."""
    b = BeautifulSoup(html, "lxml")
    out, cur_date, cur_asset = [], None, ""
    for t in b.find_all("table"):
        # Only this table's own rows and cells: some years nest other tables inside the investments table.
        rows = [[c.get_text(" ", strip=True) for c in tr.find_all(["td", "th"]) if c.find_parent("tr") is tr]
                for tr in t.find_all("tr") if tr.find_parent("table") is t]
        if not any("Gross Purchases" in " ".join(r) for r in rows) or any("Derivative" in " ".join(r) for r in rows[:3]):
            continue
        for cells in rows:
            cells = [c for c in cells if c != ""]
            if not cells or cells[0].startswith(("Total", "Grand", "Reporting", "Daily", "Debt/", "No of", "The data")):
                if cells and cells[0].startswith(("Total", "Grand")):
                    cur_date = None   # month/year totals follow; ignore until the next dated row
                continue
            if DATE.match(cells[0]):
                cur_date = datetime.strptime(cells.pop(0), "%d-%b-%Y").date().isoformat()
                cur_asset = ""
            if not cur_date or not cur_date.startswith(month_prefix):
                continue
            labels, nums = [], []
            for c in cells:
                (nums if num(c) is not None or c == "" else labels).append(c)
            if not nums:
                continue
            if len(labels) >= 2:
                cur_asset, route = labels[0], labels[1]
            elif len(labels) == 1 and labels[0].lower().startswith(ROUTES):
                route = labels[0]
            elif len(labels) == 1:
                cur_asset, route = labels[0], ""
            else:
                route = ""
            v = [num(x) for x in nums] + [None] * 5
            out.append({"date": cur_date, "asset": cur_asset, "route": route, "gross_purchases_cr": v[0],
                        "gross_sales_cr": v[1], "net_cr": v[2], "net_usd_mn": v[3], "usd_inr": v[4]})
        break
    return out


def fetch_month(s, y, m):
    nxt = date(y + (m == 12), m % 12 + 1, 1)
    asked = min(nxt - timedelta(days=1), date.today())
    page = BeautifulSoup(s.get(URL, timeout=60).text, "lxml")
    form = {i.get("name"): i.get("value", "") for i in page.find_all("input") if i.get("name")}
    d = asked.strftime("%d-%b-%Y")
    form.update({"txtDate": d, "hdnDate": d, "hdnFlag": "", "__EVENTTARGET": "btnSubmit1", "__EVENTARGUMENT": ""})
    r = s.post(URL, data=form, timeout=90)
    r.raise_for_status()
    return parse(r.text, f"{y}-{m:02d}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="fpi")
    ap.add_argument("--from", dest="start", help="YYYY-MM: fetch every month from here")
    ap.add_argument("--skip", nargs="*", default=[], help="YYYY-MM months to skip (already stored)")
    a = ap.parse_args()
    today = date.today()
    if a.start:
        y, m = map(int, a.start.split("-"))
        months = []
        while (y, m) <= (today.year, today.month):
            months.append((y, m))
            y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    else:
        months = [(today.year, today.month)]
        if today.day <= 7:
            p = today.replace(day=1) - timedelta(days=1)
            months.insert(0, (p.year, p.month))
    recent = {(today.year, today.month)}
    s = requests.Session()
    s.headers.update({"User-Agent": UA})
    os.makedirs(a.out, exist_ok=True)
    for y, m in months:
        key = f"{y}-{m:02d}"
        if key in a.skip and (y, m) not in recent:
            continue
        for i in range(3):
            try:
                rows = fetch_month(s, y, m)
                break
            except requests.RequestException as e:
                print(f"{key}: {type(e).__name__}, retrying")
                time.sleep(5 * (i + 1))
        else:
            print(f"{key}: FAILED")
            continue
        with open(os.path.join(a.out, f"{key}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLS)
            w.writeheader()
            w.writerows(rows)
        print(f"{key}: {len({r['date'] for r in rows})} days, {len(rows)} rows")
        time.sleep(1.5)


if __name__ == "__main__":
    main()
