#!/usr/bin/env python3
"""Download one year of NSE history into hist/<year>/ (resumable).

  python backfill.py 2005            # fetch what's missing for 2005
  python backfill.py 2005 --until 2026-11-27

Files are kept as NSE serves them (zips stay zips; CSV/DAT files are gzipped), one folder per dataset:
  cm_bhav/      equity bhavcopy, every symbol and series     from 2000 (old format until 2024-07-05, UDiFF after)
  fo_bhav/      F&O bhavcopy, every contract                 from 2000-06-12 (old format until 2024-07-05)
  delivery/     MTO_*.DAT until 2019, sec_bhavdata_full from 2020
  participant/  F&O OI and volume by client type             from 2012
  indices/      ind_close_all (all NSE indices)              patchy before ~2013; 404s are normal
  fo_ban/       securities in the F&O ban period              requested from 2008
  fii_stats/    FII derivatives statistics (xls)              requested from 2008

A weekday with no equity bhavcopy is a holiday and nothing else is requested for it. hist/<year>/manifest.json
records every file as OK / NO_FILE / FAILED; a rerun only retries what isn't OK.
"""
import argparse
import gzip
import json
import os
import time
from datetime import date, timedelta

import requests

ROOT = os.path.dirname(os.path.abspath(__file__))
A = "https://nsearchives.nseindia.com"
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128 Safari/537.36"
UDIFF_FROM = date(2024, 7, 8)
GAP = 1.0


def urls(d: date) -> dict:
    ymd, dmy, mon, dmY = d.strftime("%Y%m%d"), d.strftime("%d%m%Y"), d.strftime("%b").upper(), d.strftime("%d%b%Y").upper()
    u = {}
    if d >= UDIFF_FROM:
        u["cm_bhav"] = (f"{A}/content/cm/BhavCopy_NSE_CM_0_0_0_{ymd}_F_0000.csv.zip", "zip")
        u["fo_bhav"] = (f"{A}/content/fo/BhavCopy_NSE_FO_0_0_0_{ymd}_F_0000.csv.zip", "zip")
    else:
        u["cm_bhav"] = (f"{A}/content/historical/EQUITIES/{d.year}/{mon}/cm{dmY}bhav.csv.zip", "zip")
        if d >= date(2000, 6, 12):
            u["fo_bhav"] = (f"{A}/content/historical/DERIVATIVES/{d.year}/{mon}/fo{dmY}bhav.csv.zip", "zip")
    if d.year >= 2020:
        u["delivery"] = (f"{A}/products/content/sec_bhavdata_full_{dmy}.csv", "csv.gz")
    else:
        u["delivery"] = (f"{A}/archives/equities/mto/MTO_{dmy}.DAT", "dat.gz")
    if d >= date(2012, 1, 2):
        u["participant_oi"] = (f"{A}/content/nsccl/fao_participant_oi_{dmy}.csv", "csv.gz")
        u["participant_vol"] = (f"{A}/content/nsccl/fao_participant_vol_{dmy}.csv", "csv.gz")
    u["indices"] = (f"{A}/content/indices/ind_close_all_{dmy}.csv", "csv.gz")
    if d.year >= 2008:   # added 2026-12-04; 404s before NSE started these are recorded NO_FILE
        u["fo_ban"] = (f"{A}/archives/fo/sec_ban/fo_secban_{dmy}.csv", "csv.gz")
        u["fii_stats"] = (f"{A}/content/fo/fii_stats_{d:%d}-{MONTHS[d.month - 1]}-{d.year}.xls", "xls.gz")
    return u


MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def folder(name):
    return "participant" if name.startswith("participant") else name


def get(s, url):
    reason = "?"
    for i in range(4):
        try:
            r = s.get(url, timeout=90)
            time.sleep(GAP)
            if r.status_code == 404:
                return "NO_FILE", b""
            head = r.content[:300].lower()
            if r.status_code == 200 and r.content and b"<html" not in head and b"<!doctype" not in head:
                return "OK", r.content
            reason = f"http {r.status_code}"
        except requests.RequestException as e:
            reason = type(e).__name__
        time.sleep(5 * (i + 1))
    return f"FAILED:{reason}", b""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("year", type=int)
    ap.add_argument("--until", help="last date to fetch (YYYY-MM-DD)")
    ap.add_argument("--minutes", type=float, default=290, help="stop after this long (a rerun continues)")
    ap.add_argument("--max-failures", type=int, default=25, help="stop after this many consecutive failures")
    a = ap.parse_args()
    base = os.path.join(ROOT, "hist", str(a.year))
    os.makedirs(base, exist_ok=True)
    mpath = os.path.join(base, "manifest.json")
    man = json.load(open(mpath)) if os.path.exists(mpath) else {}
    end = min(date(a.year, 12, 31), date.fromisoformat(a.until) if a.until else date.today())
    s = requests.Session()
    s.headers.update({"User-Agent": UA, "Referer": "https://www.nseindia.com/"})
    special = set()
    sp = os.path.join(os.path.dirname(os.path.abspath(__file__)), "special_sessions.txt")
    if os.path.exists(sp):   # weekend trading sessions (Muhurat, budget Saturdays, DR drills)
        special = {l.strip() for l in open(sp) if l.strip() and not l.startswith("#")}
    d, streak, fetched = date(a.year, 1, 1), 0, 0
    stop_at = time.time() + a.minutes * 60
    while d <= end:
        if d.weekday() < 5 or d.isoformat() in special:
            key = d.isoformat()
            day = man.setdefault(key, {})
            if day.get("_holiday") or day.get("_in_data"):   # _in_data: the daily collector has this day in data/
                d += timedelta(days=1)
                continue
            for name, (url, kind) in urls(d).items():
                if day.get(name) in ("OK", "NO_FILE"):
                    continue
                status, body = get(s, url)
                fetched += 1
                if status == "OK":
                    ext = "csv.zip" if kind == "zip" else kind
                    p = os.path.join(base, folder(name), f"{name}_{d:%Y%m%d}.{ext}")
                    os.makedirs(os.path.dirname(p), exist_ok=True)
                    if kind == "zip":
                        open(p, "wb").write(body)
                    else:
                        with gzip.open(p, "wb", compresslevel=9) as f:
                            f.write(body)
                day[name] = status
                streak = streak + 1 if status.startswith("FAILED") else 0
                if name == "cm_bhav" and status == "NO_FILE":
                    man[key] = {"_holiday": True}
                    break
            json.dump(man, open(mpath, "w"), indent=0, sort_keys=True)
            if time.time() > stop_at:
                print(f"time limit reached at {key}; rerun to continue")
                break
            if streak >= a.max_failures:
                print(f"stopping: {streak} consecutive failures (NSE may be throttling); rerun to resume")
                break
            if d.day == 1 or d.weekday() == 0:
                print(f"{key}  requests so far {fetched}", flush=True)
        d += timedelta(days=1)
    sessions = sum(1 for v in man.values() if not v.get("_holiday") and not v.get("_in_data"))
    failed = sorted(f"{k} {n}" for k, v in man.items() for n, st in v.items() if str(st).startswith("FAILED"))
    summary = {"year": a.year, "sessions": sessions, "holidays": sum(1 for v in man.values() if v.get("_holiday")),
               "in_daily_data": sum(1 for v in man.values() if v.get("_in_data")),
               "files_ok": {n: sum(1 for v in man.values() if v.get(n) == "OK")
                            for n in ("cm_bhav", "fo_bhav", "delivery", "participant_oi", "participant_vol", "indices",
                                      "fo_ban", "fii_stats")},
               "failed": failed, "complete_through": max(man) if man else None}
    json.dump(summary, open(os.path.join(base, "summary.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "failed"}), f"failed={len(failed)}")


if __name__ == "__main__":
    main()
