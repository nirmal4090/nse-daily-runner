#!/usr/bin/env python3
"""Download NSE's end-of-day files for one or more sessions into data/YYYY/MM/DD/.

Usage:
  python collect.py                  # today (IST) plus any gaps in the last 7 weekdays
  python collect.py --date 2026-12-02
  python collect.py --days 0         # today only

Big files (bhavcopies, delivery) are saved gzipped, the rest as plain files GitHub can show as tables. A day's status.json records, per file, OK / NO_FILE (404, holiday or not
published) / FAILED (blocked, timeout, HTML error page). Files already saved are skipped, so reruns are cheap.
Snapshot files (bulk/block deals, lot sizes, FII/DII flows) are only offered for the current day, so they
can only be fetched on the day itself.

Personal research only: NSE's data policy does not allow redistributing these files. Keep the repo private.
"""
import argparse
import gzip
import io
import json
import os
import sys
import time
import zipfile
from datetime import date, datetime, timedelta, timezone

import requests

IST = timezone(timedelta(hours=5, minutes=30))
ARCH = "https://nsearchives.nseindia.com"
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128 Safari/537.36"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
ROOT = os.path.dirname(os.path.abspath(__file__))
GAP = 0.5  # seconds between requests


def daily_files(d: date) -> dict:
    """name -> (url, kind). kind 'zip' = unzip the single CSV inside; 'raw' = save as served."""
    ymd, dmy = d.strftime("%Y%m%d"), d.strftime("%d%m%Y")
    return {
        "cm_bhav.csv": (f"{ARCH}/content/cm/BhavCopy_NSE_CM_0_0_0_{ymd}_F_0000.csv.zip", "zip"),
        "fo_bhav.csv": (f"{ARCH}/content/fo/BhavCopy_NSE_FO_0_0_0_{ymd}_F_0000.csv.zip", "zip"),
        "delivery.csv": (f"{ARCH}/products/content/sec_bhavdata_full_{dmy}.csv", "raw"),
        "participant_oi.csv": (f"{ARCH}/content/nsccl/fao_participant_oi_{dmy}.csv", "raw"),
        "participant_vol.csv": (f"{ARCH}/content/nsccl/fao_participant_vol_{dmy}.csv", "raw"),
        "fo_ban.csv": (f"{ARCH}/archives/fo/sec_ban/fo_secban_{dmy}.csv", "raw"),
        "fii_stats.xls": (f"{ARCH}/content/fo/fii_stats_{d:%d}-{MONTHS[d.month - 1]}-{d.year}.xls", "raw"),
        "indices.csv": (f"{ARCH}/content/indices/ind_close_all_{dmy}.csv", "raw"),
    }


SNAPSHOTS = {  # current-day only
    "bulk_deals.csv": f"{ARCH}/content/equities/bulk.csv",
    "block_deals.csv": f"{ARCH}/content/equities/block.csv",
    "fo_lots.csv": f"{ARCH}/content/fo/fo_mktlots.csv",
}


def session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": UA, "Referer": "https://www.nseindia.com/", "Accept": "*/*",
                      "Accept-Language": "en-US,en;q=0.9"})
    return s


def get(s, url, tries=3):
    """(status, body). status: OK, NO_FILE or FAILED:<reason>."""
    reason = "?"
    for i in range(tries):
        try:
            r = s.get(url, timeout=60)
            time.sleep(GAP)
            if r.status_code == 404:
                return "NO_FILE", b""
            head = r.content[:300].lower()
            if r.status_code == 200 and r.content and b"<html" not in head and b"<!doctype" not in head:
                return "OK", r.content
            reason = f"http {r.status_code}" if r.status_code != 200 else "html page"
        except requests.RequestException as e:
            reason = type(e).__name__
        time.sleep(2 * (i + 1))
    return f"FAILED:{reason}", b""


# Big files stay gzipped; the rest are saved as plain files so GitHub shows them as tables.
GZIP = {"cm_bhav.csv", "fo_bhav.csv", "delivery.csv"}


def out_path(d, name):
    return os.path.join(day_dir(d), name + ".gz" if name in GZIP else name)


def write_file(path, body):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if path.endswith(".gz"):
        with gzip.open(path, "wb", compresslevel=9) as f:
            f.write(body)
    else:
        with open(path, "wb") as f:
            f.write(body)


def day_dir(d):
    return os.path.join(ROOT, "data", f"{d:%Y}", f"{d:%m}", f"{d:%d}")


def load_status(d):
    p = os.path.join(day_dir(d), "status.json")
    return json.load(open(p)) if os.path.exists(p) else {}


def save_status(d, st):
    os.makedirs(day_dir(d), exist_ok=True)
    with open(os.path.join(day_dir(d), "status.json"), "w") as f:
        json.dump(st, f, indent=1, sort_keys=True)


def collect_day(s, d: date, today: date) -> dict:
    st = load_status(d)
    if st.get("_holiday"):
        return st
    jobs = {k: v for k, v in daily_files(d).items()}
    if d == today:
        jobs.update({k: (u, "raw") for k, u in SNAPSHOTS.items()})
    changed = False
    weekend = d.weekday() >= 5
    if weekend:   # rare weekend session (Muhurat, budget day): try the equity bhavcopy first
        jobs = dict(sorted(jobs.items(), key=lambda kv: kv[0] != "cm_bhav.csv"))
    for name, (url, kind) in jobs.items():
        prev = st.get(name, {})
        if prev.get("status") == "OK":
            # NSE adds the debt/G-Sec and futures indices to ind_close_all later in the evening: a copy taken on the
            # session day itself is fetched once more on a later day so the stored file is NSE's complete one
            # Snapshots (bulk/block deals, ban list) show NSE's latest list, so a run just after midnight IST can save
            # the previous session's list under the new date; re-fetch them on every run of the day so the last run wins.
            refetch_snapshot = name in SNAPSHOTS and d == today
            if not refetch_snapshot and \
                    not (name == "indices.csv" and d < today and str(prev.get("checked_at", "")).startswith(d.isoformat())):
                continue
        if weekend and name != "cm_bhav.csv" and st.get("cm_bhav.csv", {}).get("status") != "OK":
            break
        status, body = get(s, url)
        if status == "OK" and kind == "zip":
            try:
                with zipfile.ZipFile(io.BytesIO(body)) as z:
                    body = z.read(z.namelist()[0])
            except zipfile.BadZipFile:
                status, body = "FAILED:bad zip", b""
        if status == "OK":
            write_file(out_path(d, name), body)
        st[name] = {"status": status, "url": url, "checked_at": datetime.now(IST).isoformat(timespec="seconds"),
                    **({"bytes": len(body)} if status == "OK" else {})}
        changed = True
        print(f"  {d} {name:22s} {status}", flush=True)
    if d == today:
        changed |= fetch_fii_dii(s, d, st)
    # Equity bhavcopy missing for a past weekday with nothing failing = market holiday.
    if d < today and st.get("cm_bhav.csv", {}).get("status") == "NO_FILE" and \
            all(v.get("status") == "NO_FILE" for k, v in st.items() if k in daily_files(d)):
        st = {"_holiday": True}
        changed = True
    if changed:
        save_status(d, st)
    return st


def fetch_fii_dii(s, d, st) -> bool:
    """Provisional FII/DII cash flows from NSE's JSON API (needs cookies from the home page)."""
    if st.get("fii_dii.json", {}).get("status") == "OK":
        return False
    status, body = "FAILED:?", b""
    try:
        s.get("https://www.nseindia.com/", timeout=30)
        time.sleep(1)
        r = s.get("https://www.nseindia.com/api/fiidiiTradeReact", timeout=30,
                  headers={"Accept": "application/json", "Referer": "https://www.nseindia.com/reports/fii-dii"})
        data = r.json() if r.status_code == 200 else None
        if data:
            dated = [row for row in data if row.get("date") == d.strftime("%d-%b-%Y")]
            status = "OK" if dated else "NO_FILE"
            body = json.dumps(data, indent=1).encode() if dated else b""
        else:
            status = f"FAILED:http {r.status_code}"
    except (requests.RequestException, ValueError) as e:
        status = f"FAILED:{type(e).__name__}"
    if status == "OK":
        write_file(out_path(d, "fii_dii.json"), body)
    st["fii_dii.json"] = {"status": status, "checked_at": datetime.now(IST).isoformat(timespec="seconds")}
    print(f"  {d} {'fii_dii.json':22s} {status}", flush=True)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", help="YYYY-MM-DD (default: today in IST)")
    ap.add_argument("--days", type=int, default=7, help="also fill gaps in this many earlier weekdays")
    a = ap.parse_args()
    now = datetime.now(IST)
    today = now.date()
    end = date.fromisoformat(a.date) if a.date else today
    days, weekend_days, d = [], [], end
    while len(days) <= a.days:
        if d.weekday() < 5:
            days.append(d)
        elif d < today:
            weekend_days.append(d)   # checked for special sessions, not counted
        d -= timedelta(days=1)
    days += weekend_days
    s = session()
    blocked = 0
    for d in sorted(days):
        st = collect_day(s, d, today)
        blocked += sum(1 for k, v in st.items() if isinstance(v, dict) and v.get("status", "").startswith("FAILED"))
    # Exit non-zero only when everything for the target day failed (likely blocked), so the run shows red.
    target = load_status(end)
    entries = [v for v in target.values() if isinstance(v, dict)]
    if entries and all(v["status"].startswith("FAILED") for v in entries):
        print("ERROR: every request for the target day failed; NSE may be blocking this machine.", file=sys.stderr)
        sys.exit(1)
    print(f"done; {blocked} FAILED entries across {len(days)} days (retried on the next run)")


if __name__ == "__main__":
    main()
