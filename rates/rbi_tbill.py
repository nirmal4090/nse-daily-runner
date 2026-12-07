#!/usr/bin/env python3
"""RBI Treasury-bill auction results from RBI's own sites, to check the hand-collected file and extend it.

  python rates/rbi_tbill.py year 2006   # rates_out/pr_2006.csv: every T-bill auction result press release that year
  python rates/rbi_tbill.py dbie        # rates_out/dbie.csv: RBI Bulletin Table 26 via dbie.rbihub.in (Apr 2011 on)
  python rates/rbi_tbill.py compare     # COMPARE.md + compare_91d.csv: rates_input/rf_auctions.csv vs both sources

Read-only on rbi.org.in / dbie.rbihub.in (normal page requests, a pause between each). Nothing in rates_input/ changes.
"""
import html, http.cookiejar, json, os, re, sys, time, urllib.parse, urllib.request
from datetime import date, datetime

import pandas as pd

OUT = "rates_out"
LIST = "https://www.rbi.org.in/Scripts/BS_PressReleaseDisplay.aspx"
PAGE = LIST + "?prid={}"
DBIE = "https://dbie.rbihub.in/government/treasury-bill-auctions"
UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/537.36 Chrome/124 Safari/537.36",
      "Referer": LIST}
GAP = 1.0
op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))


def get(u, data=None, tries=4):
    for k in range(tries):
        try:
            with op.open(urllib.request.Request(u, data=data, headers=UA), timeout=90) as r:
                return r.read().decode("utf-8", "replace")
        except Exception as e:
            if k == tries - 1:
                raise
            print("  retry", u, e)
            time.sleep(10 * (k + 1))


def text(h):
    h = re.sub(r"(?is)<(script|style).*?</\1>", " ", h)
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"(?s)<[^>]+>", " ", h))).strip()


def pdate(s):
    s = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", s.replace(".", " "))
    s = re.sub(r"\s+", " ", re.sub(r"\s*,\s*", ", ", s)).strip()
    for f in ("%B %d, %Y", "%b %d, %Y", "%B %d %Y", "%b %d %Y", "%d %B %Y", "%d %b %Y", "%d %B, %Y", "%d %b, %Y"):
        try:
            return datetime.strptime(s, f).date().isoformat()
        except ValueError:
            pass
    return None


TITLE = re.compile(r"(?i)(treasury\s+bills?|t-bills?)\b.*\bauctions?\s+results?|results?\s+of\s+(the\s+)?auction\s+of\s+.*treasury\s+bills?")
DATE_RE = r"([A-Z][a-z]+\.?\s*\d{1,2}(?:st|nd|rd|th)?\s*,?\s*\d{4}|\d{1,2}(?:st|nd|rd|th)?\s+[A-Z][a-z]+\.?,?\s*\d{4})"


def parse_single(tx, tenor):
    d = re.search(r"Date of Auction\s*:?\s*" + DATE_RE, tx) or re.search(r"Date\s*:\s*" + DATE_RE, tx)
    p = re.search(r"(?i)cut[- ]?off price\s*:?\s*(?:Rs\.?|`|₹|INR)?\s*([\d,]+\.\d+)", tx)
    if not (d and p):
        return []
    y = re.search(r"(?i)YTM\s*(?:is|-|:|=|of)?\s*([\d.]+)\s*%?", tx[p.end():p.end() + 120])
    when = pdate(d.group(1))
    if not when:  # fall back to the release date at the top of the page
        r = re.search(r"Date\s*:\s*" + DATE_RE, tx)
        when = pdate(r.group(1)) if r else None
    return [{"auction_date": when, "tenor": tenor, "cutoff_price": float(p.group(1).replace(",", "")),
             "yield_pct": float(y.group(1).rstrip(".")) if y else None}]


def parse_table(h):
    """Combined release: one column per tenor (header row with '91 Day', '182-Days', '364 Days')."""
    s = html.unescape(h)
    d = re.search(r"Date\s*:\s*([A-Z][a-z]{2})[a-z]*\.?\s+(\d{1,2}),\s*(\d{4})", s)
    rows = [[re.sub(r"<[^>]+>|\s+", " ", c).strip() for c in re.findall(r"(?is)<t[dh][^>]*>(.*?)</t[dh]>", tr)]
            for tr in re.findall(r"(?is)<tr[^>]*>(.*?)</tr>", s)]
    TEN = re.compile(r"(\d+)[- ]?Days?", re.I)
    head = next((r for r in rows if sum(bool(TEN.fullmatch(c)) for c in r) >= 1), None)
    if not d or not head:
        return []
    tenors = [int(TEN.fullmatch(c).group(1)) for c in head if TEN.fullmatch(c)]
    when = datetime.strptime(f"{d.group(1)} {d.group(2)} {d.group(3)}", "%b %d %Y").date().isoformat()
    da = next((r for r in rows if r and re.match(r"(?i)date of auction", " ".join(r))), None)
    if da:
        ds = [pdate(c) for c in da if pdate(c)]
        if ds:
            when = ds[0]
    for i, r in enumerate(rows):
        lab = next((k for k, c in enumerate(r) if re.match(r"(?i)cut-?off price", c)), None)
        if lab is None:
            continue
        cells = [c for c in r[lab + 1:] if re.search(r"\d", c)]
        nxt = [c for c in (rows[i + 1] if i + 1 < len(rows) else []) if "YTM" in c]
        if len(cells) != len(tenors):
            return []
        out = []
        for k, (t, c) in enumerate(zip(tenors, cells)):
            p = re.search(r"([\d,]+\.\d+)", c)
            y = re.search(r"YTM\s*:?\s*([\d.]+)", c) or (re.search(r"YTM\s*:?\s*([\d.]+)", nxt[k]) if len(nxt) == len(tenors) else None)
            if p:
                out.append({"auction_date": when, "tenor": t, "cutoff_price": float(p.group(1).replace(",", "")),
                            "yield_pct": float(y.group(1).rstrip(".")) if y else None})
        return out
    return []


def year(y):
    first = get(LIST)
    form = {m.group(1): html.unescape(m.group(2))
            for m in re.finditer(r'<input[^>]*name="(__[A-Z]+)"[^>]*value="([^"]*)"', first)}
    today = date.today()
    out, seen = [], set()
    for m in range(1, 13):
        if (y, m) > (today.year, today.month):
            break
        pg = get(LIST, urllib.parse.urlencode(dict(form, hdnYear=str(y), hdnMonth=str(m),
                                                    **{"UsrFontCntr$btn": ""})).encode())
        time.sleep(GAP)
        for prid, t in re.findall(r'(?is)<a[^>]*href=["\']?[^"\' >]*prid=(\d+)[^>]*>(.*?)</a>', pg):
            title = re.sub(r"<[^>]+>|\s+", " ", html.unescape(t)).strip()
            if prid in seen:
                continue
            if not TITLE.search(title) or re.search(r"(?i)cash management", title):
                if re.search(r"(?i)treasury bill|t-bill", title) and re.search(r"(?i)result|cut", title):
                    print("  skipped title", prid, title)
                continue
            seen.add(prid)
            if re.search(r"(?i)cut ?-?off", title) and not re.search(r"(?i)full", title):
                continue  # the 'Full Auction Result' release of the same auction carries the same cut-off
            h = get(PAGE.format(prid))
            time.sleep(GAP)
            tms = re.findall(r"(\d+)\s*-?\s*days?", title, re.I)
            tm = re.search(r"(\d+)\s*-?\s*days?", title, re.I) if len(tms) == 1 else None
            kind = "full" if re.search(r"(?i)full", title) or not re.search(r"(?i)cut ?-?off", title) else "cutoff"
            recs = parse_single(text(h), int(tm.group(1))) if tm else parse_table(h)
            if not recs:
                print("  unparsed", prid, title)
                if os.environ.get("DUMP"):
                    tx = text(h)
                    print("    TEXT:", tx[tx.find("Date"):][:1500])
                    for tr in re.findall(r"(?is)<tr[^>]*>(.*?)</tr>", h)[:25]:
                        print("    ROW:", [re.sub(r"<[^>]+>|\s+", " ", html.unescape(c)).strip()
                                           for c in re.findall(r"(?is)<t[dh][^>]*>(.*?)</t[dh]>", tr)])
            for r in recs:
                out.append(dict(r, kind=kind, prid=prid, title=title))
        print(f"{y}-{m:02d}: {len(out)} results so far")
    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame(out, columns=["auction_date", "tenor", "cutoff_price", "yield_pct", "kind", "prid", "title"]).to_csv(
        f"{OUT}/pr_{y}.csv", index=False)


def dbie():
    s = get(DBIE).replace('\\"', '"')
    recs = [json.loads(m) for m in re.findall(r'\{"tenor":"[^{}]*?"implicit_yield":[^{}]*?\}', s)]
    d = pd.DataFrame(recs)
    for c in ("auction_date", "issue_date"):
        if c in d:
            d[c] = pd.to_datetime(d[c], format="%d-%b-%Y").dt.strftime("%Y-%m-%d")
    d["tenor"] = d.tenor.str.extract(r"(\d+)").astype(int)
    d = d.rename(columns={"implicit_yield": "yield_pct"})
    os.makedirs(OUT, exist_ok=True)
    d.to_csv(f"{OUT}/dbie.csv", index=False)
    print(d.groupby("tenor").auction_date.agg(["count", "min", "max"]))
    print("columns:", list(d.columns))


if __name__ == "__main__":
    {"year": lambda: year(int(sys.argv[2])), "dbie": dbie}[sys.argv[1]]()
