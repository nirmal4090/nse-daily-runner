#!/usr/bin/env python3
"""Check the hand-collected RBI 91-day T-bill file against RBI's own sites and build rates/ on HF.

Inputs: rates_input/rf_auctions.csv (your file, unchanged), rates_out/pr_*.csv (RBI press releases),
rates_out/dbie.csv (RBI Bulletin Table 26 via DBIE). Output (rates/ on HF):
  tbill_auctions.csv  one row per auction and tenor (91, 182, 364 days): cut-off price, yield, sources, checks
  rf_daily.csv        every calendar day: the latest yield known before that day, per tenor
  compare_91d.csv     your file vs RBI press releases and DBIE, row by row
  COMPARE.md / README.md
"""
import glob, math, os, sys
from datetime import date, timedelta

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = "rates_build"
TOL_Y, TOL_P = 0.0005, 0.005


def implied(p, days):
    return (100 - p) / p * 365 / days * 100


def sync_raw(push):
    """rates/rbi_raw/ on HF keeps every fetched year, so a daily run only re-reads the current year."""
    import hf_sync
    from huggingface_hub import snapshot_download
    rid = hf_sync.repo_id()
    if push:
        hf_sync.api.upload_folder(repo_id=rid, repo_type="dataset", folder_path="rates_out", path_in_repo="rates/rbi_raw",
                                  allow_patterns=["pr_*.csv", "dbie.csv"], commit_message="rates: RBI raw fetch")
        return
    have = set(os.listdir("rates_out")) if os.path.isdir("rates_out") else set()
    try:
        d = snapshot_download(rid, repo_type="dataset", allow_patterns=["rates/rbi_raw/*"], token=hf_sync.api.token)
    except Exception as e:
        print("no raw on HF yet:", e)
        return
    os.makedirs("rates_out", exist_ok=True)
    src = os.path.join(d, "rates", "rbi_raw")
    for f in os.listdir(src) if os.path.isdir(src) else []:
        if f not in have:
            open(os.path.join("rates_out", f), "wb").write(open(os.path.join(src, f), "rb").read())


def main(upload=True):
    if upload:
        sync_raw(push=False)
        sync_raw(push=True)
    os.makedirs(OUT, exist_ok=True)
    mine = pd.read_csv("rates_input/rf_auctions.csv")
    mine = mine[["auction_date", "cutoff_price", "yield_pct", "source", "price_yield_check"]].rename(
        columns={"cutoff_price": "price_file", "yield_pct": "yield_file", "source": "source_file"})
    pr = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("rates_out/pr_*.csv"))], ignore_index=True)
    pr = pr.dropna(subset=["auction_date"]).assign(has_y=lambda d: d.yield_pct.notna(),
                                                   full=lambda d: d.kind.eq("full"))
    pr = pr.sort_values(["auction_date", "tenor", "has_y", "full"]).drop_duplicates(["auction_date", "tenor"], keep="last")
    hb = pd.read_csv("rates_input/handbook_pdf_auctions.csv") if os.path.exists("rates_input/handbook_pdf_auctions.csv") \
        else pd.DataFrame(columns=["auction_date", "tenor", "cutoff_price", "yield_pct"])
    db = pd.read_csv("rates_out/dbie.csv")[["tenor", "auction_date", "issue_date", "cutoff_price", "yield_pct"]]

    # ── 91-day: your file vs press releases vs DBIE ──
    p91 = pr[pr.tenor == 91][["auction_date", "cutoff_price", "yield_pct", "prid"]].rename(
        columns={"cutoff_price": "price_pr", "yield_pct": "yield_pr"})
    d91 = db[db.tenor == 91][["auction_date", "cutoff_price", "yield_pct"]].rename(
        columns={"cutoff_price": "price_dbie", "yield_pct": "yield_dbie"})
    c = mine.merge(p91, on="auction_date", how="outer").merge(d91, on="auction_date", how="outer").sort_values("auction_date")
    for s in ("pr", "dbie"):
        c[f"yield_ok_{s}"] = np.where(c[f"yield_{s}"].notna() & c.yield_file.notna(),
                                      (c.yield_file - c[f"yield_{s}"]).abs() <= TOL_Y, np.nan)
        c[f"price_ok_{s}"] = np.where(c[f"price_{s}"].notna() & c.price_file.notna(),
                                      (c.price_file - c[f"price_{s}"]).abs() <= TOL_P, np.nan)
    c.to_csv(f"{OUT}/compare_91d.csv", index=False)

    L = ["# Your RBI 91-day T-bill file vs RBI's own sites", "",
         f"Your file: {len(mine):,} auctions, {mine.auction_date.min()} to {mine.auction_date.max()}.",
         f"RBI press releases read: {len(pr):,} auction results (all tenors), {pr.auction_date.min()} to {pr.auction_date.max()}.",
         f"DBIE (RBI Bulletin Table 26): {len(db):,} rows, {db.auction_date.min()} to {db.auction_date.max()}.", "",
         f"Tolerance: yield within {TOL_Y} points, price within {TOL_P}.", ""]
    for s, name in (("pr", "RBI press releases"), ("dbie", "DBIE")):
        both = c[c.price_file.notna() & c[f"price_{s}"].notna()]
        yb = both[both[f"yield_{s}"].notna()]
        L += [f"## vs {name}", "",
              f"- auctions in both: {len(both):,}",
              f"- yield matches: {int((yb[f'yield_ok_{s}'] == 1).sum()):,} of {len(yb):,}",
              f"- price matches: {int((both[f'price_ok_{s}'] == 1).sum()):,} of {len(both):,}", ""]
        t = both.assign(year=both.auction_date.str[:4]).groupby("year").agg(
            auctions=("auction_date", "size"),
            yield_compared=(f"yield_{s}", lambda x: int(x.notna().sum())),
            yield_match=(f"yield_ok_{s}", lambda x: int((x == 1).sum())),
            price_match=(f"price_ok_{s}", lambda x: int((x == 1).sum())))
        L += ["```", t.to_string(), "```", ""]
        bad = both[(both[f"yield_ok_{s}"] == 0) | (both[f"price_ok_{s}"] == 0)]
        if len(bad):
            L += [f"Rows that differ ({len(bad)}):", "", "```",
                  bad[["auction_date", "price_file", f"price_{s}", "yield_file", f"yield_{s}", "source_file"]]
                  .to_string(index=False, max_rows=80), "```", ""]
    lo = pr[pr.tenor == 91].auction_date.min()
    miss_pr = c[c.price_file.notna() & c.price_pr.isna() & (c.auction_date >= lo)]
    extra = c[c.price_file.isna() & (c.price_pr.notna() | c.price_dbie.notna())]
    L += ["## Auction dates", "",
          f"- in your file but no RBI press release found (from {lo}): {len(miss_pr)}"
          + (f" (first few: {', '.join(miss_pr.auction_date.head(12))})" if len(miss_pr) else ""),
          f"- RBI auctions not in your file: {len(extra)}"
          + (f": {', '.join(extra.auction_date.tail(40))}" if len(extra) else ""), ""]
    lp = c[c.price_yield_check.eq("mismatch")]
    if len(lp):
        conf = lp[(lp.yield_ok_pr == 1) | (lp.yield_ok_dbie == 1)]
        L += ["## The 273 price/yield mismatch rows", "",
              f"{len(lp)} rows where the yield does not follow from the cut-off price; RBI's own press release or DBIE "
              f"shows the same yield for {len(conf)} of them, so these are RBI's published figures.", ""]

    if len(hb):
        hp = hb.merge(pr[["auction_date", "tenor", "cutoff_price", "yield_pct"]], on=["auction_date", "tenor"],
                      suffixes=("_hb", "_pr"))
        hp_y = hp.dropna(subset=["yield_pct_pr"])
        L += ["## Handbook PDFs (364-day 1992-2000, 182-day 1988-2000) vs RBI press releases", "",
              f"- auctions in both: {len(hp)}; price matches {int(((hp.cutoff_price_hb - hp.cutoff_price_pr).abs() <= TOL_P).sum())}"
              f"; yield matches {int(((hp_y.yield_pct_hb - hp_y.yield_pct_pr).abs() <= TOL_Y).sum())} of {len(hp_y)}", ""]
        bad = hp[(hp.cutoff_price_hb - hp.cutoff_price_pr).abs() > TOL_P]
        if len(bad):
            L += ["```", bad.to_string(index=False), "```", ""]

    # ── tbill_auctions.csv: every tenor, best source per row ──
    rows = []
    mf = mine.assign(tenor=91).rename(columns={"price_file": "cutoff_price", "yield_file": "yield_pct"})
    srcs = [("your_file", mf[["auction_date", "tenor", "cutoff_price", "yield_pct"]]),
            ("rbi_handbook_pdf", hb[["auction_date", "tenor", "cutoff_price", "yield_pct"]]),
            ("dbie", db[["auction_date", "tenor", "cutoff_price", "yield_pct"]]),
            ("rbi_press_release", pr[["auction_date", "tenor", "cutoff_price", "yield_pct"]])]
    allv = pd.concat([d.assign(src=n) for n, d in srcs], ignore_index=True).dropna(subset=["cutoff_price", "yield_pct"], how="all")
    allv = allv[allv.tenor.isin([91, 182, 364])]
    g = allv.groupby(["auction_date", "tenor"])
    best = allv.dropna(subset=["yield_pct"]).groupby(["auction_date", "tenor"]).head(1).set_index(["auction_date", "tenor"])
    # price: RBI's weekly press release first (the primary publication; it fixes a few Handbook price typos such as
    # 99.67 for 97.67 on 1999-02-26), then DBIE, then your file. yield: your file, DBIE, press release (they agree).
    pri = {"rbi_press_release": 0, "dbie": 1, "your_file": 2, "rbi_handbook_pdf": 3}
    first = allv.dropna(subset=["cutoff_price"]).assign(_o=lambda d: d.src.map(pri)).sort_values("_o").groupby(
        ["auction_date", "tenor"]).head(1).set_index(["auction_date", "tenor"])
    a = g.size().rename("n").to_frame().join(first[["cutoff_price", "src"]].rename(columns={"src": "price_source"})).drop(
        columns="n").join(best[["yield_pct", "src"]].rename(columns={"src": "yield_source"}))
    a["sources"] = g.src.agg(lambda s: "+".join(dict.fromkeys(s)))
    a["n_sources"] = g.src.nunique()
    a["yield_spread_across_sources"] = allv.dropna(subset=["yield_pct"]).groupby(["auction_date", "tenor"]).yield_pct.agg(
        lambda s: round(s.max() - s.min(), 4))
    a = a.reset_index()
    noy = a.yield_pct.isna()
    a.loc[noy, "yield_pct"] = implied(a.cutoff_price[noy], a.tenor[noy]).round(4)
    a.loc[noy, "yield_source"] = "computed_from_price (RBI published no yield)"
    a["price_yield_gap"] = (a.yield_pct - implied(a.cutoff_price, a.tenor)).round(4)
    a = a.sort_values(["tenor", "auction_date"])
    a.to_csv(f"{OUT}/tbill_auctions.csv", index=False)

    # ── rf_daily.csv: the latest auction yield known before each day (point in time) ──
    days = pd.DataFrame({"date": pd.date_range(a.auction_date.min(), date.today())})
    for t in (91, 182, 364):
        s = a[a.tenor == t][["auction_date", "yield_pct"]].copy()
        s["known"] = pd.to_datetime(s.auction_date) + timedelta(days=1)
        days = pd.merge_asof(days, s.rename(columns={"yield_pct": f"rf_{t}d", "auction_date": f"auction_{t}d"})
                             .sort_values("known"), left_on="date", right_on="known", direction="backward").drop(columns="known")
        # no value when the last auction is more than 35 days old (the bill was not being issued then, e.g. 182-day
        # between 1992 and 1999 and between 2001 and 2005)
        stale = (days.date - pd.to_datetime(days[f"auction_{t}d"])).dt.days > 35
        days.loc[stale, [f"rf_{t}d", f"auction_{t}d"]] = np.nan
        y = days[f"rf_{t}d"] / 100
        days[f"rf_{t}d_cont"] = (np.log1p(y * t / 365) * 365 / t * 100).round(4)
    days["date"] = days.date.dt.strftime("%Y-%m-%d")
    days.to_csv(f"{OUT}/rf_daily.csv", index=False)

    cnt = a.groupby("tenor").auction_date.agg(["count", "min", "max"])
    L += ["## Output coverage (tbill_auctions.csv)", "", "```", cnt.to_string(), "```"]
    open(f"{OUT}/COMPARE.md", "w").write("\n".join(L) + "\n")
    open(f"{OUT}/README.md", "w").write(README + "\n```\n" + cnt.to_string() + "\n```\n")
    print("\n".join(L))
    if upload:
        import hf_sync
        hf_sync.api.upload_folder(repo_id=hf_sync.repo_id(), repo_type="dataset", folder_path=OUT, path_in_repo="rates",
                                  commit_message="rates: RBI T-bill auctions and daily risk-free rate")
        if os.path.isdir("costs"):   # trading-cost table rides along (small, changes only when a rate changes)
            hf_sync.api.upload_folder(repo_id=hf_sync.repo_id(), repo_type="dataset", folder_path="costs",
                                      path_in_repo="costs", allow_patterns=["rates.csv", "costs.py", "README.md"],
                                      commit_message="costs: NSE statutory trading costs")


README = """# rates: Indian risk-free rate (RBI Treasury-bill auctions)

Built by `rates/rates_build.py`. Raw input `rates_input/rf_auctions.csv` (RBI Handbook / Bulletin files) is unchanged.

## tbill_auctions.csv
One row per auction and tenor (91, 182, 364 days). `yield_pct` = RBI's implicit yield at the cut-off price
(actual/365), taken in this order: your RBI file (91-day only), RBI Handbook PDFs (364-day Apr 1992 - Mar 2000, 182-day
1988-92 and 1999-2000; Tables 190/191), DBIE (RBI Bulletin Table 26, Apr 2011 on), RBI's weekly
auction press release (1999 on). Where RBI published only a price (some early-2000s releases), the yield is computed
from it and `yield_source` says so. `cutoff_price` comes from RBI's press release where there is one, then DBIE,
then your file (`price_source`). `sources` lists every source that had the auction; `yield_spread_across_sources`
is the max minus min yield across them (0 = all agree). `price_yield_gap` = published yield minus the yield implied by
the published price (RBI's own tables contain a few price typos; the yield is the figure to use).

## rf_daily.csv
Every calendar day: `rf_91d`, `rf_182d`, `rf_364d` = the yield of the latest auction held strictly before that day
(an auction's result is not known at the start of its own day, so this is safe for backtests), the auction date it
came from (empty when that tenor had no auction in the last 35 days, i.e. the bill was not being issued), and `_cont` versions as continuously compounded rates (for Black-Scholes): ln(1 + y·t/365)·365/t.

## COMPARE.md / compare_91d.csv
Your file checked row by row against RBI's press releases and DBIE.
"""

if __name__ == "__main__":
    main(upload="--no-upload" not in sys.argv)
