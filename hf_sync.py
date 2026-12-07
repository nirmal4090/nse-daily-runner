#!/usr/bin/env python3
"""Move data between this checkout and the private Hugging Face dataset that stores everything.

The dataset is HF_REPO if set, else <your HF username>/nse-daily. It is created private on first use.
Needs HF_TOKEN (a Write token) in the environment.

  python hf_sync.py pull-status --days 10     # fetch recent days' status.json so collect.py skips what's stored
  python hf_sync.py push data                 # upload new/changed files under data/
  python hf_sync.py pull-manifest 2005        # fetch history/2005/manifest.json for a resumed backfill
  python hf_sync.py push-history 2005         # upload hist/2005/ to history/2005/
  python hf_sync.py latest                    # write LATEST.md + latest/ (newest day's small CSVs, for GitHub)
  python hf_sync.py history-index             # write HISTORY.md from each year's summary.json
"""
import json
import os
import shutil
import sys
from datetime import date, timedelta

from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.utils import EntryNotFoundError

ROOT = os.path.dirname(os.path.abspath(__file__))
# A pasted secret often carries a trailing space or line break, which HTTP rejects; strip it once here.
if os.environ.get("HF_TOKEN"):
    os.environ["HF_TOKEN"] = "".join(os.environ["HF_TOKEN"].split())
api = HfApi(token=os.environ.get("HF_TOKEN"))

CARD = """---
viewer: true
configs:
- config_name: indices
  data_files: "data/**/indices.csv"
- config_name: chain_NIFTY
  data_files: "data/**/chain_NIFTY.csv"
- config_name: chain_BANKNIFTY
  data_files: "data/**/chain_BANKNIFTY.csv"
---
# NSE daily data (private)

Collected by GitHub Actions in `mc-bot-nse-daily`. **Personal research only: NSE's data policy does not allow
redistribution. Keep this dataset private.**

- `data/YYYY/MM/DD/`: daily files from 2026-11-30 on (bhavcopies and delivery gzipped, the rest plain CSV).
- `history/YYYY/`: raw NSE archive files from 2000 on, one folder per dataset, with `manifest.json` and `summary.json`.
"""


def repo_id() -> str:
    if os.environ.get("HF_REPO"):   # dataset exists already; skip the create call (it counts against HF's API rate limit)
        return os.environ["HF_REPO"]
    rid = f"{api.whoami()['name']}/nse-daily"
    api.create_repo(rid, repo_type="dataset", private=True, exist_ok=True)
    return rid


def ensure_card(rid):
    try:
        hf_hub_download(rid, "README.md", repo_type="dataset", token=api.token)
    except EntryNotFoundError:
        api.upload_file(path_or_fileobj=CARD.encode(), path_in_repo="README.md", repo_id=rid, repo_type="dataset",
                        commit_message="dataset card")


def fetch(rid, path) -> bool:
    try:
        hf_hub_download(rid, path, repo_type="dataset", local_dir=ROOT, token=api.token)
        return True
    except EntryNotFoundError:
        return False


def pull_status(rid, days):
    files = set(api.list_repo_files(rid, repo_type="dataset"))
    d, n = date.today(), 0
    while n <= days:
        if d.weekday() < 5:
            base = f"data/{d:%Y/%m/%d}"
            fetch(rid, f"{base}/status.json")
            # Derived files added later (e.g. lot_sizes.csv) need the F&O bhavcopy locally to be built.
            if f"{base}/fo_bhav.csv.gz" in files and f"{base}/lot_sizes.csv" not in files:
                fetch(rid, f"{base}/fo_bhav.csv.gz")
            n += 1
        d -= timedelta(days=1)


def push(rid, local, path_in_repo, msg):
    if not os.path.isdir(os.path.join(ROOT, local)):
        print("nothing to push in", local)
        return
    api.upload_folder(repo_id=rid, repo_type="dataset", folder_path=os.path.join(ROOT, local),
                      path_in_repo=path_in_repo, commit_message=msg)
    print("pushed", local, "->", f"{rid}:{path_in_repo}")


def latest(rid):
    """Newest collected day: copy its small CSVs into latest/ (shown as tables on GitHub) and write LATEST.md."""
    all_files = api.list_repo_files(rid, repo_type="dataset")
    files = set(all_files)   # every path, for the fpi/, moneycontrol/ and mac/ lookups below
    data_files = [f for f in all_files if f.startswith("data/")]
    days = sorted({f.rsplit("/", 1)[0] for f in data_files if f.endswith("/cm_bhav.csv.gz")}, reverse=True)
    if not days:
        return
    new = days[0]
    small = [f for f in data_files if f.startswith(new + "/") and f.endswith(".csv")]
    shutil.rmtree(os.path.join(ROOT, "latest"), ignore_errors=True)
    os.makedirs(os.path.join(ROOT, "latest"))
    for f in small:
        p = hf_hub_download(rid, f, repo_type="dataset", token=api.token)
        shutil.copy(p, os.path.join(ROOT, "latest", os.path.basename(f)))
    hf = f"https://huggingface.co/datasets/{rid}"
    import latest as L  # descriptions
    lines = [f"# Latest NSE data: {new[5:].replace('/', '-')}", "",
             "Tables below open on GitHub. Everything (every day, big files, history from 2000) is in the private "
             f"Hugging Face dataset: [{rid}]({hf}/tree/main).", "", "| File | What |", "|---|---|"]
    for name, what in L.NOTES.items():
        if os.path.exists(os.path.join(ROOT, "latest", name)):
            lines.append(f"| [{name}](latest/{name}) | {what} |")
        elif f"{new}/{name}" in files:
            lines.append(f"| [{name}]({hf}/resolve/main/{new}/{name}) (Hugging Face download) | {what} |")
    lines += ["", "## Coverage, last 10 sessions", "",
              "✓ collected · ✗ failed (retried on the next run) · – NSE had no file · blank = not offered that day "
              "(past bulk/block deals come from your Mac, see mac/README.md)", ""]
    import json
    recent = days[:10][::-1]
    sts = {d: json.load(open(hf_hub_download(rid, f"{d}/status.json", repo_type="dataset", token=api.token)))
           for d in recent if f"{d}/status.json" in files}
    names = ["cm_bhav.csv", "fo_bhav.csv", "delivery.csv", "indices.csv", "participant_oi.csv", "participant_vol.csv",
             "fo_ban.csv", "fii_stats.xls", "lot_sizes.csv", "fpi (NSDL)", "fii/dii (Moneycontrol)", "bulk_deals.csv",
             "block_deals.csv", "fii_dii.json"]
    fpi_days, mc_days = set(), set()
    import csv as _csv
    if "moneycontrol/fii_dii.csv" in files:
        mc_days = {r["date"] for r in _csv.DictReader(open(hf_hub_download(
            rid, "moneycontrol/fii_dii.csv", repo_type="dataset", token=api.token)))}
    for ym in sorted({d[5:12].replace("/", "-") for d in sts}):
        for prefix, bucket in (("fpi", fpi_days),):
            if f"{prefix}/{ym}.csv" in files:
                bucket.update(r["date"] for r in _csv.DictReader(open(hf_hub_download(
                    rid, f"{prefix}/{ym}.csv", repo_type="dataset", token=api.token))))
    mark = lambda v: "✓" if v == "OK" else "–" if v == "NO_FILE" else "✗" if v else ""
    # From the Mac (mac/nse_mac.py): FII/DII per day, bulk/block deals per month.
    mac_deals = {}
    for kind in ("bulk", "block"):
        for ym in sorted({d[5:12].replace("/", "-") for d in sts}):
            f = f"mac/{kind}_deals/{ym}.csv"
            if f in files:
                import csv as _csv
                rows = _csv.DictReader(open(hf_hub_download(rid, f, repo_type="dataset", token=api.token)))
                mac_deals.setdefault(kind, set()).update(r.get("date", "") for r in rows)

    def status(d, n):
        iso = d[5:].replace("/", "-")
        if n == "fpi (NSDL)":
            return "OK" if iso in fpi_days else None
        if n == "fii/dii (Moneycontrol)":
            return "OK" if iso in mc_days else None
        if n == "lot_sizes.csv":
            return "OK" if f"{d}/lot_sizes.csv" in files else None
        if n == "fii_dii.json" and f"mac/fii_dii/{iso}.json" in files:
            return "OK"
        if n in ("bulk_deals.csv", "block_deals.csv"):
            if sts[d].get(n, {}).get("status") == "OK" or iso in mac_deals.get(n.split("_")[0], ()):
                return "OK"
            if f"mac/{n.split('_')[0]}_deals/{iso[:7]}.csv" in files:
                return "NO_FILE"   # month fetched, no deals that day
        return sts[d].get(n, {}).get("status")
    lines.append("| File | " + " | ".join(d[10:].replace("/", "-") for d in sts) + " |")
    lines.append("|---|" + "---|" * len(sts))
    for n in names:
        lines.append(f"| {n} | " + " | ".join(mark(status(d, n)) for d in sts) + " |")
    lines += ["", "## All days (on Hugging Face)", ""]
    lines += [f"- [{d[5:].replace('/', '-')}]({hf}/tree/main/{d})" for d in days]
    open(os.path.join(ROOT, "LATEST.md"), "w").write("\n".join(lines) + "\n")
    print("LATEST.md ->", new)


def history_index(rid):
    """HISTORY.md: one row per backfilled year, from history/<year>/summary.json on HF."""
    import json
    files = api.list_repo_files(rid, repo_type="dataset")
    hf = f"https://huggingface.co/datasets/{rid}"
    cols = ["cm_bhav", "fo_bhav", "delivery", "participant_oi", "indices"]
    rows = ["# NSE history (2000 onward)", "",
            f"Stored in the private Hugging Face dataset [{rid}]({hf}/tree/main/history), one folder per year.",
            "Numbers are trading days with that file. `Failed` = files to retry: rerun **Backfill NSE history** for that year.",
            "", "| Year | Sessions | Equity bhav | F&O bhav | Delivery | Participant | Indices | Failed | Files |",
            "|---|---|---|---|---|---|---|---|---|"]
    for f in sorted(x for x in files if x.startswith("history/") and x.endswith("/summary.json")):
        s = json.load(open(hf_hub_download(rid, f, repo_type="dataset", token=api.token)))
        y = s["year"]
        rows.append(f"| {y} | {s['sessions']} | " + " | ".join(str(s["files_ok"].get(c, 0)) for c in cols) +
                    f" | {len(s['failed'])} | [open]({hf}/tree/main/history/{y}) |")
    n_years = len(rows) - 7
    if "index_history/summary.csv" in files:
        import csv as _csv
        rows += ["", "## Index history (niftyindices.com)", "",
                 "Daily open, high, low, close, total return index, P/E, P/B and dividend yield, one file per index in "
                 f"[index_history/]({hf}/tree/main/index_history). Fills the years before NSE's daily index file (2012).", "",
                 "| Index | Days | From | To |", "|---|---|---|---|"]
        for r in _csv.DictReader(open(hf_hub_download(rid, "index_history/summary.csv", repo_type="dataset",
                                                      token=api.token))):
            rows.append(f"| {r['index']} | {r['days']} | {r['first'] or '-'} | {r['last'] or '-'} |")
        if "index_history/INDIA_VIX_kite.csv" in files:
            v = list(_csv.DictReader(open(hf_hub_download(rid, "index_history/INDIA_VIX_kite.csv", repo_type="dataset",
                                                          token=api.token))))
            rows.append(f"| INDIA VIX (Kite, from your Mac) | {len(v)} | {v[0]['date']} | {v[-1]['date']} |")
            rows += ["", "India VIX after 2026-11-06 and from 2012 is also in NSE's daily `indices.csv`."]
    open(os.path.join(ROOT, "HISTORY.md"), "w").write("\n".join(rows) + "\n")
    print("HISTORY.md:", n_years, "years")


def main():
    cmd, args = sys.argv[1], sys.argv[2:]
    rid = repo_id()
    ensure_card(rid)
    if cmd == "pull-status":
        pull_status(rid, int(args[1]) if args[:1] == ["--days"] else 10)
    elif cmd == "push":
        push(rid, args[0], args[0], f"{args[0]}: {date.today()}")
    elif cmd == "dedupe-lots":
        # NSE's lot-size file rarely changes: keep a day's copy only when it differs from the previous saved one
        import hashlib
        from huggingface_hub import CommitOperationDelete
        prev, dels = None, []
        for f in sorted(x for x in api.list_repo_files(rid, repo_type="dataset") if x.endswith("/fo_lots.csv")):
            hsh = hashlib.sha256(open(hf_hub_download(rid, f, repo_type="dataset", token=api.token), "rb").read()).hexdigest()
            if hsh == prev:
                dels.append(f)
            prev = hsh
        if dels:
            api.create_commit(rid, repo_type="dataset", operations=[CommitOperationDelete(path_in_repo=f) for f in dels],
                              commit_message="Remove lot-size files identical to the previous day")
        print("removed identical lot-size files:", dels or "none")
    elif cmd == "pull-manifest":
        mpath = os.path.join(ROOT, "hist", args[0], "manifest.json")
        os.makedirs(os.path.dirname(mpath), exist_ok=True)
        if fetch(rid, f"history/{args[0]}/manifest.json"):
            shutil.move(os.path.join(ROOT, "history", args[0], "manifest.json"), mpath)
            print("resuming", args[0])
        # Days the daily collector already stored in data/ are not fetched again into history/ (no duplicates)
        man = json.load(open(mpath)) if os.path.exists(mpath) else {}
        n = 0
        for f in api.list_repo_files(rid, repo_type="dataset"):
            p = f.split("/")
            if len(p) == 5 and p[0] == "data" and p[1] == args[0] and p[4] == "status.json":
                day = "-".join(p[1:4])
                if not man.get(day, {}).get("_holiday") and not any(v == "OK" for v in man.get(day, {}).values()):
                    man[day] = {"_in_data": True}
                    n += 1
        json.dump(man, open(mpath, "w"), indent=0, sort_keys=True)
        print(f"{n} days left to data/")
    elif cmd == "push-history":
        push(rid, f"hist/{args[0]}", f"history/{args[0]}", f"history {args[0]}")
    elif cmd == "fpi-have":
        # months already stored with data, for fpi.py --skip (header-only files are fetched again)
        try:
            tree = api.list_repo_tree(rid, path_in_repo="fpi", repo_type="dataset")
            print(" ".join(sorted(f.path[4:11] for f in tree
                                  if f.path.endswith(".csv") and (getattr(f, "size", 0) or 0) > 200)))
        except Exception:
            print("")
    elif cmd == "pull-mc":
        fetch(rid, "moneycontrol/fii_dii.csv")
    elif cmd == "push-mc":
        push(rid, "moneycontrol", "moneycontrol", f"moneycontrol fii/dii: {date.today()}")
    elif cmd == "push-seed":
        push(rid, "seed", "index_history", f"seed files: {date.today()}")
    elif cmd == "push-indices":
        push(rid, "index_history", "index_history", f"index history: {date.today()}")
    elif cmd == "push-fpi":
        push(rid, "fpi", "fpi", f"fpi: {date.today()}")
    elif cmd == "latest":
        latest(rid)
    elif cmd == "history-index":
        history_index(rid)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
