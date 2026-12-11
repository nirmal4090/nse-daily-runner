"""Official research run: the only documented way to run research on the approved layer.
evaluate restrictions -> refuse BLOCKED / unacknowledged RESTRICTED -> run with ResearchLoader -> write a lineage record.
Every official run therefore leaves a lineage manifest. Direct HF reads are not prevented technically (OI-PL-002)."""
import json, os
from . import access_policy as AP, lineage, restrictions as R


class RunRefused(Exception):
    pass


def official_run(request, open_items, loader, fn, out_dir, runner_commit="", purpose=""):
    res = R.evaluate(request, open_items)
    if res["outcome"] in ("BLOCKED", "RESTRICTED"):
        raise RunRefused(res["human_readable"])
    result = fn(loader)
    rec = lineage.run_record(loader, res, request, runner_commit, purpose)
    rec["lineage_check"] = AP.verify_lineage(rec, loader.lock)
    if rec["lineage_check"]:
        raise RunRefused("lineage check failed: " + "; ".join(rec["lineage_check"]))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"lineage_{loader.run_id}.json"), "w") as fh:
        json.dump(rec, fh, indent=1, default=str)
    return result, rec
