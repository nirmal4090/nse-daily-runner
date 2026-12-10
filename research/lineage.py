"""Phase 7H: research-run lineage record. Answers, for one run, the eight lineage questions:
1 data version (HF revision, research version, cutoff)   2 input files and hashes   3 code (runner commit, module hashes)
4 adjustment version and methodology                     5 exclusions (rows, reasons, issue ids)
6 restrictions evaluated, outcome and overrides          7 point-in-time rules applied   8 how to reproduce."""
import hashlib, json, os, platform, time
from . import config as C


def code_hashes():
    d = os.path.dirname(os.path.abspath(__file__))
    return {f: hashlib.sha256(open(os.path.join(d, f), "rb").read()).hexdigest() for f in sorted(os.listdir(d)) if f.endswith(".py")}


def run_record(loader, restriction_result, request, runner_commit, purpose):
    m = loader.manifest()
    return {
        "run_id": m["run_id"], "purpose": purpose, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "q1_data_version": {"hf_revision": m["hf_revision"], "research_version": C.RESEARCH_VERSION, "cutoff_date": m["cutoff_date"],
                            "input_lock_sha256": m["lock_sha256"]},
        "q2_inputs": m["files_read"],
        "q3_code": {"runner_commit": runner_commit, "research_modules_sha256": code_hashes(), "python": platform.python_version()},
        "q4_adjustment": {"version": C.ADJUSTMENT_VERSION, "parser_version": C.PARSER_VERSION,
                          "methodology": "Stage 1: NSE-recorded splits, bonuses, consolidations; price return, not total return; retrospective series"},
        "q5_exclusions": m["exclusions"],
        "q6_restrictions": {"request": request, "outcome": restriction_result["outcome"], "reasons": restriction_result["reasons"], "overrides": m["overrides"]},
        "q7_point_in_time_rules": {"cutoff": m["cutoff_date"], "index_changes": "known from the first session after the release date",
                                   "corporate_actions": "usable only on or after ex_date (no announcement dates)",
                                   "lots": "range containing the date; derived lots flagged", "symbols": "as-of spells; ambiguous never joined",
                                   "returns": "consecutive observed sessions only; no return across gaps, quarantines or excluded events"},
        "q8_reproduce": f"checkout runner {runner_commit}; load lock research/{C.RESEARCH_VERSION}/manifests/input_lock.json; "
                        f"ResearchLoader(lock, fetch at {m['hf_revision']}) with the same request and overrides",
        "checks_run": m["checks_run"], "checks_failed": m["checks_failed"], "warnings": m["warnings"],
    }
