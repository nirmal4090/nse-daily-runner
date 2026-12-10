"""Phase 7 restriction engine. Evaluates a research request against the research_open_items register.

Outcomes: APPROVED / APPROVED_WITH_WARNINGS / RESTRICTED / BLOCKED. There is no universal research_ready flag: every
answer is for one request (research types, datasets, window, indices, special uses). Each reason is machine-readable
(issue_id, outcome, action) and has a human sentence. A RESTRICTED reason becomes a warning only when the request
carries a documented acknowledgement (issue id, reason, operator). Anything the engine cannot evaluate is BLOCKED.
"""
import pandas as pd

ORDER = {"APPROVED": 0, "APPROVED_WITH_WARNINGS": 1, "RESTRICTED": 2, "BLOCKED": 3}
KNOWN_TYPES = {"cross_sectional_equity", "time_series_equity", "event_study_corporate_action", "index_membership_universe",
               "fo_futures", "fo_options", "fo_pnl_and_position_sizing", "delivery_analysis", "participant_flows",
               "index_level_research", "other_datasets"}
KNOWN_DATASETS = {"cm", "cm_adjusted", "fo", "delivery", "participant", "index_history", "reference", "nifty50_membership",
                  "fpi", "rates", "mf", "moneycontrol", "costs", "bulk_deals", "block_deals", "option_chains", "fo_ban", "fii_stats"}
UNAUDITED = {"fpi", "rates", "mf", "moneycontrol", "costs", "bulk_deals", "block_deals", "option_chains", "fo_ban", "fii_stats"}
ACTIVE = {"OPEN", "UNDER_REVIEW", "ACCEPTED_LIMITATION", "RESEARCH_BLOCKED"}


def _overlap(item, start, end):
    a, b = item.get("affected_date_start") or "", item.get("affected_date_end") or ""
    a = a if len(a) == 10 else (a + "-01-01" if len(a) == 4 else "")
    b = b if len(b) == 10 else (b + "-12-31" if len(b) == 4 else "")
    return (not a or a <= end) and (not b or b >= start)


# Item-specific triggers: when does this item apply to a request? (default: research type and date overlap)
TRIGGERS = {
    "OI-CA-007": lambda r, it: r.get("uses_ca_event_signals", False),
    "OI-IDX-007": lambda r, it: any(i.upper() != "NIFTY 50" for i in r.get("indices", [])),
    "OI-IDX-003": lambda r, it: bool(r.get("indices")) and r["start"] < "2000-01-03",
    "OI-DL-001": lambda r, it: "delivery" in r.get("datasets", []) and r["start"] <= "2002-02-28" and r["end"] >= "2002-01-01",
    "OI-OT-003": lambda r, it: bool(UNAUDITED & set(r.get("datasets", []))),
    "OI-FO-001": lambda r, it: "fo_pnl_and_position_sizing" in r.get("research_types", []) and r["start"] <= "2024-07-05",
    "OI-CA-001": lambda r, it: r["start"] < "2005-01-01" and bool({"cm", "cm_adjusted"} & set(r.get("datasets", []))),
    "OI-DL-003": lambda r, it: "delivery" in r.get("datasets", []),
    "OI-IDX-001": lambda r, it: "NIFTY 50" in [i.upper() for i in r.get("indices", [])],
    "OI-IDX-004": lambda r, it: "NIFTY 50" in [i.upper() for i in r.get("indices", [])],
}
# Actions that make the run unsafe without an acknowledgement, and actions that make it impossible
BLOCK_ACTIONS, RESTRICT_ACTIONS = {"BLOCK"}, {"RESTRICT"}


def evaluate(request, open_items):
    """request: dict(research_types=[...], datasets=[...], start='YYYY-MM-DD', end='YYYY-MM-DD', indices=[...],
    uses_ca_event_signals=bool, acknowledgements=[{issue_id, reason, operator}]). open_items: DataFrame or records."""
    items = open_items.to_dict("records") if isinstance(open_items, pd.DataFrame) else list(open_items)
    reasons = []
    unknown_t = set(request.get("research_types", [])) - KNOWN_TYPES
    unknown_d = set(request.get("datasets", [])) - KNOWN_DATASETS
    if unknown_t or unknown_d or not request.get("start") or not request.get("end"):
        reasons.append({"issue_id": None, "outcome": "BLOCKED", "action": "UNENFORCEABLE",
                        "message": f"request cannot be evaluated (unknown types {sorted(unknown_t)}, datasets {sorted(unknown_d)}, or no window)"})
        return _result(request, reasons)
    acks = {a["issue_id"]: a for a in request.get("acknowledgements", []) if a.get("reason") and a.get("operator")}
    rtypes = set(request.get("research_types", []))
    for it in items:
        if it["current_status"] not in ACTIVE:
            continue
        types = set(str(it.get("affected_research_types") or "").split(";")) - {""}
        trig = TRIGGERS.get(it["issue_id"])
        if trig is not None:
            hit = trig(request, it)
        else:
            hit = bool(types & rtypes or "all" in types) and _overlap(it, request["start"], request["end"])
        if not hit:
            continue
        acts = set(str(it.get("required_loader_action") or "").split(";"))
        if it["current_status"] == "RESEARCH_BLOCKED" or acts & BLOCK_ACTIONS:
            out = "BLOCKED"
        elif acts & RESTRICT_ACTIONS:
            out = "APPROVED_WITH_WARNINGS" if it["issue_id"] in acks else "RESTRICTED"
        else:
            out = "APPROVED_WITH_WARNINGS"
        reasons.append({"issue_id": it["issue_id"], "outcome": out, "action": it.get("required_loader_action"),
                        "materiality": it.get("materiality"), "status": it["current_status"],
                        "acknowledged_by": acks.get(it["issue_id"], {}).get("operator"),
                        "message": f"{it['issue_id']} ({it.get('materiality')}): {it.get('exclusion_policy')}"})
    return _result(request, reasons)


def _result(request, reasons):
    outcome = max([r["outcome"] for r in reasons], key=ORDER.get, default="APPROVED")
    lines = [f"Outcome: {outcome} for {request.get('research_types')} on {request.get('datasets')} {request.get('start')}..{request.get('end')}"]
    for o in ("BLOCKED", "RESTRICTED", "APPROVED_WITH_WARNINGS"):
        for r in reasons:
            if r["outcome"] == o:
                lines.append(f"- {o}: {r['message']}")
    return {"outcome": outcome, "reasons": reasons, "human_readable": "\n".join(lines)}
