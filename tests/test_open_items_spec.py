"""Structural checks on the curated research_open_items spec (no network)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from research.open_items_spec import ITEMS

STATUSES = {"OPEN", "UNDER_REVIEW", "ACCEPTED_LIMITATION", "RESOLVED", "RESEARCH_BLOCKED", "SUPERSEDED"}
MATERIALITY = {"CRITICAL", "HIGH", "MEDIUM", "LOW", "INFORMATIONAL"}
ACTIONS = {"NONE", "WARN", "FLAG_ROWS", "EXCLUDE_ROWS", "EXCLUDE_FIELD", "EXCLUDE_RETURNS", "RESTRICT", "BLOCK", "FAIL_CLOSED_CHECK"}


def test_ids_unique():
    ids = [i["issue_id"] for i in ITEMS]
    assert len(ids) == len(set(ids))


def test_status_materiality_reason():
    for i in ITEMS:
        assert i["current_status"] in STATUSES, i["issue_id"]
        assert i["materiality"] in MATERIALITY, i["issue_id"]
        assert i.get("materiality_reason"), i["issue_id"]


def test_loader_actions_known():
    for i in ITEMS:
        assert set(i["required_loader_action"].split(";")) <= ACTIONS, i["issue_id"]


def test_blocked_items_block():
    for i in ITEMS:
        if i["current_status"] == "RESEARCH_BLOCKED":
            assert "BLOCK" in i["required_loader_action"].split(";"), i["issue_id"]


def test_resolved_have_evidence_or_reason():
    for i in ITEMS:
        if i["current_status"] == "RESOLVED":
            assert i.get("resolution_evidence") or i.get("resolution_criteria"), i["issue_id"]


def test_no_market_values_in_spec():
    # the spec carries judgement only; computed fields come from evidence files
    for i in ITEMS:
        for k in ("affected_record_count", "source_hashes"):
            assert k not in i, (i["issue_id"], k)
