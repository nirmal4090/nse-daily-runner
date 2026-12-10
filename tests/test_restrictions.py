"""Restriction engine tests against the curated register spec (offline)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from research.open_items_spec import ITEMS
from research import restrictions as R

REG = [dict(i, affected_research_types=";".join(i.get("affected_research_types", []))) for i in ITEMS]


def ev(**k):
    base = dict(research_types=["cross_sectional_equity"], datasets=["cm_adjusted"], start="2010-01-01", end="2015-12-31", indices=[])
    base.update(k)
    return R.evaluate(base, REG)


def test_no_universal_ready_flag():
    assert "research_ready" not in ev()


def test_post_2005_equity_is_approved_with_warnings():
    r = ev()
    assert r["outcome"] == "APPROVED_WITH_WARNINGS" and r["reasons"] and r["human_readable"]


def test_pre_2005_restricted_unless_acknowledged():
    assert ev(start="2003-01-01")["outcome"] == "RESTRICTED"
    ok = ev(start="2003-01-01", acknowledgements=[{"issue_id": "OI-CA-001", "reason": "study accepts incomplete CA", "operator": "nirmal"}])
    assert ok["outcome"] == "APPROVED_WITH_WARNINGS"
    bad = ev(start="2003-01-01", acknowledgements=[{"issue_id": "OI-CA-001", "reason": "", "operator": ""}])
    assert bad["outcome"] == "RESTRICTED"


def test_other_index_membership_blocked():
    assert ev(research_types=["index_membership_universe"], indices=["NIFTY BANK"])["outcome"] == "BLOCKED"
    assert ev(research_types=["index_membership_universe"], indices=["NIFTY 50"])["outcome"] == "APPROVED_WITH_WARNINGS"


def test_ca_announcement_signals_blocked():
    assert ev(research_types=["event_study_corporate_action"], uses_ca_event_signals=True)["outcome"] == "BLOCKED"


def test_unaudited_dataset_restricted():
    assert ev(datasets=["cm_adjusted", "fpi"])["outcome"] == "RESTRICTED"


def test_lot_sizing_before_2024_restricted():
    assert ev(research_types=["fo_pnl_and_position_sizing"], datasets=["fo"], start="2015-01-01", end="2016-01-01")["outcome"] == "RESTRICTED"


def test_unknown_request_blocked():
    assert ev(research_types=["astrology"])["outcome"] == "BLOCKED"
    assert ev(datasets=["unknown"])["outcome"] == "BLOCKED"


def test_reasons_are_machine_readable():
    for r in ev(start="2003-01-01")["reasons"]:
        assert {"issue_id", "outcome", "action", "message"} <= set(r)
