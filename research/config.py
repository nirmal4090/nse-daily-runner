"""Phase 7 research configuration: which files are approved for research, their keys, required columns,
quarantine sources and version requirements. The input lock (research/<version>/manifests/input_lock.json) pins
every one of these files by HF revision, SHA-256, rows, schema and date range; the loader refuses anything else.
"""
RESEARCH_VERSION = "7-1.2"
BASE_RESEARCH_VERSION = "7-1.1"   # 7-1.2 = the 7-1.1 lock unchanged + the 7-1.2 register + review evidence files (per-file revision)
ADJUSTMENT_VERSION = "6C-2"
PARSER_VERSION = "stage1-parser-v2"
YEARS = list(range(2000, 2027))

# Approved research layer. L1 files that still contain quarantined rows are listed under REFUSED_FOR_RESEARCH.
DATASETS = {
    "cm": dict(
        pattern="cm_unified/cm_{year}.parquet", years=YEARS, kind="parquet", date_col="date",
        key=["date", "symbol", "series"],
        required=["date", "symbol", "series", "isin", "open", "high", "low", "close", "prev_close", "volume", "source"],
        note="Raw NSE prices (execution). Quarantines applied by the loader from logs (CM has no clean file)."),
    "cm_adjusted": dict(
        pattern="repair/06c/cm_adjusted/cm_adjusted_{year}.parquet", years=YEARS, kind="parquet", date_col="date",
        key=["date", "symbol", "series"],
        required=["date", "symbol", "series", "open", "high", "low", "close", "adj_factor", "adj_open", "adj_high", "adj_low",
                  "adj_close", "adjustment_version"],
        meta="repair/06c/cm_adjusted/summary.json",
        note="Stage 1 adjusted prices (splits, bonuses, consolidations only). Valid only while built_from_cm_unified hashes match."),
    "fo": dict(
        pattern="repair/04_fo/implementation/clean/fo_clean_{year}.parquet", years=YEARS, kind="parquet", date_col="date",
        key=["date", "instrument", "symbol", "expiry", "strike", "option_type", "option_type_raw"],
        required=["date", "instrument", "symbol", "expiry", "strike", "option_type", "option_type_raw", "open", "high", "low",
                  "close", "settle", "contracts", "oi", "label"],
        note="Phase 4 clean F&O (866 quarantined rows removed, labels kept)."),
    "delivery": dict(
        pattern="repair/05_delivery/implementation/clean/delivery_clean_{year}.parquet", years=list(range(2002, 2027)),
        kind="parquet", date_col="date", key=["date", "symbol", "series"],
        required=["date", "symbol", "series", "traded_qty", "deliverable_qty", "deliverable_pct", "label"],
        note="Phase 5 clean delivery (6,230 quarantined rows removed, 2,255 Excel rows added)."),
    "participant": dict(
        pattern="participant_unified/participant_{year}.parquet", years=list(range(2012, 2027)), kind="parquet",
        date_col="date", key=["date", "kind", "client_type"],
        required=["date", "kind", "client_type", "total_long", "total_short"],
        note="Field-level quarantine applied by the loader from the 6A participant quarantine log."),
    "index_history": dict(
        pattern="index_history/{name}.csv", names="index_history/summary.csv", kind="csv_text", date_col="date",
        key=["date"], required=["date", "open", "high", "low", "close"],
        note="Index levels. Exclusions applied by raw line from the 6A exclusion rule file."),
}

# Small reference / audit files pinned whole (hash, rows, columns).
REFERENCE_FILES = {
    "adjustment_factors": "repair/06c/adjustment_factors.csv",
    "ca_classification": "repair/06c/ca_stage1_classification.csv",
    "ca_coverage_by_symbol": "repair/06c/ca_coverage_by_symbol.csv",
    "ca_coverage_by_year": "repair/06c/ca_coverage_by_year.csv",
    "candidate_unrecorded_ca": "repair/06c/candidate_unrecorded_corporate_actions.csv",
    "cm_extreme_move_labels": "repair/06c/cm_extreme_move_labels.csv",
    "cm_spike_quarantine": "repair/06c/cm_spike_quarantine_log.csv",
    "prev_close_2001_07_02": "repair/06c/prev_close_2001_07_02_labels.csv",
    "symbol_continuity": "repair/06c/symbol_continuity.csv",
    "symbol_mapping_unresolved": "repair/06c/review_conditions/symbol_mapping_unresolved.csv",
    "nifty50_membership": "repair/06c/index_membership/index_membership_nifty50.csv",
    "nifty50_changes": "repair/06c/index_membership/nifty50_changes_resolved.csv",
    "early_ended_contracts": "repair/06c/early_ended_contract_labels.csv",
    "register_records": "repair/unresolved_register_records.csv",
    "fo_quarantine": "repair/04_fo/implementation/quarantine_log.csv",
    "delivery_quarantine": "repair/05_delivery/implementation/quarantine_log.csv",
    "delivery_file_quarantine": "repair/05_delivery/implementation/file_quarantine.csv",
    "cm_missing_delivery_labels": "repair/05_delivery/implementation/cm_missing_delivery_labels.csv",
    "lot_sizes": "repair/06_reference/implementation/lot_sizes_labelled.csv",
    "expiries": "repair/06_reference/implementation/expiries_labelled.csv",
    "index_exclusions": "repair/06_reference/implementation/clean/index_clean_exclusions.csv",
    "index_labels": "repair/06_reference/implementation/index_labels.csv",
    "participant_quarantine": "repair/06_reference/implementation/participant_quarantine_log.csv",
    "participant_labels": "repair/06_reference/implementation/participant_labels.csv",
    "fo_coverage": "fo_unified/coverage.csv",
    "gaps": "integrity_report/final/audit/gaps.csv",
    "open_items": "research/7-1.2/open_items/research_open_items.csv",
    # 7-1.2 review evidence (each pinned at its own HF revision)
    "nse_suspended_list": "repair/phase7_1_2_review/nse_suspended.csv",          # NSE current suspension list, fetched 2026-12-11 (retrospective)
    # 7-1.2: frozen union of the 7-1.1 and 7-1.2 Wayback comparisons (captures fetched differ between runs; 7-1.2 rows record the
    # capture actually served). Written once by `review72 lotsu`, then locked.
    "lot_nse_comparisons": "repair/phase7_1_2_review/lot_size_vs_nse_files_union.csv",
    "lot_nse_snapshots": "repair/phase7_1_2_review/lot_size_snapshots_union.csv",
    "nse_delisted": "repair/06b_audit/probe/nse_delisted.csv",
}

# Present in the dataset but refused for research reads (they still contain quarantined rows, or are unaudited).
REFUSED_FOR_RESEARCH = {
    "fo_unified/": "contains the 866 Phase 4 quarantined rows; use the approved 'fo' layer",
    "delivery_unified/": "contains the 6,230 Phase 5 quarantined rows and lacks the 2022-08-08 rows; use 'delivery'",
    "reference/lot_sizes": "unlabelled; use the 6A labelled lot table",
    "reference/expiries": "unlabelled; use the 6A labelled expiry table",
    "fpi/": "not audited (OI-OT-003)", "rates/": "not audited (OI-OT-003)", "mf/": "not audited (OI-OT-003)",
    "moneycontrol/": "not audited (OI-OT-003)", "costs/": "not audited (OI-OT-003)",
}

# Checks that can never be overridden (integrity). Restrictions can be acknowledged with a documented override.
NON_OVERRIDABLE = {"hash_mismatch", "schema_change", "missing_source", "duplicate_key", "row_count", "stale_derived",
                   "version_incompatible", "after_cutoff", "refused_path", "pit_unestablishable"}

DEFAULT_SERIES = ("EQ", "BE", "BZ")  # equity universe series; T0, SM, debt and others are opt-in
