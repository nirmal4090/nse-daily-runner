# Research studies (none yet: strategy research has not started)

Rules for any code placed here, enforced by `tests/test_access_policy.py` in CI:

1. Read data only through `research.loader.ResearchLoader` and run through `research.run.official_run`, which evaluates the
   restriction engine and writes a lineage record for the run.
2. Do not reference refused paths (`fo_unified/`, `delivery_unified/`, `reference/lot_sizes`, `reference/expiries`, `fpi/`,
   `rates/`, `mf/`, `moneycontrol/`, `costs/`) or `cm_unified/` directly.
3. Do not call `hf_hub_download`, `snapshot_download`, `HfFileSystem` or `hf://` paths directly.
4. Compute returns with `ResearchLoader.returns()` (K1 exclusions always applied), not `research.pit.returns`.

Limitation: these are code checks. Anyone with the HF token can still read any file in the dataset (OI-PL-002).
