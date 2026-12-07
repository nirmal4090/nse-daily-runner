# nse-daily-runner

Code only. This repository runs the NSE daily collection, history builders and integrity checks on GitHub Actions.
It holds no market data: every job reads from and writes to a private Hugging Face dataset.

## Setup

- Secret `HF_TOKEN`: a Hugging Face write token for the dataset.
- Variable `HF_REPO` (optional): the dataset id.
- Secret `RATES_INPUT_B64` (only for `rates_daily`, first run): bootstraps the rates inputs into the dataset.

## Rules the workflows follow

- No data is committed to this repository.
- No workflow uploads data as a GitHub artifact, except short-lived (1 day) copies of public RBI pages in `rates_rbi`.
- Logs print counts and status only, never rows.
- No workflow runs on `pull_request`, so forks never see the secrets.

## Workflows

| Workflow | Trigger | What it does |
|---|---|---|
| collect | weekdays | Downloads the day's NSE files to the dataset, with a 7-day gap-fill |
| backfill, index_history | manual / weekly | Builds history folders in the dataset |
| unified, fo_unified, reference | manual | Builds parquet views in the dataset |
| dedupe | manual | Scans for duplicate files and logs proposed changes |
| integrity | manual | Integrity audit; results go to `integrity_report/` in the dataset |
| rates_daily, rates_rbi | daily / manual | Risk-free rate series |
| backup | weekly | Copies the dataset to a private backup dataset |
| keepalive | monthly | Re-enables workflows so schedules don't pause |
