# Running on an Oracle Cloud Always Free VM

Optional alternative to the GitHub workflows (not in use). The VM runs the same jobs as the GitHub workflows, on systemd timers in New York time, and writes data only
to the private Hugging Face dataset. The code repo stays private; the VM reads it with a read-only deploy key.

| Timer | When (New York) | Job |
|---|---|---|
| nse-collect | Mon-Fri 09:23 | collect, then the parquet views (unified, fo_unified, reference) and rates |
| nse-catchup | Mon-Fri 12:41, 16:41 | collect only, fills anything the morning run missed |
| nse-index-history | Sat 11:00 | index history |
| nse-backup | Sat 23:30 | dataset backup |

Each run copies the code to a fresh temp folder (like a GitHub runner), so nothing builds up on disk.
Logs: `~/nse-runner/logs/<job>-<YYYYMM>.log`. Manual run: `sudo systemctl start nse-collect`.
Integrity audit for some years: `~/nse-runner/run.sh integrity 2021 2022 2023 2024 2025 2026`.

Setup: `bash setup.sh` on the VM (see the comments at the top of the script).
