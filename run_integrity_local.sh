#!/bin/bash
# Runs the read-only integrity audit on this computer (same code as the GitHub workflow).
# Needs the Hugging Face token in HF_TOKEN or ~/.config/nse-daily/token. Writes only to ./integrity_out/.
set -euo pipefail
cd "$(dirname "$0")"
export HF_REPO="${HF_REPO:-nirmal4090/nse-daily}" HF_HUB_DISABLE_PROGRESS_BARS=1
if [ -z "${HF_TOKEN:-}" ] && [ -s "$HOME/.config/nse-daily/token" ]; then export HF_TOKEN="$(cat "$HOME/.config/nse-daily/token")"; fi
[ -n "${HF_TOKEN:-}" ] || { echo "No HF token"; exit 1; }
[ -d .venv ] || python3 -m venv .venv
.venv/bin/pip install -q -r requirements.txt pyarrow xlrd openpyxl
YEARS="${YEARS:-$(seq 2000 $(date +%Y))}"
mkdir -p integrity_out/logs
.venv/bin/python integrity.py global > integrity_out/logs/global.log 2>&1 &
for y in $YEARS; do
  if [ -s "integrity_out/parts/$y/issues.csv" ]; then echo "$y done already"; continue; fi
  echo "$y"
done | grep -v already | xargs -P "${JOBS:-3}" -I{} sh -c '.venv/bin/python integrity.py year {} > integrity_out/logs/year_{}.log 2>&1 && tail -1 integrity_out/logs/year_{}.log || echo "year {} FAILED (see integrity_out/logs/year_{}.log)"'
wait
.venv/bin/python integrity.py combine > integrity_out/logs/combine.log 2>&1 && echo "combine done: integrity_out/final/" || echo "combine FAILED"
