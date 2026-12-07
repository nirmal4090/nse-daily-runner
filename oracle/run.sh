#!/usr/bin/env bash
# Runs one job the same way GitHub Actions does: fresh copy of the code in a temp folder, data only to HF.
# Usage: run.sh collect | catchup | build | index_history | backup | integrity <years...>
set -uo pipefail
APP="$HOME/nse-runner"; CODE="$APP/code"; LOG="$APP/logs"
set -a; . "$HOME/.config/nse-daily/env"; set +a
export HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONUNBUFFERED=1
mkdir -p "$LOG"; job="$1"; shift || true
exec >>"$LOG/$job-$(date -u +%Y%m).log" 2>&1
echo "===== $job start $(date -u +%FT%TZ)"
git -C "$CODE" pull -q --ff-only || echo "warning: git pull failed, using the code already here"
"$APP/venv/bin/pip" install -q -r "$CODE/requirements.txt" pyarrow
W=$(mktemp -d "$APP/work.XXXX"); trap 'rm -rf "$W"' EXIT
cp -r "$CODE/." "$W/"; rm -rf "$W/.git"; cd "$W"; PATH="$APP/venv/bin:$PATH"
Y=$(date -u +%Y); YEARS="$Y"; [ "$(date -u +%m%d)" -le 0107 ] && YEARS="$((Y-1)) $Y"
step() { echo "--- $*"; "$@" || { echo "FAILED: $*"; rc=1; }; }
rc=0
case "$job" in
  collect|catchup)
    step python hf_sync.py pull-status --days 7
    step python collect.py --days 7
    have=$(python hf_sync.py fpi-have | tail -1); step python fpi.py --out fpi --from 2000-01 --skip $have; step python hf_sync.py push-fpi
    step bash -c "python hf_sync.py pull-mc && python mc_fiidii.py --out moneycontrol && python hf_sync.py push-mc"
    step python chain.py --missing
    step python hf_sync.py push data
    step python hf_sync.py dedupe-lots
    step python vix.py
    if [ "$job" = collect ]; then cd /; rm -rf "$W"; exec "$0" build; fi ;;
  build)   # what the workflow_run chain does after collect on GitHub
    for y in $YEARS; do for ds in cm delivery participant; do step python unified.py $ds $y; done; done; step python unified.py finish
    for y in $YEARS; do step python fo_unified.py year $y; done; step python fo_unified.py finish
    for y in $YEARS; do step python reference.py year $y; done; step python reference.py finish
    step python rates/rbi_tbill.py year $Y; [ "$(date -u +%m%d)" -le 0110 ] && step python rates/rbi_tbill.py year $((Y-1))
    step python rates/rbi_tbill.py dbie
    python inputs.py pull || true
    if [ ! -s rates_input/rf_auctions.csv ] && [ -s "$HOME/.config/nse-daily/rates_input.tgz" ]; then
      tar xzf "$HOME/.config/nse-daily/rates_input.tgz" && step python inputs.py push rates_input/rf_auctions.csv rates_input/handbook_pdf_auctions.csv
    fi
    if [ -s rates_input/rf_auctions.csv ]; then step python rates/rates_build.py; else echo "FAILED: rates_input missing on HF"; rc=1; fi ;;
  index_history)
    step python index_history.py --out index_history; step python hf_sync.py push-indices
    step bash -c "python hf_sync.py history-index && python -c \"import hf_sync; hf_sync.api.upload_file(path_or_fileobj='HISTORY.md', path_in_repo='HISTORY.md', repo_id=hf_sync.repo_id(), repo_type='dataset', commit_message='HISTORY.md')\"" ;;
  backup) step python backup.py run ;;
  integrity)
    "$APP/venv/bin/pip" install -q xlrd openpyxl
    for y in "$@"; do
      step python integrity.py year $y && step python inputs.py integrity-push integrity_out/parts/$y integrity_report/parts/$y
      rm -rf /tmp/hf_* 2>/dev/null
    done
    step python integrity.py global && step python inputs.py integrity-push integrity_out/global integrity_report/global
    step python inputs.py integrity-pull integrity_report/parts integrity_out/parts
    step python inputs.py integrity-pull integrity_report/global integrity_out/global
    step bash -c "python integrity.py combine > /dev/null" ;;
  *) echo "unknown job $job"; rc=2 ;;
esac
echo "===== $job end rc=$rc $(date -u +%FT%TZ)"; exit $rc
