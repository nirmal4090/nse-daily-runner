#!/usr/bin/env bash
# One-time setup on an Oracle Cloud Always Free Ubuntu VM. Run as the default "ubuntu" user:
#   bash setup.sh
# Asks for the Hugging Face write token, makes a read-only GitHub deploy key for the private code repo,
# installs Python, and schedules the jobs with systemd timers (New York time, catch up after downtime).
set -euo pipefail
REPO="${REPO:-nirmal4090/nse-daily-runner}"
APP="$HOME/nse-runner"; CFG="$HOME/.config/nse-daily"
mkdir -p "$APP" "$CFG"; chmod 700 "$CFG"
sudo apt-get update -qq && sudo apt-get install -y -qq git python3-venv python3-pip >/dev/null

if [ ! -s "$CFG/env" ]; then
  if [ -s "$CFG/token" ]; then tok=$(cat "$CFG/token"); else read -rsp "Hugging Face write token (hidden): " tok; echo; fi
  read -rp "HF dataset id [nirmal4090/nse-daily]: " rid; rid="${rid:-nirmal4090/nse-daily}"
  printf 'HF_TOKEN=%s\nHF_REPO=%s\nBACKUP_REPO=%s-backup\n' "$tok" "$rid" "$rid" > "$CFG/env"; chmod 600 "$CFG/env"
fi

KEY="$HOME/.ssh/nse_runner_deploy"
if [ ! -s "$KEY" ]; then
  ssh-keygen -q -t ed25519 -N "" -C "oracle-nse-runner" -f "$KEY"
  echo; echo "Add this key at https://github.com/$REPO/settings/keys/new (title: oracle, leave 'Allow write access' OFF):"
  echo; cat "$KEY.pub"; echo; read -rp "Press Enter after adding it... "
fi
grep -q "Host github-nse" "$HOME/.ssh/config" 2>/dev/null || printf 'Host github-nse\n  HostName github.com\n  User git\n  IdentityFile %s\n  IdentitiesOnly yes\n' "$KEY" >> "$HOME/.ssh/config"
ssh-keyscan -q github.com >> "$HOME/.ssh/known_hosts" 2>/dev/null
[ -d "$APP/code/.git" ] || git clone -q "github-nse:$REPO.git" "$APP/code"
[ -d "$APP/venv" ] || python3 -m venv "$APP/venv"
"$APP/venv/bin/pip" install -q --upgrade pip
"$APP/venv/bin/pip" install -q -r "$APP/code/requirements.txt" pyarrow
cp "$APP/code/oracle/run.sh" "$APP/run.sh"; chmod +x "$APP/run.sh"

# rates inputs: paste once if they are not on HF yet (run.sh uploads them on the first build)
# (optional) put the wrapped base64 text in ~/rates_input.b64 before running setup
if [ -s "$HOME/rates_input.b64" ]; then base64 -d "$HOME/rates_input.b64" > "$CFG/rates_input.tgz" && chmod 600 "$CFG/rates_input.tgz" && tar tzf "$CFG/rates_input.tgz" && rm "$HOME/rates_input.b64"; fi

unit() {  # name, OnCalendar..., command
  local n=$1 cmd=$2; shift 2
  sudo tee /etc/systemd/system/nse-$n.service >/dev/null <<U
[Unit]
Description=nse-daily $n
Wants=network-online.target
After=network-online.target
[Service]
Type=oneshot
User=$USER
ExecStart=$APP/run.sh $cmd
TimeoutStartSec=6h
U
  { echo "[Unit]"; echo "Description=nse-daily $n timer"; echo "[Timer]"
    for c in "$@"; do echo "OnCalendar=$c"; done
    echo "Persistent=true"; echo "RandomizedDelaySec=120"; echo "[Install]"; echo "WantedBy=timers.target"; } | sudo tee /etc/systemd/system/nse-$n.timer >/dev/null
}
unit collect collect      "Mon..Fri 09:23 America/New_York"
unit catchup catchup      "Mon..Fri 12:41 America/New_York" "Mon..Fri 16:41 America/New_York"
unit index-history index_history "Sat 11:00 America/New_York"
unit backup backup        "Sat 23:30 America/New_York"
sudo systemctl daemon-reload
sudo systemctl enable --now nse-collect.timer nse-catchup.timer nse-index-history.timer nse-backup.timer
echo; systemctl list-timers 'nse-*' --no-pager
echo; echo "Done. Test now with:  sudo systemctl start nse-collect   then   tail -f $APP/logs/collect-*.log"
