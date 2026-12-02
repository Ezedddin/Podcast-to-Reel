#!/bin/bash
# Run the web app as a background service on the Mac mini (launchd): it starts when you log in,
# restarts by itself if it crashes, and is reachable from your network on port 8000.
#   bash deploy/install_service.sh          install or restart (also after an update)
#   bash deploy/install_service.sh stop     stop and remove the service
set -euo pipefail
cd "$(dirname "$0")/.."
DIR="$(pwd)"
LABEL="com.pctoreel.webapp"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
PORT="${PORT:-8000}"

DOMAIN="gui/$(id -u)"
stop_service() {
  launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null || true
  # bootout returns before the old process is gone; wait for it (else bootstrap fails with error 5)
  for _ in $(seq 1 20); do
    launchctl print "$DOMAIN/$LABEL" >/dev/null 2>&1 || return 0
    sleep 0.5
  done
}
stop_service
if [ "${1:-}" = "stop" ]; then
  rm -f "$PLIST"
  echo "Service gestopt en verwijderd."
  exit 0
fi

grep -q "^APP_PASSWORD=" .env 2>/dev/null || { echo "Zet eerst APP_PASSWORD=... in .env (zie DEPLOY_MAC_MINI.md)." >&2; exit 1; }
mkdir -p logs "$HOME/Library/LaunchAgents"
cat > "$PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$LABEL</string>
  <key>WorkingDirectory</key><string>$DIR</string>
  <key>ProgramArguments</key>
  <array>
    <string>$DIR/.venv/bin/python</string>
    <string>$DIR/webapp.py</string>
    <string>--host</string><string>0.0.0.0</string>
    <string>--port</string><string>$PORT</string>
  </array>
  <key>EnvironmentVariables</key>
  <dict>
    <key>PATH</key><string>/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin</string>
    <key>PYTHONUNBUFFERED</key><string>1</string>
  </dict>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>ThrottleInterval</key><integer>10</integer>
  <key>StandardOutPath</key><string>$DIR/logs/webapp.log</string>
  <key>StandardErrorPath</key><string>$DIR/logs/webapp.log</string>
</dict>
</plist>
EOF
plutil -lint "$PLIST" >/dev/null
if ! launchctl bootstrap "$DOMAIN" "$PLIST" 2>/dev/null; then
  sleep 3; stop_service
  if ! launchctl bootstrap "$DOMAIN" "$PLIST"; then
    echo "Starten via launchd lukt niet. Ben je via SSH ingelogd? Log dan eerst in op de Mac mini zelf" >&2
    echo "(scherm of Screen Sharing) en draai dit script daar in Terminal." >&2
    exit 1
  fi
fi
launchctl kickstart -k "$DOMAIN/$LABEL" 2>/dev/null || true
sleep 3
if ! launchctl print "$DOMAIN/$LABEL" 2>/dev/null | grep -q "state = running"; then
  echo "De service start niet. Laatste regels van het logboek:" >&2
  tail -20 logs/webapp.log >&2 || true
  exit 1
fi
echo "Webapp draait. Open vanaf je laptop of telefoon (zelfde wifi):"
echo "  http://$(scutil --get LocalHostName 2>/dev/null || hostname -s).local:$PORT"
echo "Inloggen: gebruikersnaam mag alles zijn, wachtwoord = APP_PASSWORD uit .env"
echo "Logboek: tail -f $DIR/logs/webapp.log"
