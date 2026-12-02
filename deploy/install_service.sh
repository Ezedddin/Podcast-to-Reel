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

launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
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
launchctl bootstrap "gui/$(id -u)" "$PLIST"
sleep 3
echo "Webapp draait. Open vanaf je laptop of telefoon (zelfde wifi):"
echo "  http://$(scutil --get LocalHostName 2>/dev/null || hostname -s).local:$PORT"
echo "Inloggen: gebruikersnaam mag alles zijn, wachtwoord = APP_PASSWORD uit .env"
echo "Logboek: tail -f $DIR/logs/webapp.log"
