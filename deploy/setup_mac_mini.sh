#!/bin/bash
# One-time setup on the Mac mini (Apple Silicon), run inside the project folder:
#   bash deploy/setup_mac_mini.sh
# Installs Homebrew packages (python 3.14, ffmpeg), makes .venv, installs the Python packages
# and downloads the small models the app loads from Hugging Face (Whisper, MiniLM).
set -euo pipefail
cd "$(dirname "$0")/.."

if [ "$(uname -m)" != "arm64" ]; then
  echo "Dit werkt alleen op een Mac met Apple Silicon (M1/M2/M3/M4): MLX draait niet op Intel." >&2
  exit 1
fi
if ! command -v brew >/dev/null; then
  echo "Homebrew ontbreekt. Installeer het eerst via https://brew.sh en start dit script opnieuw." >&2
  exit 1
fi

echo "== Homebrew: python 3.14, ffmpeg en deno (deno: nodig voor YouTube-downloads)"
brew install python@3.14 ffmpeg deno

echo "== Python-omgeving (.venv)"
PY="$(brew --prefix python@3.14)/bin/python3.14"
[ -d .venv ] || "$PY" -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt

echo "== Modellen van Hugging Face downloaden (eenmalig)"
HF_HUB_OFFLINE=0 .venv/bin/python - <<'EOF'
from huggingface_hub import snapshot_download
from pathlib import Path
repos = ["mlx-community/whisper-small.en-mlx", "sentence-transformers/all-MiniLM-L6-v2"]
if not Path("models/clap-htsat-unfused/config.json").exists():  # music model, unless copied in already
    repos.append("laion/clap-htsat-unfused")
for repo in repos:
    snapshot_download(repo)
    print("ok", repo)
EOF

if [ ! -e models/qwen3.5-4b-mlx/config.json ]; then
  echo "== 4B-model maken uit de adapter (downloadt eenmalig ~9 GB basismodel, daarna weer weg)"
  HF_HUB_OFFLINE=0 .venv/bin/python prepare_local_llm.py models/qwen3.5-4b-adapter qwen3.5-4b
  HF_HUB_OFFLINE=0 .venv/bin/python - <<'EOF2'
from huggingface_hub import scan_cache_dir
info = scan_cache_dir()
revs = [r.commit_hash for repo in info.repos if repo.repo_id == "Qwen/Qwen3.5-4B" for r in repo.revisions]
if revs:
    s = info.delete_revisions(*revs)
    print(f"basismodel uit de cache verwijderd ({s.expected_freed_size_str})")
    s.execute()
EOF2
fi

echo "== Controle"
for f in models/qwen3.5-4b-mlx/config.json models/distill.joblib .env; do
  [ -e "$f" ] && echo "ok   $f" || echo "MIST $f"
done
if [ -e models/clap-htsat-unfused/model.safetensors ]; then
  echo "ok   muziekmodel (CLAP)"; else echo "MIST muziekmodel (CLAP): kopieer models/clap-htsat-unfused van je laptop"; fi
grep -q "^APP_PASSWORD=" .env 2>/dev/null && echo "ok   APP_PASSWORD in .env" || echo "MIST APP_PASSWORD in .env (zie DEPLOY_MAC_MINI.md)"
[ -e client_secret.json ] && echo "ok   client_secret.json" || echo "MIST client_secret.json (alleen nodig voor YouTube)"
[ -e youtube_token.json ] && echo "ok   youtube_token.json" || echo "MIST youtube_token.json (kopieer hem van je laptop, zie DEPLOY_MAC_MINI.md)"

echo
echo "Volgende stap: bash deploy/install_service.sh   (start de webapp nu en bij elke opstart)"
