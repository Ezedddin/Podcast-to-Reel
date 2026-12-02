#!/bin/bash
# Copy the project from this Mac to the Mac mini (only what the web app needs).
# Usage (from the project folder on your laptop):
#   bash deploy/sync_to_mini.sh GEBRUIKER@MACMINI.local
# Needs "Remote Login" (SSH) switched on on the Mac mini. Run it again to send updates;
# only changed files are copied.
set -euo pipefail
TARGET="${1:?gebruik: bash deploy/sync_to_mini.sh gebruiker@macmini.local}"
DEST="${2:-pc_to_reel}"          # folder in the home directory of the Mac mini
cd "$(dirname "$0")/.."

rsync -av --progress \
  --exclude ".venv/" --exclude "__pycache__/" --exclude "tmp*/" \
  --exclude "distill_cache*/" --exclude "source_videos/" --exclude "embeddings/" \
  --exclude "backups/" --exclude "llm_dataset/" --exclude "text_features/" \
  --exclude "models/*-adapter/" --exclude "models/qwen2.5-1.5b-mlx/" \
  --exclude "logs/" --exclude ".DS_Store" \
  ./ "$TARGET:$DEST/"

echo
echo "Klaar. Op de Mac mini (eerste keer):  cd ~/$DEST && bash deploy/setup_mac_mini.sh"
echo "Na een update:                        cd ~/$DEST && bash deploy/install_service.sh"
