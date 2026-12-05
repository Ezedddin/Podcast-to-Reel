"""Transcribe a YouTube video locally with Whisper instead of YouTube's captions.

YouTube blocks an IP after ~10 caption requests and keeps it blocked for hours.
Downloading audio goes through a different, much less strict route, so we
download the audio and transcribe it ourselves (mlx-whisper, Apple Silicon).

Output has the same shape as fill_transcripts.get_transcript:
[{"text", "start", "duration"}, ...], cached in transcripts/whisper/{id}.json.

Needs: pip install yt-dlp mlx-whisper   (and ffmpeg)
"""
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# the model is cached after the first run; without this every transcribe() call
# asks Hugging Face for updates, and that request can hang forever on bad wifi
os.environ.setdefault("HF_HUB_OFFLINE", "1")

HERE = Path(__file__).parent
CACHE = HERE / "transcripts" / "whisper"
MODEL = "mlx-community/whisper-small.en-mlx"
PAUSE = 5          # seconds between downloads
BLOCK_WAIT = 900   # bot check / rate limit: wait this long, then retry
RETRY = True       # False (web app): raise at once instead of waiting BLOCK_WAIT


class Unavailable(Exception):
    """Video was removed, made private, or is otherwise gone."""


def _download_audio(vid, folder):
    while True:
        p = subprocess.run(
            [sys.executable, "-m", "yt_dlp", "-q", "--no-warnings", "--force-ipv4", "-f", "bestaudio[ext=m4a]/bestaudio",
             "-o", f"{folder}/{vid}.%(ext)s", f"https://www.youtube.com/watch?v={vid}"],
            capture_output=True, text=True, timeout=1800)
        files = list(Path(folder).glob(f"{vid}.*"))
        if p.returncode == 0 and files:
            time.sleep(PAUSE)
            return files[0]
        err = p.stderr
        if "confirm your age" in err or "members" in err.lower():
            raise Unavailable("age")  # needs a signed-in account; skip
        if any(s in err for s in ("not available", "Private video", "removed", "terminated", "does not exist",
                                  "unavailable", "Incomplete YouTube ID", "not a valid URL", "Unsupported URL",
                                  "HTTP Error 404")):
            raise Unavailable("gone")
        if not RETRY:
            raise RuntimeError(f"download mislukt: {err.strip()[-200:]}")
        print(f"  download failed for {vid}, waiting: {err.strip()[-150:]}", flush=True)
        time.sleep(BLOCK_WAIT)


def get_transcript(vid):
    path = CACHE / f"{vid}.json"
    if path.exists():
        return json.loads(path.read_text())
    import mlx_whisper
    with tempfile.TemporaryDirectory() as tmp:
        audio = _download_audio(vid, tmp)
        r = mlx_whisper.transcribe(str(audio), path_or_hf_repo=MODEL, language="en",
                                   condition_on_previous_text=False)  # avoids repetition loops on long audio
    data = [{"text": s["text"].strip(), "start": round(s["start"], 2), "duration": round(s["end"] - s["start"], 2)}
            for s in r["segments"] if s["text"].strip()]
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False))
    return data
