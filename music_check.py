"""Is there music in a moment? Used to keep reels free of music (also soft background music,
jingles and singing).

Two layers:
  marked()    free and instant: the transcript has a music marker in that stretch
              ("[Music]", "(upbeat jazzy music)", "♪"), as YouTube captions often write
  listen()    the audio itself, with CLAP (laion/clap-htsat-unfused, zero-shot audio
              classification): every 5-second window is compared with descriptions of
              music and of plain speech. Only the audio of the moment is downloaded (yt-dlp
              --download-sections, a few seconds of work per moment).

check_rows() runs both on the moments the picker chose and drops the ones with music, so the
web app only offers music-free moments.

Usage: python music_check.py VIDEO_ID START END   -> music share per window
"""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import ytdl

import numpy as np

HERE = Path(__file__).parent
CLAP = "laion/clap-htsat-unfused"
CLAP_LOCAL = HERE / "models" / "clap-htsat-unfused"   # a copy of the model (no download needed)
WINDOW = 5.0
MUSIC_LABELS = ["music", "background music under people talking", "a song with singing",
                "a musical jingle or intro", "instrumental music"]
SPEECH_LABELS = ["people talking in a quiet room", "a podcast conversation without music",
                 "a man speaking", "a woman speaking", "laughter and talking"]
THRESHOLD = 0.5    # a window counts as music when the music labels together get more than this
MARKER = re.compile(r"\[(music|muziek)\]|\([^)]*music[^)]*\)|♪", re.I)
_model = {}


def marked(snips, a, b):
    """True if a transcript line between a and b has a music marker."""
    return any(MARKER.search(s["text"]) for s in snips if s["start"] < b and s["start"] + s["duration"] > a)


class ModelMissing(RuntimeError):
    """The music model is not on this computer: no music check is possible."""


def _load():
    if not _model:
        import torch
        from transformers import ClapModel, ClapProcessor
        dev = "mps" if torch.backends.mps.is_available() else "cpu"
        src = str(CLAP_LOCAL) if (CLAP_LOCAL / "config.json").exists() else CLAP
        try:
            model = ClapModel.from_pretrained(src).to(dev).eval()
            proc = ClapProcessor.from_pretrained(src)
        except Exception as e:
            raise ModelMissing("het muziekmodel (CLAP) ontbreekt: zet de map models/clap-htsat-unfused "
                               "in de projectmap of draai deploy/setup_mac_mini.sh opnieuw") from e
        with torch.no_grad():
            t = proc(text=MUSIC_LABELS + SPEECH_LABELS, return_tensors="pt", padding=True).to(dev)
            txt = model.get_text_features(**t)
            txt = getattr(txt, "pooler_output", txt)
            txt = txt / txt.norm(dim=-1, keepdim=True)
        _model.update(model=model, proc=proc, dev=dev, txt=txt, torch=torch)
    return _model


def unload():
    _model.clear()


def _audio(vid, a, b, folder):
    """48 kHz mono float audio of [a, b] of the YouTube video (only that part is downloaded)."""
    try:  # fast: only the HLS pieces of this moment
        src, t0 = ytdl.hls_section(vid, a, b, folder, video=False)
        cut = ["-ss", f"{a - t0:.3f}", "-t", f"{b - a:.3f}"]
    except Exception:  # no HLS: let yt-dlp cut the stream (slower)
        out = Path(folder) / "part.%(ext)s"
        ytdl.run(["-f", "bestaudio", "--download-sections", f"*{a:.1f}-{b:.1f}", "-o", str(out),
                  f"https://www.youtube.com/watch?v={vid}"], timeout=300)
        src, cut = next(p for p in Path(folder).glob("part.*")), []
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", *cut, "-i", str(src), "-ac", "1", "-ar", "48000",
                          "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32)


def scores(audio, sr=48000):
    """Music probability per WINDOW-second window."""
    m = _load()
    torch = m["torch"]
    n = int(WINDOW * sr)
    wins = [audio[i:i + n] for i in range(0, max(1, len(audio) - n // 2), n)]
    wins = [w for w in wins if len(w) > sr]  # skip a last scrap under 1 s
    if not wins:
        return []
    with torch.no_grad():
        x = m["proc"](audio=wins, sampling_rate=sr, return_tensors="pt").to(m["dev"])
        emb = m["model"].get_audio_features(**x)
        emb = getattr(emb, "pooler_output", emb)
        emb = emb / emb.norm(dim=-1, keepdim=True)
        p = (100 * emb @ m["txt"].T).softmax(-1).cpu().numpy()
    return p[:, :len(MUSIC_LABELS)].sum(1).tolist()


def listen(vid, a, b):
    """(has_music, [music probability per window])."""
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        s = scores(_audio(vid, a, b, tmp))
    return any(x > THRESHOLD for x in s), s


def check_rows(vid, rows, snips, top, status=print):
    """Drop moments with music: first by transcript markers, then by listening. rows are the
    candidates best first (more than top); returns at most top music-free rows, renumbered."""
    keep, dropped = [], []
    try:
        for r in rows:
            if len(keep) >= top:
                break
            if marked(snips, r["start_sec"], r["end_sec"]):
                dropped.append((r, "muziek in de ondertitels"))
                continue
            status(f"muziekcheck: moment {len(keep) + len(dropped) + 1} beluisteren")
            try:
                music, s = listen(vid, r["start_sec"], r["end_sec"])
            except ModelMissing:
                raise  # never offer moments as music-free without having listened
            except Exception as e:  # download failed: keep it, but say so
                r["music_check"] = f"niet gecontroleerd ({type(e).__name__})"
                keep.append(r)
                continue
            if music:
                dropped.append((r, f"muziek gehoord (max {max(s):.0%})"))
            else:
                r["music_check"] = "geen muziek"
                keep.append(r)
    finally:
        unload()
    for i, r in enumerate(keep, 1):
        r["rank"] = i
    return keep, dropped


if __name__ == "__main__":
    import pick_clips as pc
    music, s = listen(pc.video_id(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]))
    print("MUZIEK" if music else "geen muziek", [round(x, 2) for x in s])
