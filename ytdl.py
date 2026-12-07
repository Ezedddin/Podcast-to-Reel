"""One place for how yt-dlp is called by the web app.

  - IPv4 only: on networks with broken IPv6 (seen on the Mac mini) downloads otherwise hang
  - a JavaScript runtime for YouTube's signature challenges (yt-dlp needs one since late 2025):
    deno if installed (yt-dlp's default), else node; the solver scripts come from the
    yt-dlp-ejs package (pip install "yt-dlp[default]")
  - errors show yt-dlp's own message instead of only "exit status 1"
"""
import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def base():
    cmd = [sys.executable, "-m", "yt_dlp", "-q", "--no-warnings", "--force-ipv4"]
    if not shutil.which("deno") and shutil.which("node"):
        cmd += ["--js-runtimes", "node"]
    return cmd


class DownloadError(RuntimeError):
    pass


def run(args, timeout=900):
    """Run yt-dlp with these arguments; raises DownloadError with yt-dlp's message on failure."""
    p = subprocess.run(base() + list(args), capture_output=True, text=True, timeout=timeout)
    if p.returncode:
        lines = [l for l in (p.stderr or p.stdout or "").strip().splitlines() if l.strip()]
        msg = " | ".join(lines[-3:]) or f"exit status {p.returncode}"
        if "Sign in to confirm" in msg or "not a bot" in msg:
            msg = "YouTube vraagt om een bot-check voor dit netwerk/IP-adres. " + msg
        elif "No supported JavaScript runtime" in msg or "Requested format is not available" in msg:
            msg = ("yt-dlp kan YouTube niet ontsleutelen: installeer deno (brew install deno) of node. " + msg)
        raise DownloadError(f"YouTube-download mislukt: {msg}")
    return p


# --- fast sections -------------------------------------------------------------------------
# yt-dlp --download-sections lets ffmpeg read the stream from the start point on, one request
# after the other: ~100 s for a 1-minute 1080p moment. YouTube also offers every video as HLS:
# a playlist of ~6-second pieces. Fetching only the pieces of the moment, 8 at a time, takes a
# few seconds.

HLS_WORKERS = 8


def _formats(vid, fmt):
    """The formats yt-dlp picks for fmt (sorted the usual way: original audio language first)."""
    p = run(["-f", fmt, "-S", "res:1080,ext:mp4", "-J", f"https://www.youtube.com/watch?v={vid}"], timeout=120)
    info = json.loads(p.stdout)
    return info.get("requested_formats") or [info]


def _hls_pieces(url, a, b, out, session):
    """Write the playlist pieces that overlap [a, b] to out; returns the source time of the first."""
    lines = session.get(url, timeout=30).text.splitlines()
    init, pieces, pos, dur = None, [], 0.0, None
    for line in lines:
        if line.startswith("#EXT-X-MAP:"):
            init = line.split('URI="', 1)[1].rstrip('"')
        elif line.startswith("#EXTINF:"):
            dur = float(line[8:].split(",")[0])
        elif line and not line.startswith("#") and dur is not None:
            if pos + dur > a and pos < b:
                pieces.append((pos, line))
            pos += dur
    if not pieces:
        raise DownloadError("YouTube-download mislukt: dit stuk staat niet in de afspeellijst")

    def get(u):
        r = session.get(u, timeout=60)
        r.raise_for_status()
        return r.content

    urls = ([init] if init else []) + [u for _, u in pieces]
    with ThreadPoolExecutor(HLS_WORKERS) as ex:
        Path(out).write_bytes(b"".join(ex.map(get, urls)))
    return pieces[0][0]


def hls_section(vid, a, b, folder, video=True):
    """Download only [a, b] (a bit more: whole pieces) as HLS pieces into folder.
    Returns (file, t0): file time 0 is source time t0. Raises when the video has no HLS."""
    import requests
    fmt = ("bv*[height<=1080][protocol^=m3u8]+ba[protocol^=m3u8]" if video else "ba[protocol^=m3u8]")
    fmts = _formats(vid, fmt)
    if any(not str(f.get("protocol", "")).startswith("m3u8") for f in fmts):
        raise DownloadError("geen HLS")
    folder = Path(folder)
    with requests.Session() as s:
        got = [(f, folder / f"hls{i}.mp4") for i, f in enumerate(fmts)]
        starts = [_hls_pieces(f["url"], a, b, p, s) for f, p in got]
    out = folder / ("hls.mp4" if video else "hls_audio.mp4")
    cmd = ["ffmpeg", "-y", "-loglevel", "error"]
    for (f, p), t in zip(got, starts):
        cmd += ["-itsoffset", f"{t - starts[0]:.3f}", "-i", str(p)]
    for i in range(len(got)):
        cmd += ["-map", str(i)]
    subprocess.run(cmd + ["-c", "copy", str(out)], check=True, capture_output=True)
    for _, p in got:
        p.unlink(missing_ok=True)
    return out, starts[0]
