"""Download each source episode once (360p + audio), then cut segments locally.

Cutting a section straight from YouTube (yt-dlp --download-sections) streams
through ffmpeg and gets throttled to a crawl or hangs; a normal full download
takes ~30 s per episode. Files are kept in source_videos/{id}.mp4 (~100-400 MB
each; delete the folder to free space, it is rebuilt on demand).
"""
import subprocess
import sys
from pathlib import Path

DIR = Path(__file__).parent / "source_videos"


def source_file(vid):
    hit = next(DIR.glob(f"{vid}.*"), None) if DIR.exists() else None
    if hit and not hit.name.endswith(".part"):
        return hit
    DIR.mkdir(exist_ok=True)
    subprocess.run([sys.executable, "-m", "yt_dlp", "-q", "--no-warnings",
                    "-f", "bv*[height<=480]+ba/b", "-S", "res:360,ext:mp4", "--merge-output-format", "mp4",
                    "-o", str(DIR / "%(id)s.%(ext)s"), f"https://www.youtube.com/watch?v={vid}"],
                   check=True, capture_output=True, timeout=1800)
    return next(p for p in DIR.glob(f"{vid}.*") if not p.name.endswith(".part"))


def cut(vid, start, end, out_path):
    """Write seconds start..end of source vid to out_path (mp4, re-encoded so the cut is exact)."""
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", str(start), "-i", str(source_file(vid)),
                    "-t", str(float(end) - float(start)), "-c:v", "libx264", "-preset", "veryfast",
                    "-c:a", "aac", str(out_path)], check=True, capture_output=True, timeout=600)
    return Path(out_path)
