"""One place for how yt-dlp is called by the web app.

  - IPv4 only: on networks with broken IPv6 (seen on the Mac mini) downloads otherwise hang
  - a JavaScript runtime for YouTube's signature challenges (yt-dlp needs one since late 2025):
    deno if installed (yt-dlp's default), else node; the solver scripts come from the
    yt-dlp-ejs package (pip install "yt-dlp[default]")
  - errors show yt-dlp's own message instead of only "exit status 1"
"""
import shutil
import subprocess
import sys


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
