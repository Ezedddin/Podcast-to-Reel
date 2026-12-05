"""Test web app for the clip pickers: paste a YouTube link, pick one or more
models, and watch every chosen moment from its start to its end in an embedded
player.

Models (same code as pick_clips.py, via pick_clips.choose):
  local    our own distilled model (models/distill.joblib), no API
  chatgpt  llm_pick.py; free if llm_picks/{id}.json exists, otherwise one API call
  llm      your own fine-tuned LLM: upload its JSON answer ({"moments": [...]})
  ft:NAME  your fine-tuned LLM run locally with MLX (local_llm.py, models/NAME-mlx,
           made by prepare_local_llm.py); the test episodes use the Colab answers

Reels: every moment can be turned into a vertical 1080x1920 Reel with captions
(make_reel.py); the files are served from reels/.

If the episode is in shorts_dataset.csv, the real clips that channels cut from
it are shown too, and every chosen moment that overlaps one is marked.

Only the standard library is used for the server. One job runs at a time
(Whisper / the GPU are not shared).

Usage: python webapp.py [--port 8000]   then open http://localhost:8000
"""
import argparse
import base64
import csv
import hmac
import json
import os
import socket
import re
import subprocess
import threading
import weakref
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import describe
import local_llm
import make_reel
import music_check
import uploader
import pick_clips as pc
import fill_transcripts as ft
import suggest_clips as sc
import whisper_transcripts as wt

wt.RETRY = False  # a bad link must give an error, not a 15-minute wait
VALID_ID = re.compile(r"[A-Za-z0-9_-]{11}")
BAD_LINK = "Geen geldige YouTube-link: plak een link als https://www.youtube.com/watch?v=..."

HERE = Path(__file__).parent
PAGE = HERE / "web" / "index.html"
REELS = HERE / "reels"
JOBS = {}
WORK = threading.Lock()
UPLOAD = threading.Lock()  # one YouTube upload / login at a time


# IPv4 first for everything this process fetches (captions, Coverr, Hugging Face, YouTube upload):
# on networks with broken IPv6 (seen on the Mac mini) connections otherwise hang until a timeout.
# yt-dlp runs as its own process and gets --force-ipv4.
_getaddrinfo = socket.getaddrinfo


def _ipv4_first(host, *args, **kwargs):
    res = _getaddrinfo(host, *args, **kwargs)
    v4 = [r for r in res if r[0] == socket.AF_INET]
    return v4 or res


if os.environ.get("ALLOW_IPV6") != "1":
    socket.getaddrinfo = _ipv4_first

# every child process (yt-dlp, ffmpeg) is tracked, so "clear the queue" can stop a running download
# or encode at once instead of waiting until it finishes by itself
CHILDREN = weakref.WeakSet()


class _TrackedPopen(subprocess.Popen):
    def __init__(self, *a, **k):
        k.setdefault("start_new_session", True)  # own process group: yt-dlp's ffmpeg is stopped along with it
        super().__init__(*a, **k)
        CHILDREN.add(self)


subprocess.Popen = _TrackedPopen  # subprocess.run uses it too


def kill_children():
    n = 0
    for proc in list(CHILDREN):
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, 9)
            except (ProcessLookupError, PermissionError):
                proc.kill()
            n += 1
    return n


def waiting_status(lock):
    """Status for a new job: starting, queued behind a running job, or behind a cancelled one that is
    still finishing a step that cannot be interrupted (e.g. Whisper, the 4B)."""
    if not lock.locked():
        return "starten"
    if any(j["state"] == "running" for j in JOBS.values()):
        return "in de wachtrij"
    return "even wachten: de geannuleerde taak rondt zijn huidige stap af"


class Cancelled(BaseException):
    """Raised inside a job's thread once the job was cancelled (BaseException: not caught as an error)."""


class Job(dict):
    """A job's state. After cancel() every status/result update raises Cancelled, so the job stops at its
    next step (a step that is running, e.g. Whisper or an upload in progress, still finishes first)."""
    def __setitem__(self, k, v):
        if self.get("cancelled") and k in ("status", "state", "result", "reel"):
            raise Cancelled
        super().__setitem__(k, v)

    def cancel(self):
        dict.__setitem__(self, "cancelled", True)
        dict.__setitem__(self, "state", "done")
        dict.__setitem__(self, "status", "geannuleerd")
        self["errors"]["cancel"] = "Geannuleerd: de wachtrij is leeggemaakt"


def start(target, *args):
    def guarded():
        try:
            target(*args)
        except Cancelled:
            pass
    threading.Thread(target=guarded, daemon=True).start()
# fine-tuned models left out of the web app (the "2B" run is really Qwen2.5-1.5B; only the 4B is tested)
HIDDEN_FT = {"qwen3.5-2b", "qwen2.5-1.5b"}


def episodes():
    """Known episodes (free to test: transcript and ChatGPT answer are cached)."""
    out = []
    for r in csv.DictReader(open(HERE / "episodes.csv")):
        vid = r["video_id"]
        if any((d / f"{vid}.json").exists() for d in (HERE / "transcripts", HERE / "transcripts" / "whisper")):
            out.append({"video_id": vid, "title": r["title"] or vid, "channel": r["channel"],
                        "chatgpt_cached": (pc.lp.OUT / f"{vid}.json").exists(),
                        "has_real": vid in real_clips_by_video(),
                        "ft_cached": [m["name"] for m in ft_models() if vid in m["episodes"]]})
    return out


def ft_models():
    """Fine-tuned LLMs: ready to run locally (models/NAME-mlx) and/or with Colab answers for the test episodes."""
    names = set(local_llm.available())
    for root in (HERE / "llm_chunks" / "picks", local_llm.CACHE):
        if root.exists():
            names |= {p.name for p in root.iterdir() if p.is_dir() and any(p.glob("*.json"))}
    out = []
    for n in sorted(names - HIDDEN_FT):
        eps = {f.stem for root in (HERE / "llm_chunks" / "picks", local_llm.CACHE) for f in (root / n).glob("*.json")}
        out.append({"name": n, "ready": n in local_llm.available(), "episodes": sorted(eps)})
    return out


_real = {}


def real_clips_by_video():
    if not _real:
        for r in csv.DictReader(open(HERE / "shorts_dataset.csv")):
            if r["pure_clip"] == "yes" and r["start_sec"]:
                _real.setdefault(r["source_video_id"], []).append(
                    {"start_sec": float(r["start_sec"]), "end_sec": float(r["end_sec"]),
                     "title": r["title"], "short_id": r["short_id"], "views": r["views"]})
    return _real


def run(job_id, vid, modes, top, picks, avoid_music=False):
    job = JOBS[job_id]
    with WORK:
        try:
            if not any((d / f"{vid}.json").exists() for d in (sc.HERE / "transcripts", wt.CACHE)):
                # new video: YouTube's own captions first (seconds); YouTube blocks an IP after many
                # caption requests, but in the web app that is one video now and then
                job["status"] = "ondertitels ophalen bij YouTube"
                try:
                    ft.get_transcript(vid)  # cached in transcripts/, which sc.transcript reads first
                except Exception:
                    traceback.print_exc()
            if not any((d / f"{vid}.json").exists() for d in (sc.HERE / "transcripts", wt.CACHE)):
                job["status"] = ("geen YouTube-ondertitels: audio downloaden en uitschrijven met Whisper "
                                 "(duurt ongeveer 5 min per uur video)")
            else:
                job["status"] = "transcript laden"
            if not sc.transcript(vid):
                raise ValueError("leeg")
        except Exception as e:
            traceback.print_exc()
            job["errors"]["transcript"] = (
                "Video niet gevonden: de link klopt niet, of de video is verwijderd, privé of met leeftijdsgrens"
                if isinstance(e, wt.Unavailable) else
                "Geen gesproken tekst gevonden in deze video" if isinstance(e, ValueError) else
                f"Kon het transcript niet maken ({type(e).__name__}: {str(e)[:200]})")
            job["state"], job["status"] = "done", "mislukt"
            return
        want = top * 2 + 4 if avoid_music else top  # spare candidates for the ones with music
        for mode in modes:
            try:
                job["status"] = f"{mode}: wachten"
                status = lambda s, m=mode: job.__setitem__("status", f"{m.removeprefix('ft:')}: {s}")
                if mode.startswith("ft:"):
                    name = mode[3:]
                    if not local_llm.cached(vid, name) and name not in local_llm.available():
                        raise RuntimeError(f"{name} is nog niet omgezet voor de Mac (prepare_local_llm.py); "
                                           "alleen de testafleveringen werken nu")
                    try:
                        data = local_llm.pick(vid, name, status=status)
                    finally:
                        local_llm.unload()  # do not keep ~2.4 GB while the server waits
                    res = pc.choose(vid, "llm", want, data, status=status)
                    res["mode"] = mode
                else:
                    res = pc.choose(vid, mode, want, picks if mode == "llm" else None, status=status)
                # no music in the moments (transcript markers + listening to the audio), keep the best `top`
                if avoid_music:
                    res["rows"], dropped = music_check.check_rows(vid, res["rows"], sc.transcript(vid), top, status)
                    res["music_dropped"] = [{"start": r["start"], "end": r["end"], "why": w} for r, w in dropped]
                else:
                    res["rows"] = res["rows"][:top]
                if mode == "local":  # our ranker only scores: the 4B writes title + description
                    describe.label_rows(vid, res["rows"], status=status)
                real = real_clips_by_video().get(vid, [])
                for r in res["rows"]:
                    r["hits_real"] = any(x["start_sec"] < r["end_sec"] and x["end_sec"] > r["start_sec"] for x in real)
                res["real"] = real
                job["results"][mode] = res
            except Exception as e:  # report per model, keep going with the others
                traceback.print_exc()
                job["errors"][mode] = f"{type(e).__name__}: {e}"
        job["state"] = "done"
        job["status"] = "klaar"


def run_reel(job_id, body):
    job = JOBS[job_id]
    with WORK:
        try:
            job["reel"] = make_reel.make(body["video_id"], float(body["start_sec"]), float(body["end_sec"]),
                                         str(body.get("title", ""))[:120],
                                         status=lambda s: job.__setitem__("status", s),
                                         avoid_music=body.get("avoid_music") is True)
        except Exception as e:
            traceback.print_exc()
            job["errors"]["reel"] = f"{type(e).__name__}: {e}"
        job["state"] = "done"
        job["status"] = "klaar"


def reels():
    """All made reels, newest first, with their post status."""
    out = []
    for mp4 in sorted(REELS.glob("*.mp4"), key=lambda p: -p.stat().st_mtime):
        info = uploader.reel_info(mp4)
        out.append({"file": mp4.name, "url": f"/reels/{mp4.name}", "title": info.get("title", ""),
                    "video_id": info.get("video_id"), "start_sec": info.get("start_sec"),
                    "end_sec": info.get("end_sec"), "youtube": info.get("youtube", []),
                    "has_texts": uploader.post_path(mp4).exists(),
                    "exported": (uploader.EXPORTS / mp4.stem).exists()})
    return out


def reel_file(name):
    p = REELS / Path(str(name)).name
    if p.suffix != ".mp4" or not p.exists():
        raise ValueError(f"reel {name} niet gevonden")
    return p


def run_post(job_id, kind, body):
    """Post jobs: write texts (LLM), upload / schedule on YouTube, plan a day, export."""
    job = JOBS[job_id]
    st = lambda s: job.__setitem__("status", s)
    # only writing texts needs the model (GPU); uploads and exports must not block picking / reels
    lock = WORK if kind == "texts" else (UPLOAD if kind in ("youtube", "plan") else threading.Lock())
    if kind == "export" and not uploader.post_path(reel_file(body["file"])).exists():
        lock = WORK  # export has to write the texts first (model)
    with lock:
        try:
            if kind == "texts":
                job["result"] = uploader.texts(reel_file(body["file"]), refresh=bool(body.get("refresh")), status=st)
            elif kind == "youtube":
                job["result"] = uploader.upload(reel_file(body["file"]), body.get("at") or None, status=st)
            elif kind == "plan":
                job["result"] = uploader.plan_day([reel_file(f) for f in body["files"]], body["day"],
                                                  body.get("slots") or None, status=st)
            elif kind == "export":
                job["result"] = uploader.export(reel_file(body["file"]), status=st)
        except Exception as e:
            traceback.print_exc()
            job["errors"]["post"] = f"{type(e).__name__}: {e}"
        job["state"], job["status"] = "done", "klaar"


CHUNK = 2 * 1024 * 1024  # bytes per video range response
PASSWORD = None  # set in main(); when set, every request needs it (HTTP Basic auth)


class Handler(BaseHTTPRequestHandler):
    def _authorized(self):
        if not PASSWORD:
            return True
        h = self.headers.get("Authorization", "")
        if h.startswith("Basic "):
            try:
                _, _, pw = base64.b64decode(h[6:]).decode().partition(":")
                if hmac.compare_digest(pw.encode(), PASSWORD.encode()):
                    return True
            except Exception:
                pass
        self.send_response(401)
        self.send_header("WWW-Authenticate", 'Basic realm="pc-to-reel"')
        self.send_header("Content-Length", "0")
        self.end_headers()
        return False

    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if not self._authorized():
            return
        if self.path in ("/", "/index.html"):
            return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        if self.path == "/api/episodes":
            return self._send(200, episodes())
        if self.path == "/api/models":
            return self._send(200, ft_models())
        if self.path == "/api/queue":
            return self._send(200, {"running": sum(j["state"] == "running" for j in JOBS.values())})
        if self.path == "/api/reels":
            return self._send(200, reels())
        if self.path == "/api/youtube":
            return self._send(200, {**uploader.youtube_ready(), "slots": uploader.DEFAULT_SLOTS})
        if self.path.startswith("/reels/"):
            return self._file(REELS / Path(self.path.split("?")[0]).name)
        if self.path.startswith("/api/job/"):
            job = JOBS.get(self.path.rsplit("/", 1)[-1])
            return self._send(200, job) if job else self._send(404, {"error": "unknown job"})
        self._send(404, {"error": "not found"})

    def _file(self, path):
        """Serve a reel (mp4) with Range support, so the browser can seek. Open-ended ranges get at most
        CHUNK bytes (the player asks for the rest itself); a player that drops the connection (seeking,
        switching video) is normal and not logged as an error."""
        if path.suffix != ".mp4" or not path.exists():
            return self._send(404, {"error": "not found"})
        size = path.stat().st_size
        a, b = 0, size - 1
        rng = self.headers.get("Range", "")
        if rng.startswith("bytes="):
            x, _, y = rng[6:].partition("-")
            a = int(x) if x else max(0, size - int(y))
            b = int(y) if x and y else min(size - 1, a + CHUNK - 1)
        b = min(b, size - 1)
        try:
            with open(path, "rb") as f:
                f.seek(a)
                data = f.read(b - a + 1)
            self.send_response(206 if rng else 200)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(len(data)))
            if rng:
                self.send_header("Content-Range", f"bytes {a}-{b}/{size}")
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_POST(self):
        if not self._authorized():
            return
        if self.path == "/api/cancel":
            jobs = [j for j in JOBS.values() if j["state"] == "running"]
            for j in jobs:
                j.cancel()
            killed = kill_children() if jobs else 0  # stop running downloads / ffmpeg right away
            return self._send(200, {"cancelled": len(jobs), "stopped_processes": killed})
        if self.path.startswith("/api/post/"):
            kind = self.path.rsplit("/", 1)[-1]
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                if kind == "save":
                    return self._send(200, uploader.save_texts(reel_file(body["file"]), body["texts"]))
                if kind not in ("texts", "youtube", "plan", "export"):
                    return self._send(404, {"error": "not found"})
                for f in body.get("files", [body.get("file")]):
                    reel_file(f)
            except (KeyError, ValueError, TypeError, json.JSONDecodeError) as e:
                return self._send(400, {"error": f"Ongeldige aanvraag: {e}"})
            job_id = uuid.uuid4().hex[:12]
            if kind in ("youtube", "plan") and any(j.get("kind") in ("youtube", "plan") and j["state"] == "running"
                                                   for j in JOBS.values()):
                return self._send(409, {"error": "Er loopt al een YouTube-upload of inlog; wacht tot die klaar is."})
            busy = WORK.locked() if kind == "texts" else UPLOAD.locked() if kind in ("youtube", "plan") else False
            JOBS[job_id] = Job({"id": job_id, "kind": kind, "state": "running",
                            "status": waiting_status(WORK if kind == "texts" else UPLOAD) if busy else "starten", "errors": {}})
            start(run_post, job_id, kind, body)
            return self._send(200, {"job": job_id})
        if self.path == "/api/reel":
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                body["video_id"] = pc.video_id(body["video_id"])
                if not VALID_ID.fullmatch(body["video_id"]):
                    return self._send(400, {"error": BAD_LINK})
                float(body["start_sec"]), float(body["end_sec"])
            except (KeyError, ValueError, TypeError, json.JSONDecodeError) as e:
                return self._send(400, {"error": f"Ongeldige aanvraag: {e}"})
            job_id = uuid.uuid4().hex[:12]
            JOBS[job_id] = Job({"id": job_id, "kind": "reel", "state": "running",
                            "status": waiting_status(WORK), "errors": {}})
            start(run_reel, job_id, body)
            return self._send(200, {"job": job_id})
        if self.path != "/api/pick":
            return self._send(404, {"error": "not found"})
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            vid = pc.video_id(body["video"].strip())
            if not VALID_ID.fullmatch(vid):
                return self._send(400, {"error": BAD_LINK})
            ft = {f"ft:{m['name']}" for m in ft_models()}
            modes = [m for m in body.get("modes", []) if m in ("local", "chatgpt", "llm") or m in ft]
            picks = body.get("picks")
            if "llm" in modes and not (isinstance(picks, dict) and picks.get("moments")):
                return self._send(400, {"error": 'Eigen LLM: upload een JSON-bestand met {"moments": [...]}'})
            if not modes:
                return self._send(400, {"error": "Kies minstens één model"})
            top = max(1, min(int(body.get("top", 10)), 30))
        except (KeyError, ValueError, json.JSONDecodeError) as e:
            return self._send(400, {"error": f"Ongeldige aanvraag: {e}"})
        job_id = uuid.uuid4().hex[:12]
        JOBS[job_id] = Job({"id": job_id, "video_id": vid, "modes": modes, "state": "running",
                        "status": waiting_status(WORK), "results": {}, "errors": {}})
        start(run, job_id, vid, modes, top, picks, body.get("avoid_music") is True)
        self._send(200, {"job": job_id, "video_id": vid})

    def log_message(self, fmt, *args):  # keep the console quiet except for errors
        if not self.path.startswith(("/api/job/", "/api/queue")):
            super().log_message(fmt, *args)


class Server(ThreadingHTTPServer):
    def server_bind(self):
        # HTTPServer.server_bind looks up the host name (socket.getfqdn), which can hang
        # for minutes on macOS; we only serve localhost, so skip it
        import socketserver
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = "localhost", self.server_address[1]


def app_password():
    """APP_PASSWORD from the environment or .env (needed when the app is reachable from the network)."""
    pw = os.environ.get("APP_PASSWORD")
    if not pw and (HERE / ".env").exists():
        for line in (HERE / ".env").read_text().splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "APP_PASSWORD":
                pw = value.strip().strip('"').strip("'")
    return pw or None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1",
                    help="0.0.0.0 = reachable from other devices in your network (needs APP_PASSWORD in .env)")
    args = ap.parse_args()
    global PASSWORD
    PASSWORD = app_password()
    if args.host not in ("127.0.0.1", "localhost") and not PASSWORD:
        raise SystemExit("Zet APP_PASSWORD=... in .env: zonder wachtwoord kan iedereen in je netwerk posten "
                         "op je YouTube-kanaal.")
    srv = Server((args.host, args.port), Handler)
    where = "localhost" if args.host in ("127.0.0.1", "localhost") else f"{socket.gethostname()} (of het IP-adres)"
    print(f"open http://{where}:{args.port}" + ("  (login: gebruiker mag alles zijn, wachtwoord = APP_PASSWORD)"
                                               if PASSWORD else ""), flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
