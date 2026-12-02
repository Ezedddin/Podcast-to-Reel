"""Part 3: post the reels.

  texts()      platform-specific title, description/caption and hashtags for YouTube Shorts,
               TikTok and Instagram Reels, written by the local LLM from what is said in the reel
               (saved in reels/{name}.post.json; you can edit them in the web app)
  upload()     uploads to YouTube through the official YouTube Data API v3. With publish_at the
               video is uploaded as private with a publish time: YouTube itself makes it public
               at that moment, so your computer can be off.
  plan_day()   spreads several reels over one day (time slots) and schedules them that way
  export()     TikTok and Instagram have no open upload API for personal accounts: the reel is
               exported ready to post (exports/{name}/ with the mp4 and a caption .txt per platform)

YouTube needs a one-time setup (see YOUTUBE_SETUP.md): client_secret.json in this folder; the
first upload opens a browser where you log in with your Google account; the token is stored in
youtube_token.json (keep both private). The API allows ~6 uploads per day by default (each upload
costs 1600 of the 10,000 daily quota units).

Usage: python uploader.py REEL.mp4 [--at "2026-12-03 18:00"]   (uploads; asks nothing else)
"""
import argparse
import datetime as dt
import json
import re
import shutil
from pathlib import Path

HERE = Path(__file__).parent
REELS = HERE / "reels"
EXPORTS = HERE / "exports"
CLIENT_SECRET = HERE / "client_secret.json"
TOKEN = HERE / "youtube_token.json"
SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]
DEFAULT_SLOTS = ["09:00", "12:00", "15:00", "18:00", "21:00"]
LOGIN_TIMEOUT = 180  # seconds to finish the Google login in the browser

TEXTS_PROMPT = """You write the post texts for one short vertical video cut from a podcast.
You get its on-screen title and what is said. Write texts that fit each platform, in the language of the clip.
Answer only with JSON, exactly these keys:
{"youtube_title": "<max 90 characters, hook-style, ends with #Shorts>",
 "youtube_description": "<2-3 sentences that make people watch + a line with 3-5 hashtags>",
 "youtube_tags": ["<5-10 search tags, no #>"],
 "tiktok_caption": "<1-2 short punchy lines + 4-6 hashtags, max 300 characters>",
 "instagram_caption": "<a hook line, 1-2 sentences of context, a question to drive comments, then 5-8 hashtags>"}
Stay true to what is said: no claims the clip does not make."""


def reel_info(mp4):
    mp4 = Path(mp4)
    meta = mp4.with_suffix(".json")
    return json.loads(meta.read_text()) if meta.exists() else {}


def post_path(mp4):
    return Path(mp4).with_suffix(".post.json")


def _fallback(info):
    title = (info.get("title") or "Podcast moment").replace("*", "")
    words = [w.strip(".,!?\"'").lower() for w in (info.get("text") or "").split()]
    common = [w for w in dict.fromkeys(w for w in words if len(w) > 5)][:5]
    tags = " ".join("#" + w for w in common + ["podcast", "shorts"])
    first = " ".join((info.get("text") or "").split()[:30])
    return {"youtube_title": f"{title[:85]} #Shorts", "youtube_description": f"{first}...\n\n{tags}",
            "youtube_tags": common + ["podcast"], "tiktok_caption": f"{title} {tags}",
            "instagram_caption": f"{title}\n\n{first}...\n\nWhat do you think?\n\n{tags}"}


def _fields(raw):
    """Each key's first value from the model's JSON-like answer (small models sometimes repeat keys
    or stop before the closing brace, so json.loads is too strict)."""
    out = {}
    for k in ("youtube_title", "youtube_description", "tiktok_caption", "instagram_caption"):
        m = re.search(r'"%s"\s*:\s*"((?:[^"\\]|\\.)*)"' % k, raw, re.S)
        if m:
            out[k] = json.loads(f'"{m.group(1)}"')
    m = re.search(r'"youtube_tags"\s*:\s*\[(.*?)\]', raw, re.S)
    if m:
        out["youtube_tags"] = re.findall(r'"((?:[^"\\]|\\.)*)"', m.group(1))
    return out


def texts(mp4, refresh=False, status=print):
    """Post texts for the reel (cached in .post.json)."""
    p = post_path(mp4)
    if p.exists() and not refresh:
        return json.loads(p.read_text())
    info = reel_info(mp4)
    status("posttekst schrijven")
    out = None
    try:
        import local_llm
        import make_reel
        raw = make_reel.ask_local(TEXTS_PROMPT, f"On-screen title: {info.get('title', '')}\n\n"
                                                f"What is said:\n{(info.get('text') or '')[:5000]}", 600)
        out = _fields(raw)
    except Exception as e:
        print(f"post texts via LLM failed: {type(e).__name__}: {e}")
    finally:
        try:
            local_llm.unload()
        except Exception:
            pass
    base = _fallback(info)
    if isinstance(out, dict):
        base.update({k: v for k, v in out.items() if k in base and v})
    base["youtube_title"] = str(base["youtube_title"])[:100]
    if info.get("broll"):  # Coverr asks to credit where the stock videos come from
        credit = "B-roll: Coverr (coverr.co)"
        for k in ("youtube_description", "instagram_caption"):
            if credit not in base[k]:
                base[k] = f"{base[k]}\n\n{credit}"
    if isinstance(base["youtube_tags"], str):
        base["youtube_tags"] = [t.strip("# ") for t in base["youtube_tags"].split(",")]
    p.write_text(json.dumps(base, indent=1, ensure_ascii=False))
    return base


def save_texts(mp4, data):
    old = texts(mp4)
    old.update({k: data[k] for k in old if k in data})
    post_path(mp4).write_text(json.dumps(old, indent=1, ensure_ascii=False))
    return old


# ---------------------------------------------------------------- YouTube

def youtube_ready():
    return {"client_secret": CLIENT_SECRET.exists(), "logged_in": TOKEN.exists()}


def _youtube():
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from googleapiclient.discovery import build
    if not CLIENT_SECRET.exists():
        raise RuntimeError("client_secret.json ontbreekt: zie YOUTUBE_SETUP.md")
    creds = Credentials.from_authorized_user_file(str(TOKEN), SCOPES) if TOKEN.exists() else None
    if creds and creds.expired and creds.refresh_token:
        creds.refresh(Request())
    elif not creds or not creds.valid:
        # opens the browser once: you log in with your Google account and allow the upload
        try:
            creds = InstalledAppFlow.from_client_secrets_file(str(CLIENT_SECRET), SCOPES).run_local_server(
                port=0, timeout_seconds=LOGIN_TIMEOUT)
        except Exception as e:
            raise RuntimeError(f"inloggen bij Google niet afgerond binnen {LOGIN_TIMEOUT // 60} minuten of "
                               "geweigerd (403 access_denied: staat je Gmail-adres bij Test users?)") from e
        if creds is None:
            raise RuntimeError("inloggen bij Google niet afgerond")
    TOKEN.write_text(creds.to_json())
    return build("youtube", "v3", credentials=creds)


def _utc(local_str):
    """'2026-12-03 18:00' in this computer's time zone -> RFC 3339 UTC."""
    t = dt.datetime.strptime(local_str.strip().replace("T", " ")[:16], "%Y-%m-%d %H:%M").astimezone()
    if t < dt.datetime.now().astimezone() + dt.timedelta(minutes=15):
        raise ValueError(f"{local_str} ligt te dicht bij nu of in het verleden (minstens 15 min vooruit)")
    return t.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")


def upload(mp4, publish_at=None, privacy="public", status=print):
    """Upload to YouTube. publish_at ('YYYY-MM-DD HH:MM', local time): scheduled, YouTube publishes it.
    Returns {"id", "url", "publish_at"} and stores it in the reel's .json."""
    from googleapiclient.http import MediaFileUpload
    mp4 = Path(mp4)
    t = texts(mp4, status=status)
    st = {"privacyStatus": privacy, "selfDeclaredMadeForKids": False}
    when = None
    if publish_at:
        when = _utc(publish_at)
        st = {"privacyStatus": "private", "publishAt": when, "selfDeclaredMadeForKids": False}
    body = {"snippet": {"title": t["youtube_title"], "description": t["youtube_description"],
                        "tags": [str(x)[:30] for x in t["youtube_tags"]][:15], "categoryId": "22"},
            "status": st}
    status("uploaden naar YouTube")
    yt = _youtube()
    req = yt.videos().insert(part="snippet,status", body=body,
                             media_body=MediaFileUpload(str(mp4), mimetype="video/mp4", resumable=True,
                                                        chunksize=8 * 1024 * 1024))
    resp = None
    while resp is None:
        prog, resp = req.next_chunk()
        if prog:
            status(f"uploaden naar YouTube: {int(prog.progress() * 100)}%")
    res = {"id": resp["id"], "url": f"https://youtube.com/shorts/{resp['id']}", "publish_at": publish_at,
           "privacy": st["privacyStatus"], "uploaded": dt.datetime.now().isoformat(timespec="seconds")}
    meta = mp4.with_suffix(".json")
    if meta.exists():
        info = json.loads(meta.read_text())
        info.setdefault("youtube", []).append(res)
        meta.write_text(json.dumps(info, indent=1, ensure_ascii=False))
    return res


def plan_day(mp4s, day, slots=None, status=print):
    """Schedule reels over one day: the i-th reel at the i-th time slot (local time)."""
    slots = slots or DEFAULT_SLOTS
    if len(mp4s) > len(slots):
        raise ValueError(f"{len(mp4s)} reels maar {len(slots)} tijdstippen")
    out = []
    for i, (mp4, slot) in enumerate(zip(mp4s, slots), 1):
        status(f"reel {i} van {len(mp4s)} inplannen om {slot}")
        out.append({"file": Path(mp4).name, **upload(mp4, f"{day} {slot}", status=status)})
    return out


# ---------------------------------------------------------------- TikTok / Reels

def export(mp4, status=print):
    """exports/{name}/: video + caption per platform, ready to post from your phone or the web."""
    mp4 = Path(mp4)
    t = texts(mp4, status=status)
    d = EXPORTS / mp4.stem
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy2(mp4, d / mp4.name)
    (d / "tiktok.txt").write_text(t["tiktok_caption"] + "\n", encoding="utf-8")
    (d / "instagram.txt").write_text(t["instagram_caption"] + "\n", encoding="utf-8")
    (d / "youtube.txt").write_text(f"{t['youtube_title']}\n\n{t['youtube_description']}\n\n"
                                   f"tags: {', '.join(t['youtube_tags'])}\n", encoding="utf-8")
    return {"folder": str(d.relative_to(HERE)), "files": sorted(p.name for p in d.iterdir())}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("reel")
    ap.add_argument("--at", help="publish time, local: 'YYYY-MM-DD HH:MM'")
    a = ap.parse_args()
    print(upload(a.reel, a.at))
