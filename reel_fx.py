"""The editing effects of make_reel.py: virtual camera with face tracking, fake multicam,
punch zooms on emphasis words, b-roll from Coverr, retention bar.

Everything works on the cut clip (16:9, 1080p) and the Whisper words of it:
  analyse()   camera cuts (colour histogram jumps) and faces, 4 samples per second
  camera()    per frame: layout ("crop" = 9:16 window on the speaker, "fit" = whole frame over
              a blurred copy), window centre and zoom. The window follows the face smoothly
              (it only moves when the face leaves a dead zone, then eases towards it).
              Fake multicam: inside a long shot the camera cuts between a wide and a tight
              framing at sentence ends, like an edit between two cameras.
  emphasis()  the words said with the most energy (loudness against the clip's median,
              longer content words, numbers), at most one every few seconds -> punch zoom
  broll()     2-3 search terms from the local LLM, stock videos from Coverr (key: COVERR_API_KEY
              in .env; demo key = 50 requests/hour), shown ~2.6 s as a split screen: the video slides
              in as a panel on top, the speaker stays visible below
  render()    all of it frame by frame (OpenCV) into a silent 1080x1920 video
"""
import json
import os
import re
import subprocess
import urllib.parse
import urllib.request
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).parent
W, H = 1080, 1920
SHOT_CUT = 0.45          # histogram distance that counts as a camera cut
DEAD_ZONE = 0.06         # face may move this share of the window width before the camera follows
FOLLOW = 0.10            # share of the remaining distance the camera moves per frame
TIGHT = 1.30             # zoom of the "second camera"
MIN_ANGLE = 2.2          # seconds: shortest stretch on one camera angle
PUNCH = 0.13             # punch zoom: +13 %
BROLL_SECONDS = 2.6
BROLL_MIN_START = 5.5   # after the title card
PANEL_H = 900           # b-roll panel height (top part of the split screen)
SLIDE = 7               # frames the panel takes to slide in / out
BAR = 12                 # retention bar height (px)
BAR_COLOUR = (0, 229, 255)   # BGR, same yellow as the active caption word
STOP = set("""a an the and or but so of to in on at for with from by as is are was were be been am do does did
have has had i you he she it we they me him her us them my your his its our their this that these those there
here what which who whom whose when where why how not no yes just very really like know think mean yeah okay oh
uh um gonna wanna got get go going would could should will can may might must about into than then also""".split())
_face = None


def faces(frame):
    global _face
    if _face is None:
        _face = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    g = cv2.cvtColor(cv2.resize(frame, (640, int(640 * frame.shape[0] / frame.shape[1]))), cv2.COLOR_BGR2GRAY)
    f = _face.detectMultiScale(g, 1.15, 6, minSize=(36, 36))
    s = frame.shape[1] / 640
    return [(x * s, y * s, w * s, h * s) for x, y, w, h in f]


def analyse(clip, status=print):
    status("camerashots en gezichten volgen")
    cap = cv2.VideoCapture(str(clip))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fw, fh = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    step = max(1, int(round(fps / 4)))
    cuts, prev, samples, i = [0], None, [], 0
    while True:  # sequential read (seeking every sample is slow and inexact)
        ok, fr = cap.read()
        if not ok:
            break
        if i % step == 0:
            hist = cv2.calcHist([cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)], [0, 1], None, [32, 32], [0, 180, 0, 256])
            cv2.normalize(hist, hist)
            if prev is not None and cv2.compareHist(prev, hist, cv2.HISTCMP_BHATTACHARYYA) > SHOT_CUT:
                cuts.append(i)
            prev = hist
            f = faces(fr)
            if f:  # keep the faces that matter: not much smaller than the biggest
                big = max(w for _, _, w, _ in f)
                f = [x for x in f if x[2] > 0.5 * big]
            samples.append((i, f))
        i += 1
    cap.release()
    n = i
    cuts.append(n)
    return {"fps": fps, "n": n, "fw": fw, "fh": fh, "cuts": sorted(set(cuts)), "samples": samples}


def _sentence_ends(words, fps):
    """Frames where a sentence or a clear pause ends: candidate moments for a camera cut."""
    out = []
    for w, nxt in zip(words, words[1:]):
        if w["word"].strip()[-1:] in ".?!," or nxt["start"] - w["end"] > 0.45:
            out.append(int(round((w["end"] + nxt["start"]) / 2 * fps)))
    return out


def camera(an, words):
    """Per frame: (layout, centre x, centre y, zoom)."""
    fps, n, fw, fh = an["fps"], an["n"], an["fw"], an["fh"]
    crop_w = fh * W / H
    ends = _sentence_ends(words, fps)
    plan = [None] * n
    for a, b in zip(an["cuts"], an["cuts"][1:]):
        fs = [(i, f) for i, f in an["samples"] if a <= i < b]
        with_face = [(i, f) for i, f in fs if f]
        spread = [max(x + w for x, _, w, _ in f) - min(x for x, _, _, _ in f) for _, f in with_face]
        has_face = len(with_face) >= max(1, len(fs) // 3)
        layout = "crop" if has_face and np.median(spread) < 0.8 * crop_w else "fit"
        # the face to follow: centre of all big faces (crop) or of the biggest one (tight angle of a wide shot)
        if with_face:
            if layout == "crop":
                xs = [np.mean([x + w / 2 for x, _, w, _ in f]) for _, f in with_face]
                ys = [np.mean([y + h / 2 for _, y, _, h in f]) for _, f in with_face]
            else:
                big = [max(f, key=lambda r: r[2]) for _, f in with_face]
                xs, ys = [x + w / 2 for x, _, w, _ in big], [y + h / 2 for _, y, _, h in big]
            idx = [i for i, _ in with_face]
            tx = np.interp(np.arange(a, b), idx, xs)
            ty = np.interp(np.arange(a, b), idx, ys)
        else:
            tx, ty = np.full(b - a, fw / 2), np.full(b - a, fh / 2)
        # fake multicam: wide / tight, switching at sentence ends, at least MIN_ANGLE seconds per angle
        angles, last, tight = [], a, False
        for e in [e for e in ends if a < e < b] + [b]:
            if e - last >= MIN_ANGLE * fps and b - e >= MIN_ANGLE * fps * 0.7 or e == b:
                angles.append((last, e, tight))
                last, tight = e, not tight
        if not with_face:
            angles = [(a, b, False)]
        # smooth follow inside each angle: dead zone + easing (a camera operator, not a jitter)
        cx = cy = None
        for s0, s1, tight in angles:
            for f in range(s0, s1):
                x, y = tx[f - a], ty[f - a]
                if cx is None or f == s0:  # a cut: the new angle starts framed on the face
                    cx, cy = x, y
                else:
                    if abs(x - cx) > DEAD_ZONE * crop_w:
                        cx += (x - cx - np.sign(x - cx) * DEAD_ZONE * crop_w) * FOLLOW
                    cy += (y - cy) * FOLLOW * 0.5
                if layout == "crop":
                    plan[f] = ("crop", cx, cy, TIGHT if tight else 1.0)
                else:  # wide shot: "fit" view, the tight angle is a 9:16 crop on the biggest face
                    plan[f] = ("crop", cx, cy, 1.0) if tight else ("fit", None, None, 1.0)
    for f in range(n):  # safety: frames without a plan (should not happen)
        plan[f] = plan[f] or ("fit", None, None, 1.0)
    return plan


def _loudness(clip):
    """RMS per 10 ms of the clip's audio."""
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(clip), "-ac", "1", "-ar", "16000",
                          "-f", "s16le", "-"], capture_output=True, check=True).stdout
    x = np.frombuffer(raw, np.int16).astype(np.float32)
    x = x[: len(x) // 160 * 160].reshape(-1, 160)
    return np.sqrt((x ** 2).mean(1)) + 1e-3


def emphasis(clip, words, dur, every=4.5):
    """Words to punch in on: said loudest relative to the clip, content words, numbers."""
    if not words:
        return []
    rms = _loudness(clip)
    med = np.median(rms[rms > np.percentile(rms, 20)])
    scored = []
    for w in words:
        t = re.sub(r"[^\w']", "", w["word"].lower())
        if len(t) < 3 or t in STOP or w["start"] < 0.8 or w["end"] > dur - 0.5:
            continue
        a, b = int(w["start"] * 100), max(int(w["start"] * 100) + 1, int(w["end"] * 100))
        s = float(rms[a:b].max() / med) if a < len(rms) else 0
        s += 0.4 * any(c.isdigit() for c in t) + 0.15 * (len(t) >= 6) + 0.3 * (w["word"].strip()[-1:] in "!?")
        scored.append((s, w))
    chosen = []
    for s, w in sorted(scored, key=lambda x: -x[0]):
        if len(chosen) >= max(1, int(dur / every)):
            break
        if all(abs(w["start"] - c["start"]) > every * 0.7 for c in chosen):
            chosen.append(w)
    return sorted(chosen, key=lambda w: w["start"])


def punch_curve(chosen, n, fps):
    """Zoom factor per frame: quick push in on the word, hold, ease out."""
    z = np.ones(n)
    t = np.arange(n) / fps
    for w in chosen:
        a, b = w["start"] - 0.04, max(w["end"], w["start"] + 0.3) + 0.15
        up = np.clip((t - a) / 0.09, 0, 1)
        down = np.clip(1 - (t - b) / 0.35, 0, 1)
        p = np.where(t < b, up, down)
        p = p * p * (3 - 2 * p)  # smoothstep
        z = np.maximum(z, 1 + PUNCH * p)
    return z


# ---------------------------------------------------------------- b-roll

BROLL_PROMPT = """You pick b-roll for a vertical Short cut from a podcast: short stock videos shown over the speaker.
Choose 2 or 3 moments where a concrete, filmable image fits what is said (an object, place, action or scene;
not abstract ideas, not the speaker). Answer only with JSON, no other text:
[{"word": "<one exact word from the clip where the b-roll starts>", "query": "<2-4 word English stock video search>"}]"""


def broll_plan(words, ask, dur):
    """[(start_sec, query)] from the LLM (ask(system, user) -> text), matched to word times."""
    text = " ".join(w["word"].strip() for w in words)
    out = ask(BROLL_PROMPT, f"What is said in the clip:\n{text[:6000]}")
    items = []
    for m in re.finditer(r'\{[^{}]*\}', out):  # each {"word", "query"} on its own: tolerant of a broken list
        try:
            items.append(json.loads(m.group(0)))
        except json.JSONDecodeError:
            pass
    norm = lambda s: re.sub(r"[^\w']", "", s.lower())
    plan = []
    for it in items[:3]:
        if not isinstance(it, dict) or not it.get("query") or not it.get("word"):
            continue
        hit = next((w for w in words if norm(w["word"]) == norm(str(it["word"]))
                    and BROLL_MIN_START <= w["start"] <= dur - BROLL_SECONDS - 0.5
                    and all(abs(w["start"] - p) > BROLL_SECONDS + 1.5 for p, _ in plan)), None)
        if hit:
            plan.append((float(hit["start"]), str(it["query"])[:60]))
    return sorted(plan)


def broll_queries(query):
    """The query, then shorter ones (stock libraries match short terms best): 'free palestine protest sign'
    -> 'protest sign'. At most 2 searches per b-roll, so the demo key's 50 requests/hour go far."""
    w = query.split()
    out = [query] + ([" ".join(w[-2:])] if len(w) > 2 else [w[-1]] if len(w) == 2 else [])
    return list(dict.fromkeys(out))


def coverr_key():
    key = os.environ.get("COVERR_API_KEY")
    if not key and (HERE / ".env").exists():
        for line in (HERE / ".env").read_text().splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "COVERR_API_KEY":
                key = value.strip().strip('"').strip("'")
    return key


def coverr_video(query, folder, key):
    """Download the best free stock video from Coverr for the query; None if nothing fits.
    The b-roll fills the top panel of a split screen (1080x900), so landscape videos fit best (little
    is cut off, stays sharp). Ranking: how many query words are in its title/tags, then landscape,
    then resolution. One API request per call (demo key: 50 per hour); the mp4 is a file download."""
    url = "https://api.coverr.co/videos?" + urllib.parse.urlencode({"query": query, "page_size": 12, "urls": "true"})
    req = urllib.request.Request(url, headers={"x-api-key": key, "User-Agent": "pc-to-reel"})
    data = json.load(urllib.request.urlopen(req, timeout=20))
    best = None
    for v in data.get("hits", []):
        mp4 = (v.get("urls") or {}).get("mp4")
        w, h = int(v.get("max_width") or 0), int(v.get("max_height") or 0)
        if not mp4 or v.get("is_premium") or float(v.get("duration") or 0) < BROLL_SECONDS or min(int(w), int(h)) < 720:
            continue
        about = " ".join([v.get("title") or "", v.get("description") or "", *(v.get("tags") or [])]).lower()
        hits = sum(q in about for q in query.lower().split() if len(q) > 2)
        score = (hits, w >= h, min(w, 1920))
        if best is None or score > best[0]:
            best = (score, mp4, v.get("id"))
    if not best:
        return None
    dst = folder / f"broll_{best[2]}.mp4"
    req = urllib.request.Request(best[1], headers={"User-Agent": "pc-to-reel"})
    dst.write_bytes(urllib.request.urlopen(req, timeout=90).read())
    return dst


# ---------------------------------------------------------------- render

def _cover(fr, w, h):
    """Scale to fill w x h and cut the overflow (centre)."""
    fh, fw = fr.shape[:2]
    s = max(w / fw, h / fh)
    r = cv2.resize(fr, (int(round(fw * s)), int(round(fh * s))), interpolation=cv2.INTER_AREA)
    y0, x0 = (r.shape[0] - h) // 2, (r.shape[1] - w) // 2
    return r[y0:y0 + h, x0:x0 + w]


def _frame(fr, layout, cx, cy, zoom):
    fh, fw = fr.shape[:2]
    if layout == "crop":
        cw, ch = fh * W / H / zoom, fh / zoom
        x0 = float(np.clip(cx - cw / 2, 0, fw - cw))
        y0 = float(np.clip(cy - ch * 0.40, 0, fh - ch)) if zoom > 1.001 else 0.0  # face at ~40 % height
        m = np.float32([[W / cw, 0, -x0 * W / cw], [0, H / ch, -y0 * H / ch]])
        return cv2.warpAffine(fr, m, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    bg = cv2.GaussianBlur(cv2.resize(_cover(fr, W, H), (W // 8, H // 8)), (0, 0), 3)
    out = (cv2.resize(bg, (W, H)) * 0.55).astype(np.uint8)
    th = int(fh * W / fw)
    y0 = (H - th) // 2
    out[y0:y0 + th] = cv2.resize(fr, (W, th), interpolation=cv2.INTER_AREA)
    return out


def _punch(out, z):
    if z <= 1.001:
        return out
    cw, ch = W / z, H / z
    x0, y0 = (W - cw) / 2, (H - ch) * 0.42
    m = np.float32([[z, 0, -x0 * z], [0, z, -y0 * z]])
    return cv2.warpAffine(out, m, (W, H), flags=cv2.INTER_LINEAR)


def _ease(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def _speaker_box(fr, plan_i, h):
    """The speaker cut straight from the source for a W x h box (also for wide shots: no blurred bars)."""
    layout, cx, cy, zoom = plan_i
    fh, fw = fr.shape[:2]
    ch = fh / (zoom if layout == "crop" else 1.0)
    cw = ch * W / h
    if cw > fw:  # box wider than the source allows: use the full width, less height
        cw, ch = fw, fw * h / W
    cx = fw / 2 if cx is None else cx
    x0 = float(np.clip(cx - cw / 2, 0, fw - cw))
    y0 = float(np.clip((cy if cy is not None else fh / 2) - ch * 0.42, 0, fh - ch))
    m = np.float32([[W / cw, 0, -x0 * W / cw], [0, h / ch, -y0 * h / ch]])
    return cv2.warpAffine(fr, m, (W, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _split(speaker, fr, plan_i, broll_frame, k, n_frames):
    """Split screen: b-roll panel on top sliding in/out, the speaker framed again in the box below."""
    e = _ease(k / SLIDE) if k < SLIDE else _ease((n_frames - k) / SLIDE)
    hp = int(round(PANEL_H * e))
    if hp <= 0:
        return speaker
    zoom = 1.0 + 0.07 * k / max(1, n_frames)  # slow push-in on the b-roll
    top = _punch_box(_cover(broll_frame, W, PANEL_H), zoom)
    out = np.empty_like(speaker)
    out[:hp] = top[PANEL_H - hp:]  # slides down from the top edge
    out[hp:] = _speaker_box(fr, plan_i, H - hp)
    out[max(0, hp - 3):hp + 3] = 255  # thin white divider
    return out


def _punch_box(img, z):
    if z <= 1.001:
        return img
    h, w = img.shape[:2]
    m = np.float32([[z, 0, -(w - w / z) / 2 * z], [0, z, -(h - h / z) / 2 * z]])
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR)


def render(clip, plan, punch, brolls, dst, status=print):
    """brolls: [(start_sec, path)]. B-roll is shown as a split screen: stock video on top, speaker below."""
    status("verticaal beeld monteren (camera, zooms, b-roll)")
    cap = cv2.VideoCapture(str(clip))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    n = len(plan)
    enc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                            "-s", f"{W}x{H}", "-r", f"{fps}", "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
                            "-crf", "17", "-pix_fmt", "yuv420p", str(dst)], stdin=subprocess.PIPE)
    br = [(int(s * fps), int((s + BROLL_SECONDS) * fps), p) for s, p in brolls]
    open_br = {}
    for i in range(n):
        ok, fr = cap.read()
        if not ok:
            break
        out = _punch(_frame(fr, *plan[i]), punch[i])
        active = next((b for b in br if b[0] <= i < b[1]), None)
        if active:
            bc = open_br.setdefault(active[2], cv2.VideoCapture(str(active[2])))
            ok2, bf = bc.read()
            if not ok2:
                bc.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok2, bf = bc.read()
            if ok2:
                out = _split(out, fr, plan[i], bf, i - active[0], active[1] - active[0])
        # retention bar: how far into the clip you are (top edge)
        out[:BAR] = (out[:BAR] * 0.35).astype(np.uint8)
        out[:BAR, : int(W * (i + 1) / n)] = BAR_COLOUR
        enc.stdin.write(out.tobytes())
        if i % int(fps * 5) == 0:
            status(f"verticaal beeld monteren: {i / fps:.0f} van {n / fps:.0f} s")
    cap.release()
    for c in open_br.values():
        c.release()
    enc.stdin.close()
    if enc.wait():
        raise RuntimeError("ffmpeg kon het verticale beeld niet schrijven")
