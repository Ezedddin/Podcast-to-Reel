"""Part 2: turn a chosen moment into a vertical Reel / Short (1080x1920 mp4).

  1. download only that part of the YouTube video in 1080p (yt-dlp --download-sections,
     a few seconds margin), cut it exactly with ffmpeg
  2. Whisper (mlx) word timestamps of the clip
  3. editing (reel_fx.py): 9:16 virtual camera that follows the speaker's face, fake
     multicam (wide/tight angles cut at sentence ends), punch zooms on emphasis words,
     b-roll from Coverr (search terms by the local LLM), retention bar
  4. hook title by the local LLM (5 s on screen), karaoke captions (word being said in yellow)
  5. ffmpeg: cinematic grade (contrast, warm highlights / cool shadows, vignette), burns in
     the captions, H.264 + AAC

Output: reels/{video_id}_{start}-{end}.mp4 (+ .ass captions, .json info). Cached: making the
same reel again returns the existing file.

Usage: python make_reel.py VIDEO_ID_OR_URL START_SEC END_SEC ["title"]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import ytdl

import numpy as np

import reel_fx as fx

HERE = Path(__file__).parent
OUT = HERE / "reels"
W, H = 1080, 1920
MARGIN = 3.0                 # seconds downloaded before/after, so the exact cut has keyframes
WHISPER = "mlx-community/whisper-small.en-mlx"   # already used by whisper_transcripts.py


VERSION = 6  # 6: b-roll split screen; 5: title on a rounded card; 2: wrapped title; 3: LLM hook title; 4: editing effects; older reels are made again
GRADE = ("eq=contrast=1.07:saturation=1.12:gamma=0.98,"
         "colorbalance=rs=-0.03:bs=0.04:rh=0.04:gh=0.01:bh=-0.04,"   # cool shadows, warm highlights
         "vignette=angle=PI/5")


def download_part(vid, start, end, folder, status):
    status("video downloaden (alleen dit stuk, 1080p)")
    a, b = max(0.0, start - MARGIN), end + MARGIN
    try:  # fast: only the ~6 s HLS pieces of this moment, 8 at a time (a few seconds)
        part, t0 = ytdl.hls_section(vid, a, b, folder)
        offset = start - t0
    except Exception as e:  # no HLS for this video: let yt-dlp cut the stream (slow, ~100 s)
        print(f"HLS lukte niet ({e}), val terug op yt-dlp --download-sections", flush=True)
        ytdl.run(["-f", "bv*[height<=1080]+ba/b", "-S", "res:1080,ext:mp4", "--merge-output-format", "mp4",
                  "--download-sections", f"*{a:.2f}-{b:.2f}", "-o", str(folder / "part.%(ext)s"),
                  f"https://www.youtube.com/watch?v={vid}"], timeout=900)
        part = next(p for p in folder.glob("part.*") if p.suffix in (".mp4", ".mkv", ".webm"))
        # the section starts at a keyframe at or before a: find the real offset of `start` in the file
        first = float(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                      "stream=start_time", "-of", "csv=p=0", str(part)],
                                     capture_output=True, text=True).stdout.strip() or 0)
        offset = start - a + first
    clip = folder / "clip.mp4"
    status("knippen")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{offset:.3f}", "-i", str(part),
                    "-t", f"{end - start:.3f}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "16",
                    "-c:a", "aac", "-b:a", "192k", str(clip)], check=True)
    return clip


def ass_time(t):
    t = max(0.0, t)
    return f"{int(t // 3600)}:{int(t % 3600 // 60):02d}:{t % 60:05.2f}"


def ass_text(s):
    return s.replace("\\", "").replace("{", "(").replace("}", ")").replace("\n", " ")


TITLE_FONT = "/System/Library/Fonts/Supplemental/Arial Black.ttf"
TITLE_WIDTH = W - 2 * 80 - 2 * 22 - 20   # frame minus side margins, box padding and a little air
TITLE_RED = "&H1E1EE6&"                  # ASS colours are BGR: rgb(230, 30, 30)

TITLE_MODEL = "qwen3.5-4b"   # local model that writes the hook title (qwen2.5-1.5b also works, faster, weaker)
TITLE_SECONDS = 5            # the title is on screen for the first 5 seconds
TITLE_TOP = 170              # px from the top of the frame (below the retention bar)

HOOK_PROMPT = """You write the on-screen hook title for a vertical Short/Reel cut from a podcast.
You get what is said in the clip. Write ONE title that makes people stop scrolling and want the answer:
- 4 to 8 words, the language of the clip, no hashtags, no emojis, no quotes around it
- it must be TRUE to what is said: name the concrete claim, number, story or question in the clip
- create curiosity: tease the payoff of the clip, do not summarise it flatly
- avoid vague words like "interesting", "thoughts", "discusses", "talks about"
- put *asterisks* around the ONE word that carries the punch (it is shown in red)
Good title styles (examples of the form only, do not copy them):
  Why he turned down *$1 billion*
  The *one* habit that made him rich
  Nobody talks about *this* anymore
  He quit the show over *one* question
Answer with the title only."""


def ask_local(system, user, max_tokens=60, name=None):
    """One answer from the fine-tuned LLM on the Mac (MLX, free). The model stays loaded until
    local_llm.unload() (make() does that when the reel's texts are written)."""
    name = name or TITLE_MODEL
    import local_llm
    from mlx_lm import generate
    if name not in local_llm.available():
        raise RuntimeError(f"{name} not converted")
    model, tok = local_llm.load(name)
    prompt = tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                     add_generation_prompt=True, tokenize=False, enable_thinking=False)
    return generate(model, tok, prompt, max_tokens=max_tokens, prefill_step_size=local_llm.PREFILL)


def hook_title(text, working_title, status=print):
    """A short hook title written by the local fine-tuned LLM from what is said in the clip;
    the working title (from the picker) when that fails."""
    if not text.strip():
        return working_title
    status("titel schrijven")
    try:
        out = ask_local(HOOK_PROMPT, f"What is said in the clip:\n{text[:6000]}", 40).strip().splitlines()[0].strip()
        out = out.strip('"“”').strip()
        if out.startswith("*") and out.endswith("*") and out.count("*") == 2:  # whole title marked: no highlight
            out = out.strip("*").strip('"“”')
        if 2 <= len(out.split()) <= 14 and not out.startswith("{"):
            return out
        print(f"hook title unusable: {out[:80]!r}", file=sys.stderr)
    except Exception as e:
        print(f"hook title failed ({type(e).__name__}: {str(e)[:150]})", file=sys.stderr)
    return working_title


def title_rows(title, size=72, min_size=48, max_lines=3):
    """Word wrap measured with the real font: ([[(word, red)], ...], font size)."""
    from PIL import ImageFont
    words = title.replace("\\", "").split()
    plain = [w.replace("*", "") for w in words]
    red, inside = [], False  # *one word* or *a few words* in red
    for w in words:
        starts = w.startswith("*")
        red.append(inside or starts)
        if w.count("*") % 2:
            inside = not inside
    def wrap(font, width):
        rows = []
        for i, w in enumerate(plain):
            if rows and font.getlength(" ".join(plain[j] for j in rows[-1] + [i])) <= width:
                rows[-1].append(i)
            else:
                rows.append([i])
        return rows
    for sz in range(size, min_size - 1, -2):
        font = ImageFont.truetype(TITLE_FONT, sz)
        rows = wrap(font, TITLE_WIDTH)
        if len(rows) <= max_lines:
            break
    # balance: the narrowest width that still needs the same number of lines (no lonely last word)
    width = TITLE_WIDTH
    while width > 200 and len(wrap(font, width - 10)) == len(rows):
        width -= 10
    rows = wrap(font, width)
    if len(rows) > max_lines:
        rows = rows[:max_lines]
        plain[rows[-1][-1]] += "…"
    return [[(plain[i], red[i]) for i in r] for r in rows], sz


def title_card(title, dst):
    """PNG (RGBA): the title centred on one white card with rounded corners and a soft shadow."""
    from PIL import Image, ImageDraw, ImageFilter, ImageFont
    rows, sz = title_rows(title)
    font = ImageFont.truetype(TITLE_FONT, sz)
    space, line_h = font.getlength(" "), int(sz * 1.18)
    pad_x, pad_y, radius, shadow = 44, 30, 34, 24
    widths = [sum(font.getlength(w) for w, _ in r) + space * (len(r) - 1) for r in rows]
    cw, ch = int(max(widths) + 2 * pad_x), int(line_h * len(rows) + 2 * pad_y - (line_h - sz) * 0.6)
    img = Image.new("RGBA", (cw + 2 * shadow, ch + 2 * shadow), (0, 0, 0, 0))
    sh = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(sh).rounded_rectangle((shadow, shadow + 8, shadow + cw, shadow + ch + 8), radius, fill=(0, 0, 0, 130))
    img = Image.alpha_composite(img, sh.filter(ImageFilter.GaussianBlur(14)))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((shadow, shadow, shadow + cw, shadow + ch), radius, fill=(255, 255, 255, 250))
    y = shadow + pad_y
    for r, w_row in zip(rows, widths):
        x = shadow + (cw - w_row) / 2
        for w, is_red in r:
            d.text((x, y - font.getbbox("Ag")[1] * 0.35), w, font=font, fill=(230, 30, 30) if is_red else (17, 17, 17))
            x += font.getlength(w) + space
        y += line_h
    img.save(dst)
    return img.size


def transcribe(clip, status=print):
    status("woorden uitschrijven (Whisper)")
    import mlx_whisper
    r = mlx_whisper.transcribe(str(clip), path_or_hf_repo=WHISPER, language="en", word_timestamps=True,
                               condition_on_previous_text=False)
    return [w for s in r["segments"] for w in s.get("words", []) if w["word"].strip()]


def captions(words, title, dst):
    """Karaoke captions (.ass): 1-3 words at a time, the word being said in yellow; title on top."""
    groups, g = [], []
    for w in words:  # 1-3 words per caption; a new one after punctuation or a pause
        if g and (len(g) == 3 or g[-1]["word"].strip()[-1] in ".,?!" or w["start"] - g[-1]["end"] > 0.6):
            groups.append(g)
            g = []
        g.append(w)
    if g:
        groups.append(g)
    lines = [
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {W}", f"PlayResY: {H}", "WrapStyle: 2", "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
        "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, "
        "MarginR, MarginV, Encoding",
        "Style: Cap,Arial Black,88,&H00FFFFFF,&H00FFFFFF,&H00000000,&H64000000,-1,0,0,0,100,100,0,0,1,7,3,2,60,60,560,1",
        "Style: Title,Arial Black,68,&H00000000,&H00000000,&H00FFFFFF,&H00FFFFFF,0,0,0,0,100,100,0,0,3,22,0,8,80,80,200,1",
        "", "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    for gi, g in enumerate(groups):
        end_g = groups[gi + 1][0]["start"] if gi + 1 < len(groups) else g[-1]["end"] + 0.4
        end_g = min(end_g, g[-1]["end"] + 0.4)
        for wi, w in enumerate(g):  # one event per word: that word yellow, the others white
            a = w["start"] if wi else min(w["start"], g[0]["start"])
            b = g[wi + 1]["start"] if wi + 1 < len(g) else end_g
            txt = " ".join(("{\\c&H00E5FF&}" + ass_text(x["word"].strip().upper()) + "{\\c&HFFFFFF&}") if j == wi
                           else ass_text(x["word"].strip().upper()) for j, x in enumerate(g))
            lines.append(f"Dialogue: 0,{ass_time(a)},{ass_time(max(b, a + 0.05))},Cap,,0,0,0,,{txt}")
    dst.write_text("\n".join(lines) + "\n", encoding="utf-8")



class MusicFound(Exception):
    """The clip has music in it; no reel is made."""


def make(vid, start, end, title="", status=print, avoid_music=False):
    """Make (or reuse) the reel; returns {"file", "url", "text"}."""
    OUT.mkdir(exist_ok=True)
    name = f"{vid}_{int(start)}-{int(end)}"
    dst, ass, meta = OUT / f"{name}.mp4", OUT / f"{name}.ass", OUT / f"{name}.json"
    if dst.exists() and meta.exists():
        old = json.loads(meta.read_text())
        if old.get("version", 1) >= VERSION and old.get("asked_title", old.get("title")) == title:
            return {**old, "file": dst.name, "url": f"/reels/{dst.name}"}
    notes = []
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:  # on the project disk, not /tmp
        tmp = Path(tmp)
        clip = download_part(vid, float(start), float(end), tmp, status)
        dur = float(end) - float(start)
        if avoid_music:  # last check on exactly this clip: no reel with music in it
            status("muziekcheck")
            import music_check
            raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(clip), "-ac", "1", "-ar", "48000",
                                  "-f", "f32le", "-"], capture_output=True, check=True).stdout
            ms = music_check.scores(np.frombuffer(raw, np.float32))
            music_check.unload()
            bad = [i for i, x in enumerate(ms) if x > music_check.THRESHOLD]
            if bad:
                w = music_check.WINDOW
                raise MusicFound(f"Dit moment bevat muziek (rond {', '.join(f'{int(i * w)}-{int((i + 1) * w)} s' for i in bad)}"
                                 " in de clip). Kies een ander moment.")
        words = transcribe(clip, status)
        text = " ".join(w["word"].strip() for w in words)
        an = fx.analyse(clip, status)
        plan = fx.camera(an, words)
        punch = fx.punch_curve(fx.emphasis(clip, words, dur), an["n"], an["fps"])
        # a title the 4B already wrote for this moment (*punch word* marked) is kept, so the reel shows
        # the same title as the list; otherwise the 4B writes one from what is said
        hook = title if "*" in title else hook_title(text, title, status)
        brolls, key = [], fx.coverr_key()
        try:
            if key and words:
                status("b-roll kiezen")
                plan_b = fx.broll_plan(words, lambda sy, us: ask_local(sy, us, 160), dur)
                if not plan_b:
                    notes.append("geen b-roll: het model vond geen passend moment")
                for t, q in plan_b:
                    try:
                        for qq in fx.broll_queries(q):
                            path = fx.coverr_video(qq, tmp, key)
                            if path:
                                brolls.append((t, path, qq))
                                break
                        else:
                            notes.append(f"geen Coverr-video voor '{q}'")
                    except Exception as e:
                        notes.append(f"b-roll '{q}' mislukt: {type(e).__name__}: {str(e)[:80]}")
            elif not key:
                notes.append("geen b-roll: zet COVERR_API_KEY in .env")
        except Exception as e:
            notes.append(f"b-roll overgeslagen: {type(e).__name__}: {str(e)[:100]}")
        finally:
            import local_llm
            local_llm.unload()
        silent = tmp / "vertical.mp4"
        fx.render(clip, plan, punch, [(t, p) for t, p, _ in brolls], silent, status)
        captions(words, hook, ass)
        status("kleurcorrectie, titel, ondertitels en geluid samenvoegen")
        sub = str(ass).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")
        inputs, graph = ["-i", str(silent), "-i", str(clip)], f"[0:v]{GRADE}[g];"
        if hook:
            card = tmp / "title.png"
            title_card(hook, card)
            T = TITLE_SECONDS
            inputs += ["-loop", "1", "-t", str(T), "-i", str(card)]
            graph += (f"[2:v]format=rgba,fade=t=in:st=0:d=0.3:alpha=1,fade=t=out:st={T - 0.4}:d=0.4:alpha=1[t];"
                      f"[g][t]overlay=(W-w)/2:{TITLE_TOP}:eof_action=pass[o];[o]subtitles='{sub}'[v]")
        else:
            graph += f"[g]subtitles='{sub}'[v]"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *inputs, "-filter_complex", graph,
                        "-map", "[v]", "-map", "1:a", "-c:v", "libx264",
                        "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k",
                        "-movflags", "+faststart", "-shortest", str(dst)], check=True)
    info = {"version": VERSION, "video_id": vid, "start_sec": start, "end_sec": end, "title": hook.replace("*", ""),
            "asked_title": title, "text": text,
            "camera_cuts": len(an["cuts"]) - 2,
            "punch_words": int((np.diff((punch > 1.001).astype(int)) == 1).sum()),
            "broll": [{"start": t, "query": q} for t, _, q in brolls], "notes": notes}
    meta.write_text(json.dumps(info, indent=1, ensure_ascii=False))
    return {**info, "file": dst.name, "url": f"/reels/{dst.name}"}


if __name__ == "__main__":
    import pick_clips as pc
    a = sys.argv[1:]
    print(make(pc.video_id(a[0]), float(a[1]), float(a[2]), a[3] if len(a) > 3 else ""))
