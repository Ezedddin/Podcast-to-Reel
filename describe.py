"""Title + description for a chosen moment, written by the local fine-tuned LLM (4B, MLX).

Our own ranker (route A) only gives scores, so its moments had a piece of transcript as title.
This asks the 4B, per moment, for a hook title (same style as the reel title) and a short
description of why the moment works. Cached in llm_local/describe/{video_id}_{start}-{end}.json.
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).parent
CACHE = HERE / "llm_local" / "describe"

PROMPT = """You label one moment cut from a podcast that will become a vertical Short/Reel.
You get what is said in it. Answer only with JSON:
{"title": "<hook title, 4-8 words, true to what is said, creates curiosity; put *asterisks* around the ONE punch word>",
 "why": "<1-2 sentences: what happens in the moment and why viewers will watch it to the end>"}
Language of the clip. No hashtags, no emojis. Avoid vague words like "interesting", "discusses", "talks about".
Title style examples (form only, do not copy): Why he turned down *$1 billion* / The *one* habit that made him rich"""


def _field(raw, key):
    m = re.search(r'"%s"\s*:\s*"((?:[^"\\]|\\.)*)"' % key, raw, re.S)
    return json.loads(f'"{m.group(1)}"').strip() if m else ""


def describe(vid, start, end, text, status=print):
    """{"title", "why"} for the moment (title keeps its *punch word* marks)."""
    path = CACHE / f"{vid}_{int(start)}-{int(end)}.json"
    if path.exists():
        return json.loads(path.read_text())
    import make_reel
    raw = make_reel.ask_local(PROMPT, f"What is said:\n{text[:5000]}", 160)
    out = {"title": _field(raw, "title").strip('"“” '), "why": _field(raw, "why")}
    if not 2 <= len(out["title"].split()) <= 14:
        out["title"] = ""
    if out["title"]:
        CACHE.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    return out


def label_rows(vid, rows, status=print):
    """Give every row from our own ranker a 4B title and description (in place)."""
    import local_llm
    try:
        for i, r in enumerate(rows, 1):
            status(f"4B schrijft titel en beschrijving {i} van {len(rows)}")
            try:
                d = describe(vid, r["start_sec"], r["end_sec"], r.get("text", ""), status)
            except Exception as e:
                print(f"describe failed for {vid} {r['start_sec']}: {type(e).__name__}: {e}")
                continue
            if d["title"]:
                r["title"], r["why"] = d["title"].replace("*", ""), d["why"]
                r["hook"] = d["title"]  # with *punch word*: the reel title uses it
    finally:
        local_llm.unload()
    return rows
