"""Let a large language model pick the best clip moments from an episode transcript.

Works with Claude (Anthropic key, starts with sk-ant-) or ChatGPT (OpenAI key);
the provider follows the key in .env. The transcript (with timestamps) goes to
the model in one request; it returns
CANDIDATES moments with start/end and 1-10 scores on our criteria:
  emotional    makes viewers feel something (anger, laughter, shock, warmth)
  story        a personal story or anecdote with a beginning and an end
  informative  surprising or useful information people want to share
  hook         the first seconds make you want to keep watching
  standalone   understandable without the rest of the episode
  overall      how likely an independent clip channel would post this and it does well
Results are cached in llm_picks/{id}.json (a rerun costs nothing).

--eval: compare the top 10 (by overall, non-overlapping) with the real clips in
shorts_dataset.csv, the same test as suggest_clips.py --holdout.

The API key is read from the environment or from the file .env in this folder
(a line NAME=key; keep that file private). An OpenAI key uses OPENAI_MODEL.

Usage: python llm_pick.py VIDEO_ID [VIDEO_ID ...] [--eval]
"""
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

import suggest_clips as sc

HERE = Path(__file__).parent
OUT = HERE / "llm_picks"
MODEL = "claude-opus-5-5"
OPENAI_MODEL = "gpt-5.5"
CANDIDATES = 20
CRITERIA = ["emotional", "story", "informative", "hook", "standalone", "overall"]
PRICE_IN, PRICE_OUT = 4.0, 20.0  # $ per 1M tokens (Claude Opus 5.5; for OpenAI only tokens are reported)

SYSTEM = f"""You select moments from long podcasts, debates and interviews that an independent clip \
channel would cut into a 20-90 second vertical Short (TikTok / YouTube Shorts / Reels).

A strong moment: makes viewers feel something (emotional), or tells a story with a clear arc, or gives \
surprising / useful information; it opens with a hook in the first seconds, and it can be understood \
without the rest of the episode. It starts at the beginning of a thought and ends at a natural \
conclusion or punchline, not mid-sentence.

You get the transcript as lines "[seconds] text". Pick the {CANDIDATES} best moments, spread over the \
episode, not overlapping. Use the timestamps of the transcript lines for start_sec and end_sec. \
Ignore intros, outros, sponsor reads and housekeeping. Judge only on what is said in the transcript.
Score each criterion from 1 (not at all) to 10 (exceptional)."""

SCHEMA = {
    "type": "object",
    "properties": {"moments": {"type": "array", "items": {
        "type": "object",
        "properties": {"start_sec": {"type": "number"}, "end_sec": {"type": "number"},
                       "title": {"type": "string"}, "why": {"type": "string"},
                       **{c: {"type": "integer"} for c in CRITERIA}},
        "required": ["start_sec", "end_sec", "title", "why", *CRITERIA],
        "additionalProperties": False}}},
    "required": ["moments"],
    "additionalProperties": False,
}


def client():
    """(provider, client) from the key in the environment or .env."""
    key = os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not key and (HERE / ".env").exists():
        for line in (HERE / ".env").read_text().splitlines():
            name, _, value = line.partition("=")
            if value.strip().strip('"').strip("'").startswith("sk-"):
                key = value.strip().strip('"').strip("'")
    if key and key.startswith("sk-ant-"):
        import anthropic
        return "anthropic", anthropic.Anthropic(api_key=key)
    import openai
    return "openai", openai.OpenAI(api_key=key, timeout=1200)


def transcript_text(snips):
    return "\n".join(f"[{int(s['start'])}] {s['text'].replace(chr(10), ' ').strip()}" for s in snips)


def pick(vid, cl):
    path = OUT / f"{vid}.json"
    if path.exists():
        return json.loads(path.read_text())
    snips = sc.transcript(vid)
    provider, cl = cl
    if provider == "anthropic":
        with cl.beta.messages.stream(
            model=MODEL, max_tokens=64000, system=SYSTEM,
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            output_config={"effort": "high", "format": {"type": "json_schema", "schema": SCHEMA}},
            messages=[{"role": "user", "content": transcript_text(snips)}],
        ) as stream:
            msg = stream.get_final_message()
        if msg.stop_reason == "refusal":
            raise RuntimeError(f"{vid}: refused ({msg.stop_details})")
        data = json.loads(next(b.text for b in msg.content if b.type == "text"))
        tin, tout, model = msg.usage.input_tokens, msg.usage.output_tokens, msg.model
        cost = round(tin / 1e6 * PRICE_IN + tout / 1e6 * PRICE_OUT, 3)
    else:
        resp = cl.responses.create(
            model=OPENAI_MODEL, instructions=SYSTEM, input=transcript_text(snips), reasoning={"effort": "high"},
            text={"format": {"type": "json_schema", "name": "moments", "schema": SCHEMA, "strict": True}})
        data = json.loads(resp.output_text)
        tin, tout, model, cost = resp.usage.input_tokens, resp.usage.output_tokens, resp.model, None
    data.update(model=model, input_tokens=tin, output_tokens=tout, cost_usd=cost)
    OUT.mkdir(exist_ok=True)
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False))
    return data


def top(moments, n=10):
    chosen = []
    for m in sorted(moments, key=lambda m: (-m["overall"], -sum(m[c] for c in CRITERIA[:-1]))):  # ties: sum of the other scores
        a, b = m["start_sec"], m["end_sec"]
        if all(b + sc.MIN_GAP <= x["start_sec"] or a >= x["end_sec"] + sc.MIN_GAP for x in chosen):
            chosen.append(m)
        if len(chosen) == n:
            break
    return chosen


def main(ids, do_eval):
    cl = client()
    total = 0
    for vid in ids:
        data = pick(vid, cl)
        total += data.get("cost_usd") or 0
        tokens = (data.get("input_tokens", 0), data.get("output_tokens", 0))
        chosen = top(data["moments"])
        print(f"\n=== {vid}  ({len(data['moments'])} moments by {data.get('model')}, tokens in/out {tokens})")
        real = [(float(r["start_sec"]), float(r["end_sec"])) for r in csv.DictReader(open(HERE / "shorts_dataset.csv"))
                if r["source_video_id"] == vid and r["pure_clip"] == "yes" and r["start_sec"]]
        for k, m in enumerate(chosen, 1):
            hit = any(m["start_sec"] < y and m["end_sec"] > x for x, y in real)
            print(f"{k:2}. {sc.fmt(m['start_sec'])}-{sc.fmt(m['end_sec'])} overall {m['overall']} "
                  f"(emo {m['emotional']}, story {m['story']}, info {m['informative']}, hook {m['hook']})"
                  f"{'  <- real clip' if do_eval and hit else ''}\n    {m['title']}")
        if do_eval:
            print(f"Hits: {sum(any(m['start_sec'] < y and m['end_sec'] > x for x, y in real) for m in chosen)}/{len(chosen)}")
    if total:
        print(f"\ntotal API cost (Claude): ${total:.2f}")


if __name__ == "__main__":
    args = sys.argv[1:]
    main([a for a in args if not a.startswith("--")], "--eval" in args)
