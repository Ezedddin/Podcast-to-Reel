"""Check which candidate Shorts really are clips of their source interview.

For each row in candidate_shorts.csv (optionally only some interviews), downloads
captions of the Short and the source, locates the Short in the source and writes
match_coverage / start_sec / end_sec / segments / verified back to the CSV.

Only pure clips are useful for training (the whole Short is cut from the source,
no voice-over, no reaction, no material from other videos). Captions of a Short
and of its source are generated separately, so even a pure clip rarely matches
100%; ~0.8+ is what clean pure clips score.

verified (see fill_transcripts.pure_clip): judged on seconds of speech in the
Short that are not in the source (unmatched_sec), because text coverage alone
punishes clean clips with messy crosstalk captions.
          yes   = <= 10 s not found: pure clip, usable
          check = more than 10 s but under 25% of the Short: watch it yourself
          no    = not found, or > 25% foreign speech (commentary / voice-over)
          ?     = no speech found to compare
          gone  = video removed or private
          age   = age-restricted, YouTube only serves it to signed-in users (skipped)

Transcripts: cached YouTube captions where we have them, otherwise a local
Whisper transcript (whisper_transcripts.py); column transcript_by says which.

Usage: python verify_candidates.py ["Interview name" ...]
"""
import csv
import sys
import time
from pathlib import Path

import fill_transcripts as ft
import whisper_transcripts as wt

HERE = Path(__file__).parent
PATH = HERE / "candidate_shorts.csv"


def fetch(vid):
    """Transcript of vid: YouTube captions if already cached, otherwise a local
    Whisper transcript (YouTube blocks caption requests after ~10 per IP).
    Returns (snippets, how) or (None, "gone") if the video no longer exists."""
    if (ft.CACHE / f"{vid}.json").exists():
        return ft.get_transcript(vid), "youtube"
    try:
        return wt.get_transcript(vid), "whisper"
    except wt.Unavailable as e:
        return None, str(e)  # "gone" or "age"


def main(only):
    rows = list(csv.DictReader(open(PATH)))
    fields = list(rows[0].keys())
    for extra in ("match_coverage", "start_sec", "end_sec", "segments", "unmatched_sec", "transcript_by"):
        if extra not in fields:
            fields.append(extra)
    sources = {}
    order = {"podcast": 0, "debate": 1, "interview": 2}
    for i in sorted(range(len(rows)), key=lambda k: order.get(rows[k].get("source_type"), 3)):
        r = rows[i]
        if only and r["interview"] not in only:
            continue
        if r.get("verified") in ("yes", "no", "check", "gone", "age"):
            continue  # already checked
        src_id = r["source_video_id"]
        if src_id not in sources:
            sources[src_id], how = fetch(src_id)
            print("source", src_id, how if sources[src_id] else "NOT AVAILABLE", time.strftime("%H:%M"), flush=True)
        snips, how = fetch(r["short_id"])
        r["transcript_by"] = how
        res = ft.locate(snips, sources[src_id]) if snips and sources[src_id] else None
        cov = res["coverage"] if res else None
        r["match_coverage"] = "" if cov is None else cov
        r["start_sec"] = res.get("start", "") if res else ""
        r["end_sec"] = res.get("end", "") if res else ""
        r["segments"] = res.get("segments", "") if res else ""
        r["unmatched_sec"] = res.get("unmatched_sec", "") if res else ""
        speech = snips[-1]["start"] + snips[-1]["duration"] if snips else None
        r["verified"] = ft.pure_clip(res, speech) if snips else (how if how in ("gone", "age") else "?")
        print(f"{i:3} {r['interview'][:28]:28} {r['short_id']} {r['verified']:4} {cov}", flush=True)
        with open(PATH, "w", newline="") as f:  # save progress after every row
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main(set(sys.argv[1:]))
