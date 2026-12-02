"""Fill transcript, start_sec, end_sec in shorts_dataset.csv.

1. Downloads YouTube captions for every Short and source video (cached in transcripts/).
2. Locates each Short inside its source by matching word 4-grams; the densest
   cluster of matches gives start_sec / end_sec in the original video.
3. Adds match_coverage (share of the Short's 4-grams found in the source) so
   you can see how reliable the timestamps are.

Usage: python fill_transcripts.py   (needs: pip install youtube-transcript-api)
"""
import csv
import json
import re
import sys
import time
from pathlib import Path

import requests
from youtube_transcript_api import YouTubeTranscriptApi

HERE = Path(__file__).parent
CACHE = HERE / "transcripts"
CSV_PATH = HERE / "shorts_dataset.csv"
N = 4            # n-gram size for matching
MERGE_GAP = 8          # seconds: segments closer than this are merged
NOISE_SEC = 3.0        # unmatched stretches up to this long count as caption noise
MAX_FOREIGN_SEC = 10   # pure clip: at most this much speech not found in the source
MAX_FOREIGN_SHARE = .25  # more than this share of the Short not found -> not a clip
INTRO_SEC = 240       # length of a typical cold-open teaser
MIN_RUN = 5           # consecutive matching 4-grams needed to count as a segment
MIN_COVERAGE = 0.25    # below this the Short is probably cut from another video
class _TimeoutSession(requests.Session):
    """requests without a timeout can hang forever on a flaky connection."""
    def request(self, *args, **kwargs):
        kwargs.setdefault("timeout", 30)
        return super().request(*args, **kwargs)


api = YouTubeTranscriptApi(http_client=_TimeoutSession())


class Blocked(Exception):
    """YouTube refuses caption requests from this IP (rate limit)."""


def get_transcript(vid, raise_blocked=False):
    path = CACHE / f"{vid}.json"
    if path.exists():
        return json.loads(path.read_text())
    for attempt in range(3):
        try:
            t = api.fetch(vid, languages=["en", "en-US", "en-GB", "nl"])
            data = [{"text": s.text, "start": s.start, "duration": s.duration} for s in t.snippets]
            break
        except Exception as e:
            err = f"{type(e).__name__}"
            if "NoTranscript" in err or "TranscriptsDisabled" in err:
                data = None
                break
            print(f"  retry {vid}: {err}", file=sys.stderr)
            time.sleep(5)
    else:
        if raise_blocked:
            raise Blocked(vid)
        data = None
    if data is not None:
        CACHE.mkdir(exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False))
    return data


def words_with_times(snippets):
    """Spread each snippet's words evenly over its duration."""
    out = []
    for s in snippets:
        ws = norm(s["text"])
        for i, w in enumerate(ws):
            out.append((w, s["start"] + s["duration"] * i / max(len(ws), 1)))
    return out


def norm(text):
    text = re.sub(r"\[.*?\]", " ", text.lower())  # drop [Music], [Applause]
    return re.findall(r"[a-z0-9']+", text.replace("’", "'"))


def locate(short_snips, source_snips):
    results = [r for r in (_locate(short_snips, source_snips, s) for s in (False, True)) if r]
    if not results:
        return None
    return max(results, key=lambda r: (r.get("end", 0) - r.get("start", 0), r["coverage"]))


def _locate(short_snips, source_snips, skip_intro):
    sw = [w for w, _ in words_with_times(short_snips)]
    src = words_with_times(source_snips)
    index = {}
    for i in range(len(src) - N + 1):
        index.setdefault(tuple(w for w, _ in src[i:i + N]), []).append(i)
    # podcasts open with a highlight teaser. Try both: as-is, and preferring the
    # later occurrence of text that also appears in the teaser. Keep whichever
    # gives the longest contiguous segment (a teaser-Short stays in the teaser).
    if skip_intro:
        for g, js in index.items():
            later = [j for j in js if src[j][1] > INTRO_SEC]
            if later and len(later) < len(js):
                index[g] = later
    grams = [tuple(sw[i:i + N]) for i in range(len(sw) - N + 1)]
    if not grams:
        return None
    # walk the Short in order; for each 4-gram pick the source occurrence that
    # continues the current run, so edited Shorts split into separate segments
    runs, short_runs, prev = [], [], None
    for gi, g in enumerate(grams):
        cands = index.get(g)
        if not cands:
            continue
        if prev is not None:
            near = [j for j in cands if 0 <= j - prev <= 40]
            if near:
                prev = min(near)
                runs[-1].append(prev)
                short_runs[-1].append(gi)
                continue
        # new run: prefer the occurrence that most other grams agree with later
        prev = cands[0] if len(cands) == 1 else max(
            cands, key=lambda j: sum(tuple(w for w, _ in src[k:k + N]) in set(grams)
                                     for k in range(j, min(j + 60, len(src)))))
        runs.append([prev])
        short_runs.append([gi])
    keep = [k for k, r in enumerate(runs) if len(r) >= MIN_RUN]  # drop stray coincidences
    runs = [runs[k] for k in keep]
    short_runs = [short_runs[k] for k in keep]
    matched = sum(len(r) for r in runs)
    coverage = matched / len(grams)
    unmatched = unmatched_speech(short_snips, short_runs)
    if coverage < MIN_COVERAGE:
        return {"coverage": round(coverage, 2), "unmatched_sec": unmatched}

    def span(r):
        last = r[-1] + N - 1
        end = src[last + 1][1] if last + 1 < len(src) else src[last][1] + 1
        return [round(src[r[0]][1], 1), round(end, 1)]

    # merge overlapping/nearby spans; keep the order they appear in the Short
    segs = []
    for s in map(span, runs):
        for t in segs:
            if s[0] <= t[1] + MERGE_GAP and t[0] <= s[1] + MERGE_GAP:
                t[0], t[1] = min(t[0], s[0]), max(t[1], s[1])
                break
        else:
            segs.append(s)
    changed = True
    while changed:                                    # merges can chain
        changed = False
        for a in segs:
            for b in segs:
                if a is not b and a[0] <= b[1] + MERGE_GAP and b[0] <= a[1] + MERGE_GAP:
                    a[0], a[1] = min(a[0], b[0]), max(a[1], b[1])
                    segs.remove(b)
                    changed = True
                    break
            if changed:
                break
    main = max(segs, key=lambda s: s[1] - s[0])
    return {"start": main[0], "end": main[1], "coverage": round(coverage, 2),
            "segments": ";".join(f"{a}-{b}" for a, b in segs), "unmatched_sec": unmatched}


def pure_clip(res, duration):
    """yes = whole Short comes from the source (usable for training)
    check = mostly from the source, but a stretch of speech is not: watch it
    no = commentary / voice-over / other source
    ? = no captions"""
    if not res:
        return "?"
    unmatched = res.get("unmatched_sec") or 0
    if res.get("start") is None or unmatched > MAX_FOREIGN_SHARE * float(duration or 60):
        return "no"
    return "yes" if unmatched <= MAX_FOREIGN_SEC else "check"


def unmatched_speech(short_snips, short_runs):
    """Seconds of speech in the Short that are not found in the source.

    Only stretches longer than NOISE_SEC count: a few missing words are caption
    noise, a longer block is commentary, voice-over or material from elsewhere.
    """
    sw = words_with_times(short_snips)
    if not sw:
        return 0.0
    ok = [False] * len(sw)
    for r in short_runs:
        for gi in range(r[0], r[-1] + N):
            if gi < len(ok):
                ok[gi] = True
    end_of_speech = short_snips[-1]["start"] + short_snips[-1]["duration"]
    total, i = 0.0, 0
    while i < len(sw):
        if ok[i]:
            i += 1
            continue
        j = i
        while j < len(sw) and not ok[j]:
            j += 1
        stretch = (sw[j][1] if j < len(sw) else end_of_speech) - sw[i][1]
        if stretch > NOISE_SEC:
            total += stretch
        i = j
    return round(total, 1)


def main():
    rows = list(csv.DictReader(open(CSV_PATH)))
    fields = list(rows[0].keys())
    for extra in ("match_coverage", "segments", "unmatched_sec", "pure_clip", "note"):
        if extra not in fields:
            fields.append(extra)
    sources = {}
    for r in rows:
        sid = r["source_video_id"]
        if sid not in sources:
            print("source", sid)
            sources[sid] = get_transcript(sid)
        print("short", r["short_id"])
        snips = get_transcript(r["short_id"])
        r["transcript"] = " ".join(s["text"].replace("\n", " ") for s in snips) if snips else ""
        res = locate(snips, sources[sid]) if snips and sources[sid] else None
        r["start_sec"] = res.get("start", "") if res else ""
        r["end_sec"] = res.get("end", "") if res else ""
        r["match_coverage"] = res["coverage"] if res else ""
        r["segments"] = res.get("segments", "") if res else ""
        r["unmatched_sec"] = res.get("unmatched_sec", "") if res else ""
        r["pure_clip"] = pure_clip(res, r.get("duration_sec"))
        if not snips:
            r["note"] = "geen ondertitels beschikbaar op deze Short"
        elif r["start_sec"] == "":
            r["note"] = "niet gevonden in bronvideo; waarschijnlijk uit een andere aflevering"
        elif ";" in r["segments"]:
            r["note"] = "gemonteerd uit meerdere stukken; start/end = langste stuk"
        else:
            r["note"] = ""
    with open(CSV_PATH, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
