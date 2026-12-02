"""Pick random stretches of the source episodes that nobody turned into a Short.

The Shorts in shorts_dataset.csv are moments someone chose to clip. To learn
*which* moments are worth clipping, the model also needs moments that were not
chosen. For every source episode we sample NEG_PER_CLIP stretches per pure
clip (at least MIN_PER_SOURCE), with:

  - lengths drawn from the real clips, so length alone gives nothing away
  - start/end on transcript snippet boundaries, like a real cut (not mid-word)
  - no overlap with any known clipped moment (+- GAP seconds), including
    candidates that were not pure clips: those moments were still chosen
  - no intro (first SKIP_START s) or outro (last SKIP_END s)

Rerunning after new Shorts were added keeps the existing segments and only tops
up each episode (old segments that overlap a newly found Short are dropped).

Writes negatives.csv: segment_id, source_video_id, source_type, label
("unclipped"), transcript, start_sec, end_sec, duration_sec.
Embed them with: python embed_segments.py --negatives

Usage: python sample_negatives.py
"""
import csv
import json
import random
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
NEG_PER_CLIP = 2
MIN_PER_SOURCE = 4
GAP = 30
SKIP_START = 240
SKIP_END = 120
TRIES = 2000
SEED = 7


def load_snips(sid):
    for p in (HERE / "transcripts" / f"{sid}.json", HERE / "transcripts" / "whisper" / f"{sid}.json"):
        if p.exists():
            return json.loads(p.read_text())
    return None


def clipped_moments():
    """(source, start, end) of every moment that some Short was cut from."""
    out = []
    for path in ("shorts_dataset.csv", "candidate_shorts.csv"):
        for r in csv.DictReader(open(HERE / path)):
            segs = r.get("segments") or (f"{r['start_sec']}-{r['end_sec']}" if r.get("start_sec") else "")
            for s in filter(None, segs.split(";")):
                a, b = map(float, s.split("-"))
                out.append((r["source_video_id"], a, b))
    return out


def sample(snips, n, lengths, blocked, rng):
    end_of_episode = snips[-1]["start"] + snips[-1]["duration"]
    starts = [i for i, s in enumerate(snips) if SKIP_START <= s["start"] < end_of_episode - SKIP_END]
    taken, out = list(blocked), []
    for _ in range(TRIES):
        if len(out) >= n or not starts:
            break
        i, want = rng.choice(starts), rng.choice(lengths)
        a = snips[i]["start"]
        j = i
        while j + 1 < len(snips) and snips[j]["start"] + snips[j]["duration"] - a < want:
            j += 1
        b = snips[j]["start"] + snips[j]["duration"]
        if b > end_of_episode - SKIP_END or abs((b - a) - want) > max(8, want * 0.3):
            continue
        if any(a < y + GAP and b > x - GAP for x, y in taken):
            continue
        taken.append((a, b))
        out.append((round(a, 2), round(b, 2), " ".join(s["text"].replace("\n", " ") for s in snips[i:j + 1])))
    return out


def main():
    rng = random.Random(SEED)
    rows = [r for r in csv.DictReader(open(HERE / "shorts_dataset.csv")) if r["pure_clip"] == "yes" and r["start_sec"]]
    lengths = [float(r["end_sec"]) - float(r["start_sec"]) for r in rows]
    per_source = Counter(r["source_video_id"] for r in rows)
    kind = {r["source_video_id"]: r["source_type"] for r in rows}
    moments = clipped_moments()
    # keep earlier segments (their embeddings exist already), unless a newly found
    # Short turned out to be cut from that stretch
    old = list(csv.DictReader(open(HERE / "negatives.csv"))) if (HERE / "negatives.csv").exists() else []
    out = [r for r in old if not any(s == r["source_video_id"] and float(r["start_sec"]) < b + GAP
                                     and float(r["end_sec"]) > a - GAP for s, a, b in moments)]
    if len(out) < len(old):
        print(f"dropped {len(old) - len(out)} old segments that overlap a newly found Short")
    for sid, n_clips in per_source.items():
        n = max(MIN_PER_SOURCE, NEG_PER_CLIP * n_clips) - sum(r["source_video_id"] == sid for r in out)
        if n <= 0:
            continue
        snips = load_snips(sid)
        if not snips:
            print(f"{sid}: no transcript, skipped")
            continue
        blocked = [(a, b) for s, a, b in moments if s == sid] + \
                  [(float(r["start_sec"]), float(r["end_sec"])) for r in out if r["source_video_id"] == sid]
        got = sample(snips, n, lengths, blocked, rng)
        print(f"{sid}: +{len(got)}/{n}")
        for a, b, text in got:
            out.append({"segment_id": f"neg_{sid}_{int(a)}", "source_video_id": sid, "source_type": kind[sid],
                        "label": "unclipped", "transcript": text, "start_sec": a, "end_sec": b,
                        "duration_sec": round(b - a, 1)})
    with open(HERE / "negatives.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"wrote {len(out)} unclipped segments from {len(per_source)} episodes")


if __name__ == "__main__":
    main()
