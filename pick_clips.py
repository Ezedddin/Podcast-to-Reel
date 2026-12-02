"""Prototype, part 1: pick the moments to clip from an episode (transcript based).

  1. transcript: cached YouTube captions or local Whisper (no video needed)
  2. ChatGPT (llm_pick.py) reads the whole transcript and proposes 20 moments
     with scores for emotional / story / informative / hook / standalone / overall
  3. YouTube's "Most replayed" heatmap, if the episode has one
  4. final score = percentile of ChatGPT's score + percentile of the heatmap
     (ChatGPT alone if there is no heatmap); the top N that do not overlap

On 5 held-out test episodes this found 22 of 50 real clips (ChatGPT alone 20,
heatmap alone 21, our own embedding model 16, random 11).

--local: no ChatGPT/API. Our own distilled model (distill.py, models/distill.joblib)
scores every candidate window of the transcript instead; final score =
percentile of its ChatGPT-imitating head + percentile of the real heatmap (or of
its own heatmap-imitating head if the episode has none). Held out on 51 episodes:
2.00 real clips per top 10 with heatmap (ChatGPT + heatmap 1.90), 1.65 without
(ChatGPT alone 1.76). No titles or reasons in this mode; the title column holds
the opening words.

Sponsor reads / ads (ads.py: promo codes, "dot com slash", betting disclaimers ...)
are never picked, in either mode.

Start/end snap to whole transcript lines, so a clip never ends mid-line.
Output: printed list + clips/{id}.csv (rank, start/end, title, why, scores,
text, link that opens YouTube at the moment); --local writes clips/{id}_local.csv, --picks clips/{id}_llm.csv. Part 2 (cutting the video and
adding captions) will read that CSV.

--picks FILE.json: use moments from your own fine-tuned LLM instead of ChatGPT.
The file is what the model answered: {"moments": [{"start_sec", "end_sec",
"title", "why", "rank" (optional), scores (optional)}, ...]} - the format of
llm_dataset/train.jsonl. Its ranking (rank, else the scores, else file order)
is combined with the heatmap exactly as for ChatGPT.

Usage: python pick_clips.py VIDEO_ID_OR_URL [--top 10] [--local | --picks FILE.json]

choose() does the work and returns the rows; webapp.py uses it too.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import llm_pick as lp
import suggest_clips as sc
from ads import is_ad

HERE = Path(__file__).parent
OUT = HERE / "clips"


def video_id(arg):
    if "youtu.be/" in arg:
        return arg.split("youtu.be/")[1].split("?")[0]
    if "v=" in arg:
        return arg.split("v=")[1].split("&")[0]
    return arg.split("?")[0].rstrip("/").split("/")[-1]  # also /live/ID?si=..., /shorts/ID


def snap(snips, a, b):
    """Start at the line that contains a, end at the end of the line that contains b."""
    start = max([s["start"] for s in snips if s["start"] <= a + 0.5] or [a])
    ends = [s["start"] + s["duration"] for s in snips if s["start"] <= b]
    end = max(ends) if ends else b
    return round(start, 2), round(max(end, start + 1), 2)


def text_between(snips, a, b):
    return " ".join(s["text"].replace("\n", " ").strip() for s in snips if s["start"] < b and s["start"] + s["duration"] > a)


_local_model = {}


def heatmap(vid):
    """Most-replayed heatmap, cached in heatmaps/{id}.json."""
    p = HERE / "heatmaps" / f"{vid}.json"
    if p.exists():
        return json.loads(p.read_text())
    heat = sc.heatmap(vid)
    if heat:
        p.parent.mkdir(exist_ok=True)
        p.write_text(json.dumps(heat))
    return heat


def local_moments(vid, snips, heat):
    """Our own model: score every candidate window, keep the best (spaced) ones as moments."""
    import joblib
    import distill as ds
    if not _local_model:
        _local_model["m"] = joblib.load(ds.MODEL_OUT)
    model = _local_model["m"]
    cands = sc.candidates(snips)
    a = np.array([c[0] for c in cands]); b = np.array([c[1] for c in cands])
    X = ds.window_features(cands)
    pg, ph = ds.predict(model["gpt"], X), ds.predict(model["heat"], X)
    hv = np.array([sc.heat_mean(heat, x, y) for x, y in zip(a, b)]) if heat else None
    score = (sc.pct(pg) + (sc.pct(hv) if heat else sc.pct(ph))) / 2
    score[[is_ad(c[2]) for c in cands]] = -1  # never pick sponsor reads
    own = sc.pct(pg)
    moments = []
    for i in ds.nms(a, b, score, n=60):
        if score[i] < 0:
            break
        moments.append({"start_sec": float(a[i]), "end_sec": float(b[i]),
                        "title": " ".join(cands[i][2].split()[:10]) + " ...", "why": "",
                        "score": round(float(score[i]), 3), "own_model": round(float(own[i]), 3),
                        "most_replayed": None if hv is None else round(float(hv[i]), 2)})
    return moments


def llm_moments(data, snips, heat, own_llm):
    """Moments from ChatGPT or your own LLM, combined with the heatmap."""
    moments = data["moments"]
    for n, m in enumerate(moments):  # own LLM may leave out scores: rank, else file order
        m.setdefault("overall", 0)
        for c in lp.CRITERIA:
            m.setdefault(c, "")
        m.setdefault("why", "")
        m.setdefault("title", "")
        m["_rank"] = m.get("rank", n + 1)
    for m in moments:
        m["start_sec"], m["end_sec"] = snap(snips, float(m["start_sec"]), float(m["end_sec"]))
    moments = [m for m in moments if not is_ad(text_between(snips, m["start_sec"], m["end_sec"]))]
    if not moments:
        return []
    if own_llm and any("rank" in m for m in moments) or all(m["overall"] == 0 for m in moments):
        llm = np.array([-m["_rank"] for m in moments], float)  # the model's own order
    else:
        llm = np.array([m["overall"] + sum(m[c] for c in lp.CRITERIA[:-1]) / 100 for m in moments])  # ties: other scores
    if heat:
        hv = np.array([sc.heat_mean(heat, m["start_sec"], m["end_sec"]) for m in moments])
        score = (sc.pct(llm) + sc.pct(hv)) / 2
    else:
        hv, score = np.full(len(moments), np.nan), sc.pct(llm)
    for m, s, h in zip(moments, score, hv):
        m["score"], m["most_replayed"] = round(float(s), 3), None if np.isnan(h) else round(float(h), 2)
    return sorted(moments, key=lambda m: -m["score"])


def choose(vid, mode="chatgpt", top=10, picks=None, status=print):
    """mode: "chatgpt" | "local" | "llm" (picks = your own LLM's JSON answer).
    Returns {"video_id", "mode", "model", "heatmap", "cached", "rows"}."""
    status("transcript ophalen")
    snips = sc.transcript(vid)
    status("heatmap ophalen")
    heat = heatmap(vid)
    cached = None
    if mode == "local":
        status("eigen model rekent")
        moments, model = local_moments(vid, snips, heat), "own model (distill.joblib)"
    else:
        if mode == "llm":
            data = picks if isinstance(picks, dict) else json.loads(Path(picks).read_text())
            model = data.get("model") or "own LLM"
        else:
            cached = (lp.OUT / f"{vid}.json").exists()
            status("ChatGPT leest de transcriptie" + ("" if cached else " (nieuwe API-call, kan minuten duren)"))
            data = lp.pick(vid, lp.client())
            model = data.get("model")
        moments = llm_moments(data, snips, heat, own_llm=mode == "llm")

    chosen = []
    for m in moments:  # best first; spacing re-checked after snapping
        if all(m["end_sec"] + sc.MIN_GAP <= x["start_sec"] or m["start_sec"] >= x["end_sec"] + sc.MIN_GAP for x in chosen):
            chosen.append(m)
        if len(chosen) == top:
            break
    rows = []
    for n, m in enumerate(chosen, 1):
        a, b = m["start_sec"], m["end_sec"]
        rows.append({"rank": n, "start_sec": a, "end_sec": b, "start": sc.fmt(a), "end": sc.fmt(b),
                     "duration_sec": round(b - a, 1), "title": m["title"], "why": m["why"], "score": m["score"],
                     **{c: m.get(c, "") for c in lp.CRITERIA}, "own_model": m.get("own_model", ""),
                     "most_replayed": m["most_replayed"], "text": text_between(snips, a, b),
                     "url": f"https://www.youtube.com/watch?v={vid}&t={int(a)}s"})
    duration = max((s["start"] + s["duration"] for s in snips), default=0)
    return {"video_id": vid, "mode": mode, "model": model, "heatmap": bool(heat), "cached": cached,
            "duration_sec": round(duration, 1), "heat": heat, "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--local", action="store_true", help="own model, no ChatGPT")
    ap.add_argument("--picks", help="JSON answer of your own fine-tuned LLM")
    args = ap.parse_args()
    vid = video_id(args.video)
    mode = "local" if args.local else "llm" if args.picks else "chatgpt"
    res = choose(vid, mode, args.top, args.picks, status=lambda s: None)
    print(f"Top {len(res['rows'])} moments for {vid}  ({res['model']}; heatmap "
          f"{'used' if res['heatmap'] else 'not available'})\n")
    for r in res["rows"]:
        print(f"{r['rank']:2}. {r['start']}-{r['end']} ({r['duration_sec']:.0f}s)  {r['title']}")
        if mode == "local":
            print(f"    score {r['score']:.2f} | own model {r['own_model']:.2f} | most replayed {r['most_replayed']}")
        else:
            print(f"    score {r['score']:.2f} | overall {r['overall']} (emotional {r['emotional']}, story {r['story']}, "
                  f"informative {r['informative']}, hook {r['hook']}) | most replayed {r['most_replayed']}")
            if r["why"]:
                print(f"    {r['why']}")
        print(f"    {r['url']}")
    if res["rows"]:
        save(vid, res["rows"], {"local": "_local", "llm": "_llm", "chatgpt": ""}[mode])


def save(vid, rows, suffix=""):
    OUT.mkdir(exist_ok=True)
    with open(OUT / f"{vid}{suffix}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nsaved {OUT / f'{vid}{suffix}.csv'}")


if __name__ == "__main__":
    main()
