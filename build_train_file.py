"""Put the whole dataset for route B (fine-tuning your own LLM) in one file.

One line per episode in llm_dataset/all.jsonl, in the chat format mlx-lm (and
most fine-tune tools) read:
  messages   system   = the same instruction ChatGPT got (llm_pick.SYSTEM)
             user     = the transcript with timestamps (llm_pick.transcript_text)
             assistant= ChatGPT's 20 moments as JSON (the answer to learn), best first,
                        each with "rank" (1 = best). Best = ChatGPT's score combined with
                        the "Most replayed" heatmap (percentile of each, averaged) when the
                        episode has one, else ChatGPT's score alone. So the model learns,
                        from text only, what people actually replay; it never sees the
                        heatmap itself and works on episodes without one.
plus extra fields, which the trainer ignores but are handy for you:
  video_id, title, group, transcript_tokens (rough: words x 1.3),
  real_clips  [[start, end], ...] the real clips from shorts_dataset.csv (for testing)
  heatmap     true/false whether the episode has a "Most replayed" heatmap

For reading (not for training) also llm_dataset/overview.csv: one row per
moment, with episode, time, ChatGPT's title / reason / scores, the spoken text,
whether it overlaps a real clip (and that Short's views and channel) and its "Most replayed" value (0-1).

Also writes llm_dataset/train.jsonl and valid.jsonl (90/10, fixed split) because
mlx-lm wants a folder with those two files, and the same split ranked by ChatGPT
alone in llm_dataset/chatgpt_only/ (to compare the two).

Usage: python build_train_file.py
"""
import csv
import json
import random
from pathlib import Path

import numpy as np

import llm_pick as lp
import suggest_clips as sc

HERE = Path(__file__).parent
OUT = HERE / "llm_dataset"


def main():
    real_by, views_by = {}, {}
    for r in csv.DictReader(open(HERE / "shorts_dataset.csv")):
        if r["pure_clip"] == "yes" and r["start_sec"]:
            real_by.setdefault(r["source_video_id"], []).append([float(r["start_sec"]), float(r["end_sec"])])
            views_by.setdefault(r["source_video_id"], []).append(
                (float(r["start_sec"]), float(r["end_sec"]), int(float(r["views"] or 0)), r["channel"]))
    rows, table = [], []
    for r in csv.DictReader(open(HERE / "episodes.csv")):
        vid = r["video_id"]
        pick = lp.OUT / f"{vid}.json"
        if not pick.exists():
            continue
        moments = json.loads(pick.read_text())["moments"]
        snips = sc.transcript(vid)
        text = lp.transcript_text(snips)
        hp = HERE / "heatmaps" / f"{vid}.json"
        heat = json.loads(hp.read_text()) if hp.exists() else []
        llm = np.array([m["overall"] + sum(m[c] for c in lp.CRITERIA[:-1]) / 100 for m in moments])
        hv = np.array([sc.heat_mean(heat, m["start_sec"], m["end_sec"]) for m in moments]) if heat else None
        answers = {}
        for name, score in [("heat", (sc.pct(llm) + sc.pct(hv)) / 2 if heat else sc.pct(llm)), ("chatgpt", sc.pct(llm))]:
            order = np.argsort(-score, kind="stable")
            answers[name] = json.dumps({"moments": [
                {"rank": n, **{k: moments[i][k] for k in ("start_sec", "end_sec", "title", "why", *lp.CRITERIA)}}
                for n, i in enumerate(order, 1)]}, ensure_ascii=False)
        moments = [moments[i] for i in np.argsort(-((sc.pct(llm) + sc.pct(hv)) / 2 if heat else sc.pct(llm)), kind="stable")]
        for rank, m in enumerate(moments, 1):
            a, b = m["start_sec"], m["end_sec"]
            table.append({"rank": rank, "video_id": vid, "episode": r.get("title", ""), "start": sc.fmt(a), "end": sc.fmt(b),
                          "duration_sec": round(b - a), "title": m["title"], "why": m["why"],
                          **{c: m[c] for c in lp.CRITERIA},
                          "real_clip": "yes" if any(x < b and y > a for x, y in real_by.get(vid, [])) else "",
                          "real_clip_views": max([v for x, y, v, _ in views_by.get(vid, []) if x < b and y > a] or [""]),
                          "real_clip_channel": next((ch for x, y, v, ch in sorted(views_by.get(vid, []), key=lambda t: -t[2])
                                                     if x < b and y > a), ""),
                          "most_replayed": round(sc.heat_mean(heat, a, b), 2) if heat else "",
                          "text": " ".join(x["text"].replace("\n", " ").strip() for x in snips
                                           if x["start"] < b and x["start"] + x["duration"] > a),
                          "url": f"https://www.youtube.com/watch?v={vid}&t={int(a)}s"})
        rows.append({
            "messages": [{"role": "system", "content": lp.SYSTEM},
                         {"role": "user", "content": text},
                         {"role": "assistant", "content": answers["heat"]}],
            "chatgpt_only_answer": answers["chatgpt"],
            "video_id": vid, "title": r.get("title", ""), "group": r.get("group", ""),
            "transcript_tokens": int(len(text.split()) * 1.3),
            "real_clips": real_by.get(vid, []),
            "heatmap": bool(heat),
        })
    OUT.mkdir(exist_ok=True)
    write = lambda name, rs: (OUT / name).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rs))
    write("all.jsonl", rows)
    with open(OUT / "overview.csv", "w", newline="", encoding="utf-8-sig") as f:  # -sig: Excel/Numbers read accents right
        first = ["video_id", "rank", "episode", "start", "end", "real_clip", "real_clip_views", "real_clip_channel", "title"]
        w = csv.DictWriter(f, fieldnames=first + [k for k in table[0] if k not in first])
        w.writeheader()
        w.writerows(table)
    shuffled = rows[:]
    random.Random(0).shuffle(shuffled)
    n_valid = max(1, len(rows) // 10)
    write("valid.jsonl", shuffled[:n_valid])
    write("train.jsonl", shuffled[n_valid:])
    (OUT / "chatgpt_only").mkdir(exist_ok=True)
    alt = lambda rs: [{**x, "messages": x["messages"][:2] + [{"role": "assistant", "content": x["chatgpt_only_answer"]}]}
                      for x in rs]
    write("chatgpt_only/valid.jsonl", alt(shuffled[:n_valid]))
    write("chatgpt_only/train.jsonl", alt(shuffled[n_valid:]))
    toks = sorted(x["transcript_tokens"] for x in rows)
    print(f"{len(rows)} episodes -> {OUT}/all.jsonl (train {len(rows) - n_valid}, valid {n_valid})")
    print(f"{len(table)} moments -> {OUT}/overview.csv")
    print(f"transcript length in tokens: median {toks[len(toks) // 2]:,}, max {toks[-1]:,}")


if __name__ == "__main__":
    main()
