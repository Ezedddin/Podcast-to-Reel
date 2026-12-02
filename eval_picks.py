"""Evaluate the clip pickers on every episode built by build_llm_set.py.

A. dataset episodes (real clips known): of the top 10 moments, how many overlap
   a real pure clip, for
     random        random non-overlapping moments (average of 200 draws)
     heatmap       highest average "Most replayed" value
     chatgpt       ChatGPT's overall score (pick_clips.py without heatmap)
     chatgpt+heat  ChatGPT's 20 moments re-ranked with the heatmap (pick_clips.py)
B. all episodes with a heatmap: average heatmap percentile of ChatGPT's top 10
   (does ChatGPT pick what viewers rewatch? 0.5 = no better than random)

Usage: python eval_picks.py
"""
import csv
import json
from pathlib import Path

import numpy as np

import llm_pick as lp
import suggest_clips as sc

HERE = Path(__file__).parent
TOP = 10


def nms(moments, key, n=TOP):
    out = []
    for m in sorted(moments, key=lambda m: -m[key]):
        if all(m["b"] + sc.MIN_GAP <= x["a"] or m["a"] >= x["b"] + sc.MIN_GAP for x in out):
            out.append(m)
        if len(out) == n:
            break
    return out


def main():
    reg = [r for r in csv.DictReader(open(HERE / "episodes.csv"))
           if (lp.OUT / f"{r['video_id']}.json").exists()]
    real_by = {}
    for r in csv.DictReader(open(HERE / "shorts_dataset.csv")):
        if r["pure_clip"] == "yes" and r["start_sec"]:
            real_by.setdefault(r["source_video_id"], []).append((float(r["start_sec"]), float(r["end_sec"])))
    rng = np.random.default_rng(0)
    totals = {k: [] for k in ("random", "heatmap", "chatgpt", "chatgpt+heat")}
    heat_pct = {"chatgpt": [], "random": []}
    n_heat = 0
    for r in reg:
        vid = r["video_id"]
        heat = json.loads((HERE / "heatmaps" / f"{vid}.json").read_text()) if (HERE / "heatmaps" / f"{vid}.json").exists() else []
        gpt = [{"a": m["start_sec"], "b": m["end_sec"],
                "llm": m["overall"] + sum(m[c] for c in lp.CRITERIA[:-1]) / 100}
               for m in json.loads((lp.OUT / f"{vid}.json").read_text())["moments"]]
        cands = [{"a": a, "b": b} for a, b, _ in sc.candidates(sc.transcript(vid))]
        if heat:
            n_heat += 1
            for c in cands:
                c["heat"] = sc.heat_mean(heat, c["a"], c["b"])
            for m in gpt:
                m["heat"] = sc.heat_mean(heat, m["a"], m["b"])
            ref = np.array([c["heat"] for c in cands])
            pct_of = lambda h: (ref < h).mean()
            heat_pct["chatgpt"].append(np.mean([pct_of(m["heat"]) for m in nms(gpt, "llm")]))
            for c in cands:
                c["rand"] = rng.random()
            heat_pct["random"].append(np.mean([pct_of(c["heat"]) for c in nms(cands, "rand")]))
        real = real_by.get(vid)
        if r["group"] != "dataset" or not real:
            continue
        hits = lambda ms: sum(any(m["a"] < y and m["b"] > x for x, y in real) for m in ms)
        rand = []
        for _ in range(200):
            for c in cands:
                c["rand"] = rng.random()
            rand.append(hits(nms(cands, "rand")))
        totals["random"].append(np.mean(rand))
        totals["chatgpt"].append(hits(nms(gpt, "llm")))
        if heat:
            totals["heatmap"].append(hits(nms(cands, "heat")))
            lp_, hp = sc.pct(np.array([m["llm"] for m in gpt])), sc.pct(np.array([m["heat"] for m in gpt]))
            for m, x in zip(gpt, (lp_ + hp) / 2):
                m["mix"] = x
            totals["chatgpt+heat"].append(hits(nms(gpt, "mix")))
        else:
            totals["heatmap"].append(np.nan)
            totals["chatgpt+heat"].append(hits(nms(gpt, "llm")))

    n = len(totals["random"])
    print(f"A. {n} dataset episodes with real clips: real clips hit in the top {TOP} (average per episode)")
    for k, v in totals.items():
        v = np.array(v, float)
        print(f"  {k:<13} {np.nanmean(v):.2f} per episode   ({np.nansum(v):.0f} of {np.sum(~np.isnan(v)) * TOP})")
    print(f"\nB. {n_heat} episodes with a heatmap: average heatmap percentile of the top {TOP} "
          f"(0.5 = random, 1.0 = the most rewatched moments)")
    for k, v in heat_pct.items():
        print(f"  {k:<13} {np.mean(v):.2f}")


if __name__ == "__main__":
    main()
