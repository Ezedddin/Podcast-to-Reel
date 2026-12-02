"""Final test of your fine-tuned LLM (route B) against everything else, on the
20 test episodes of llm_chunks/split.json that no model trained on.

Input: the answers your model generated in Colab for llm_chunks/test.jsonl, one
JSON line per chunk:  {"video_id": ..., "chunk_start": ..., "chunk_end": ..., "output": "<model text>"}
(the notebook writes this file: test_outputs.jsonl). Several files = several models.

Per episode the moments of all chunks are merged: invalid JSON or impossible
times are dropped (and counted), overlapping moments keep the highest score,
times snap to whole transcript lines, sponsor reads are removed (ads.py), and
the top 10 that are 20 s apart are taken. Exactly the same steps as
pick_clips.py, so the comparison is fair. Score: real clips (shorts_dataset.csv)
hit in the top 10, average per episode, also with the "Most replayed" heatmap
combined (for the episodes that have one).

Baselines on the same 20 episodes:
  random           random candidate windows (average of 50 draws)
  heatmap          "Most replayed" alone
  chatgpt          ChatGPT (the teacher), alone and + heatmap
  own model        distill.py retrained WITHOUT the test episodes, alone and + heatmap

It also writes, per model, llm_chunks/picks/{model}/{video_id}.json in the
format of pick_clips.py --picks and the web app's "Eigen LLM" upload.

Usage: python eval_finetune.py test_outputs.jsonl [more_outputs.jsonl ...]
       python eval_finetune.py --baselines        (only the baselines)
"""
import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

import pick_clips as pc
import suggest_clips as sc
from ads import is_ad

HERE = Path(__file__).parent
DATA = HERE / "llm_chunks"
TOP = 10


def load_real():
    real = {}
    for r in csv.DictReader(open(HERE / "shorts_dataset.csv")):
        if r["pure_clip"] == "yes" and r["start_sec"]:
            real.setdefault(r["source_video_id"], []).append((float(r["start_sec"]), float(r["end_sec"])))
    return real


def hits(rows, real):
    return sum(any(x < r["end_sec"] and y > r["start_sec"] for x, y in real) for r in rows)


def spaced(moments, n=TOP):
    """Best first -> the first n that keep MIN_GAP seconds apart."""
    out = []
    for m in moments:
        if all(m["end_sec"] + sc.MIN_GAP <= x["start_sec"] or m["start_sec"] >= x["end_sec"] + sc.MIN_GAP for x in out):
            out.append(m)
        if len(out) == n:
            break
    return out


def parse(text):
    """The model's text -> list of moments, or None if it is not usable JSON."""
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    start = text.find("{")
    for end in range(len(text), start, -1):  # tolerate text after the JSON
        try:
            data = json.loads(text[start:end])
            return data.get("moments") if isinstance(data, dict) else None
        except json.JSONDecodeError:
            continue
    return None


def model_moments(lines):
    """Chunk answers of one episode -> (moments best first, counts of problems)."""
    bad = {"invalid_json": 0, "bad_times": 0}
    moms = []
    for ln in lines:
        got = parse(ln["output"])
        if got is None:
            bad["invalid_json"] += 1
            continue
        for m in got:
            try:
                a, b, s = float(m["start_sec"]), float(m["end_sec"]), float(m.get("score", 5))
            except (KeyError, TypeError, ValueError):
                bad["bad_times"] += 1
                continue
            if not (ln["chunk_start"] - 5 <= a < b <= ln["chunk_end"] + 30 and 10 <= b - a <= 180):
                bad["bad_times"] += 1
                continue
            moms.append({"start_sec": a, "end_sec": b, "score": s,
                         "title": str(m.get("title", "")), "why": str(m.get("why", ""))})
    moms.sort(key=lambda m: -m["score"])
    merged = []  # the same moment from two overlapping chunks: keep the best
    for m in moms:
        if not any(m["start_sec"] < x["end_sec"] and m["end_sec"] > x["start_sec"] for x in merged):
            merged.append(m)
    return merged, bad


def finetuned_rows(moments, snips, heat):
    data = {"moments": [{**m, "rank": i} for i, m in enumerate(moments, 1)]}
    alone = spaced(pc.llm_moments(json.loads(json.dumps(data)), snips, [], own_llm=True))
    with_heat = spaced(pc.llm_moments(json.loads(json.dumps(data)), snips, heat, own_llm=True)) if heat else alone
    return alone, with_heat


def baselines(test, real):
    """{name: {video_id: hits}} for random, heatmap, chatgpt, own model."""
    import distill as ds
    split = json.loads((DATA / "split.json").read_text())
    train_eps = []
    for vid in split["train"] + split["valid"]:
        e = ds.episode(vid)
        e["X"] = e["X"].astype(np.float16)
        train_eps.append(e)
    own = ds.fit(train_eps)  # never saw a test episode
    del train_eps

    res = {k: {} for k in ("random", "heatmap", "chatgpt", "chatgpt + heatmap", "own model", "own model + heatmap")}
    rng = np.random.default_rng(0)
    for vid in test:
        snips, heat = sc.transcript(vid), pc.heatmap(vid)
        cands = sc.candidates(snips)
        a = np.array([c[0] for c in cands]); b = np.array([c[1] for c in cands])
        ad = np.array([is_ad(c[2]) for c in cands])
        as_rows = lambda idx: [{"start_sec": a[i], "end_sec": b[i]} for i in idx]
        top = lambda score: as_rows(ds.nms(a, b, np.where(ad, -9, score)))
        r = real.get(vid, [])
        res["random"][vid] = np.mean([hits(top(rng.random(len(a))), r) for _ in range(50)])
        if heat:
            hv = np.array([sc.heat_mean(heat, x, y) for x, y in zip(a, b)])
            res["heatmap"][vid] = hits(top(hv), r)
        data = json.loads((pc.lp.OUT / f"{vid}.json").read_text())
        res["chatgpt"][vid] = hits(spaced(pc.llm_moments(json.loads(json.dumps(data)), snips, [], False)), r)
        res["chatgpt + heatmap"][vid] = hits(spaced(pc.llm_moments(json.loads(json.dumps(data)), snips, heat, False)), r) \
            if heat else res["chatgpt"][vid]
        e = ds.episode(vid)
        pg, ph = ds.predict(own["gpt"], e["X"]), ds.predict(own["heat"], e["X"])
        res["own model"][vid] = hits(top(sc.pct(pg) + sc.pct(ph)), r)
        res["own model + heatmap"][vid] = hits(top(sc.pct(pg) + sc.pct(hv)), r) if heat else res["own model"][vid]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outputs", nargs="*", help="test_outputs.jsonl from the notebook")
    ap.add_argument("--baselines", action="store_true")
    args = ap.parse_args()
    split = json.loads((DATA / "split.json").read_text())
    test, real = split["test"], load_real()
    n_chunks = sum(1 for _ in open(DATA / "test.jsonl"))

    results, notes = {}, []
    for path in args.outputs:
        name = Path(path).stem
        lines = [json.loads(x) for x in open(path) if x.strip()]
        by_vid = {}
        for ln in lines:
            by_vid.setdefault(ln["video_id"], []).append(ln)
        missing = [v for v in test if v not in by_vid]
        alone, heated, bad = {}, {}, {"invalid_json": 0, "bad_times": 0}
        out_dir = DATA / "picks" / name
        out_dir.mkdir(parents=True, exist_ok=True)
        for vid in test:
            if vid not in by_vid:
                continue
            moms, b = model_moments(by_vid[vid])
            for k in bad:
                bad[k] += b[k]
            snips, heat = sc.transcript(vid), pc.heatmap(vid)
            ra, rh = finetuned_rows(moms, snips, heat)
            alone[vid], heated[vid] = hits(ra, real.get(vid, [])), hits(rh, real.get(vid, []))
            (out_dir / f"{vid}.json").write_text(json.dumps(
                {"model": f"fine-tuned ({name})", "moments": [{**m, "rank": i} for i, m in enumerate(moms, 1)]},
                indent=1, ensure_ascii=False))
        results[f"{name}"] = alone
        results[f"{name} + heatmap"] = heated
        notes.append(f"{name}: {len(lines)} of {n_chunks} test chunks answered; {bad['invalid_json']} invalid JSON, "
                     f"{bad['bad_times']} moments with impossible times dropped"
                     + (f"; MISSING episodes: {', '.join(missing)}" if missing else "")
                     + f"; picks in {out_dir.relative_to(HERE)}/")

    if args.baselines or args.outputs:
        print("baselines (own model retrained without the test episodes) ...", flush=True)
        results = {**baselines(test, real), **results}

    print(f"\nreal clips hit in the top {TOP}, {len(test)} test episodes (no model trained on them), average per episode:")
    for name, per in results.items():
        v = [per[x] for x in test if x in per]
        print(f"  {name:<34} {np.mean(v):.2f}   ({sum(v):.0f} of {len(v) * TOP})" + (
            f"   [{len(v)} episodes with heatmap]" if name == "heatmap" else ""))
    for n in notes:
        print("  " + n)
    print("\nnote: with 20 episodes a difference below ~0.3 is within the noise.")


if __name__ == "__main__":
    main()
