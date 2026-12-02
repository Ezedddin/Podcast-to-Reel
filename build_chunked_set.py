"""Route B dataset, cut into chunks that fit a GPU (Google Colab / mlx-lm).

Whole episodes are ~29k tokens (median) and up to ~96k: too long to fine-tune a
small LLM on (and longer than Qwen2.5's 32k context). So every episode is cut
into overlapping chunks of CHUNK_SEC seconds (STEP_SEC apart, so a moment of up
to CHUNK_SEC - STEP_SEC seconds always fits completely inside some chunk).

One training example per chunk:
  system     the task (SYSTEM below)
  user       that chunk's transcript lines "[seconds] text"
  assistant  {"moments": [...]}: the moments of the teacher that lie completely
             inside the chunk, best first, each with
               start_sec, end_sec  (seconds of the whole episode)
               score  1-10: how strong the moment is compared with the whole
                      episode (teacher rank 1 = 10, last = 1), so moments from
                      different chunks can be ranked against each other
               title, why
             Chunks without a good moment get {"moments": []}.
Teacher = ChatGPT's 20 moments ranked by ChatGPT's score combined with the "Most
replayed" heatmap (same as build_train_file.py), so the model learns from text
what people actually replay.

Split by EPISODE (never chunks of one episode in two parts), fixed seed:
  test   N_TEST episodes that have real clips (shorts_dataset.csv): the final,
         once-only comparison (eval_finetune.py)
  valid  N_VALID episodes: watch the loss during training
  train  the rest

Writes llm_chunks/
  train.jsonl, valid.jsonl   {"messages": [...]} per chunk (what the trainer reads)
  test.jsonl                 the same for the test chunks + video_id, chunk_start/end
                             (generate an answer for every line, then score)
  split.json                 which episode is in which part
  stats.txt                  sizes and token lengths

Usage: python build_chunked_set.py
"""
import csv
import json
import random
from pathlib import Path

import numpy as np

import llm_pick as lp
import suggest_clips as sc

HERE = Path(__file__).parent
OUT = HERE / "llm_chunks"
CHUNK_SEC = 15 * 60
STEP_SEC = 12.5 * 60        # 2.5 min overlap: every moment up to 150 s fits in a chunk
N_TEST, N_VALID = 20, 8
SEED = 42
CHARS_PER_TOKEN = 3.6       # rough for English with the Qwen tokenizer; the notebook prints exact counts

SYSTEM = """You select moments from a part of a long podcast, debate or interview that an independent \
clip channel would cut into a 20-90 second vertical Short (TikTok / YouTube Shorts / Reels).

A strong moment: makes viewers feel something (emotional), or tells a story with a clear arc, or gives \
surprising / useful information; it opens with a hook in the first seconds, and it can be understood \
without the rest of the episode. It starts at the beginning of a thought and ends at a natural \
conclusion or punchline, not mid-sentence. Ignore intros, outros, sponsor reads and housekeeping.

You get about 15 minutes of the transcript as lines "[seconds] text". Return the strong moments in this \
part as JSON {"moments": [...]}, best first, not overlapping, usually 0 to 4 (an empty list if there is \
none). Each moment: start_sec and end_sec (use the timestamps of the lines), score from 1 to 10 \
(how strong it is compared with the best moments of a whole episode), a short title and why."""


def chunks(snips):
    """[(start, end, snips_in_chunk), ...] covering the whole transcript."""
    if not snips:
        return []
    end = max(s["start"] + s["duration"] for s in snips)
    out, a = [], 0.0
    while True:
        b = a + CHUNK_SEC
        part = [s for s in snips if a <= s["start"] < b]
        if part:
            out.append((a, min(b, end), part))
        if b >= end:
            break
        a += STEP_SEC
    return out


def prompt(part):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": lp.transcript_text(part)}]


def teacher(vid, heat):
    """ChatGPT's moments, best first (ChatGPT score + heatmap), with a 1-10 score from the rank."""
    moments = json.loads((lp.OUT / f"{vid}.json").read_text())["moments"]
    llm = np.array([m["overall"] + sum(m[c] for c in lp.CRITERIA[:-1]) / 100 for m in moments])
    if heat:
        hv = np.array([sc.heat_mean(heat, m["start_sec"], m["end_sec"]) for m in moments])
        llm = (sc.pct(llm) + sc.pct(hv)) / 2
    order = np.argsort(-llm, kind="stable")
    n = len(order)
    return [{"start_sec": moments[i]["start_sec"], "end_sec": moments[i]["end_sec"],
             "score": int(round(10 - 9 * r / max(n - 1, 1))),
             "title": moments[i]["title"], "why": moments[i]["why"]} for r, i in enumerate(order)]


def main():
    real = {}
    for r in csv.DictReader(open(HERE / "shorts_dataset.csv")):
        if r["pure_clip"] == "yes" and r["start_sec"]:
            real.setdefault(r["source_video_id"], []).append([float(r["start_sec"]), float(r["end_sec"])])
    eps = [r for r in csv.DictReader(open(HERE / "episodes.csv")) if (lp.OUT / f"{r['video_id']}.json").exists()]

    rng = random.Random(SEED)
    with_real = sorted(r["video_id"] for r in eps if real.get(r["video_id"]))
    test = set(rng.sample(with_real, N_TEST))
    rest = sorted(r["video_id"] for r in eps if r["video_id"] not in test)
    valid = set(rng.sample(rest, N_VALID))
    part_of = {r["video_id"]: "test" if r["video_id"] in test else "valid" if r["video_id"] in valid else "train"
               for r in eps}

    files = {"train": [], "valid": [], "test": []}
    lost, n_moments, lengths = 0, 0, []
    for r in eps:
        vid = r["video_id"]
        snips = sc.transcript(vid)
        hp = HERE / "heatmaps" / f"{vid}.json"
        heat = json.loads(hp.read_text()) if hp.exists() else []
        moms = teacher(vid, heat)
        placed = set()
        for a, b, part in chunks(snips):
            inside = [m for m in moms if m["start_sec"] >= a and m["end_sec"] <= b + 5]
            placed.update(id(m) for m in inside)
            ex = {"messages": prompt(part) + [
                {"role": "assistant", "content": json.dumps({"moments": inside}, ensure_ascii=False)}]}
            lengths.append(sum(len(m["content"]) for m in ex["messages"]) / CHARS_PER_TOKEN)
            if part_of[vid] == "test":
                ex.update(video_id=vid, chunk_start=a, chunk_end=b)
            files[part_of[vid]].append(ex)
        n_moments += len(moms)
        lost += sum(id(m) not in placed for m in moms)

    OUT.mkdir(exist_ok=True)
    for name, rows in files.items():
        if name == "train":
            random.Random(SEED).shuffle(rows)
        (OUT / f"{name}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))
    split = {k: sorted(v for v, p in part_of.items() if p == k) for k in ("train", "valid", "test")}
    (OUT / "split.json").write_text(json.dumps(split, indent=1))

    L = np.array(lengths)
    empty = sum(json.loads(x["messages"][2]["content"])["moments"] == [] for rows in files.values() for x in rows)
    stats = [
        f"episodes: train {len(split['train'])}, valid {len(split['valid'])}, test {len(split['test'])} "
        f"(all test episodes have real clips)",
        f"chunks:   train {len(files['train'])}, valid {len(files['valid'])}, test {len(files['test'])}; "
        f"{empty} without a moment",
        f"teacher moments that fit in no chunk (longer than the overlap): {lost} of {n_moments}",
        f"tokens per example (rough, chars/{CHARS_PER_TOKEN}): median {np.median(L):,.0f}, "
        f"p95 {np.percentile(L, 95):,.0f}, max {L.max():,.0f}",
    ]
    (OUT / "stats.txt").write_text("\n".join(stats) + "\n")
    print("\n".join(stats))


if __name__ == "__main__":
    main()
