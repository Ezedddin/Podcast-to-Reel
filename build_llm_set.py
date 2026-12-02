"""Build a larger set of episodes with ChatGPT picks and heatmaps.

For every episode: transcript (cached captions, else local Whisper), YouTube's
"Most replayed" heatmap (heatmaps/{id}.json) and ChatGPT's 20 moments
(llm_picks/{id}.json, llm_pick.py). Everything is cached, so the script can be
stopped and restarted. Episodes are registered in episodes.csv.

Two groups:
  dataset  the source episodes of shorts_dataset.csv: real clips are known,
           so these give the fair test (eval_picks.py)
  new      popular recent long episodes from CHANNELS (podcasts, debates,
           interviews): no clip labels, but heatmap + ChatGPT; training data
           for a later own model

Usage: python build_llm_set.py [--dataset] [--new] [--per-channel 4] [--discover-only] [--group dataset|new]
"""
import argparse
import csv
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import llm_pick as lp
import suggest_clips as sc

HERE = Path(__file__).parent
HEAT = HERE / "heatmaps"
REGISTRY = HERE / "episodes.csv"
MIN_DURATION = 40 * 60
WHISPER_TIMEOUT = 30 * 60  # per episode (download + Whisper)
MAX_WHISPER = 4.5 * 3600  # longer episodes hung local Whisper; skipped
MIN_VIEWS = 500_000
SCAN = 40            # most recent uploads looked at per channel
GPT_WORKERS = 4
CHANNELS = [
    ("podcast", "@joerogan"), ("podcast", "@TheoVon"), ("podcast", "@lexfridman"),
    ("podcast", "@TheDiaryOfACEO"), ("podcast", "@FlagrantPodcast"), ("podcast", "@PBDPodcast"),
    ("podcast", "@impaulsive"), ("podcast", "@hubermanlab"), ("podcast", "@ShawnRyanShow"),
    ("podcast", "@ChrisWillx"), ("podcast", "@ClubShayShay"), ("podcast", "@CallHerDaddy"),
    ("debate", "@jubilee"), ("debate", "@PiersMorganUncensored"), ("interview", "@TuckerCarlson"),
]


def run_json(args):
    p = subprocess.run([sys.executable, "-m", "yt_dlp", "-q", "--no-warnings", *args],
                       capture_output=True, text=True, timeout=600)
    return [json.loads(l) for l in p.stdout.splitlines() if l.strip()]


def discover(per_channel, known):
    out = []
    for kind, handle in CHANNELS:
        items = run_json(["--flat-playlist", "--playlist-items", f"1:{SCAN}", "-j",
                          f"https://www.youtube.com/{handle}/videos"])
        good = [i for i in items if (i.get("duration") or 0) >= MIN_DURATION and (i.get("view_count") or 0) >= MIN_VIEWS
                and i["id"] not in known]
        good.sort(key=lambda i: -(i.get("view_count") or 0))
        for i in good[:per_channel]:
            out.append({"video_id": i["id"], "group": "new", "source_type": kind, "channel": handle,
                        "title": i.get("title", ""), "duration_sec": int(i.get("duration") or 0),
                        "views": i.get("view_count") or ""})
        print(f"{handle}: {len(items)} scanned, {len(good)} long+popular, took {min(len(good), per_channel)}", flush=True)
    return out


def dataset_episodes():
    src = json.loads((HERE / "sources.json").read_text())
    rows = {}
    for r in csv.DictReader(open(HERE / "shorts_dataset.csv")):
        if r["pure_clip"] == "yes" and r["source_video_id"] not in rows:
            s = src.get(r["source_video_id"], {})
            rows[r["source_video_id"]] = {"video_id": r["source_video_id"], "group": "dataset",
                                          "source_type": r["source_type"], "channel": s.get("channel", ""),
                                          "title": s.get("title", ""), "duration_sec": s.get("duration_sec", ""),
                                          "views": s.get("views", "")}
    return list(rows.values())


def heatmap(vid):
    path = HEAT / f"{vid}.json"
    if not path.exists():
        HEAT.mkdir(exist_ok=True)
        path.write_text(json.dumps(sc.heatmap(vid)))
    return json.loads(path.read_text())


def load_registry():
    return list(csv.DictReader(open(REGISTRY))) if REGISTRY.exists() else []


def save_registry(rows):
    fields = ["video_id", "group", "source_type", "channel", "title", "duration_sec", "views", "status"]
    with open(REGISTRY, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", action="store_true")
    ap.add_argument("--new", action="store_true")
    ap.add_argument("--per-channel", type=int, default=4)
    ap.add_argument("--discover-only", action="store_true")
    ap.add_argument("--group", choices=["dataset", "new"], help="only process this group")
    args = ap.parse_args()

    reg = load_registry()
    known = {r["video_id"] for r in reg}
    add = []
    if args.dataset:
        add += [r for r in dataset_episodes() if r["video_id"] not in known]
    if args.new:
        add += discover(args.per_channel, known | {r["video_id"] for r in add} | {r["video_id"] for r in dataset_episodes()})
    reg += [dict(r, status="") for r in add]
    save_registry(reg)
    print(f"registry: {len(reg)} episodes ({len(add)} added)", flush=True)
    if args.discover_only:
        return

    todo = [r for r in reg if r["status"] != "done" and not r["status"].startswith("skipped") and (not args.group or r["group"] == args.group)]
    # 1. transcripts (local Whisper, one at a time) + heatmaps
    ready = []
    for k, r in enumerate(todo, 1):
        vid = r["video_id"]
        if r["group"] == "new" and float(r["duration_sec"] or 0) > MAX_WHISPER:
            r["status"] = "skipped: too long for local Whisper"
            print(f"[{k}/{len(todo)}] {vid} {r['status']}", flush=True)
            continue
        try:
            # own process with a time limit: local Whisper sometimes freezes
            subprocess.run([sys.executable, "-c", f"import suggest_clips as sc; sc.transcript({vid!r})"],
                           cwd=HERE, check=True, timeout=WHISPER_TIMEOUT, capture_output=True)
            h = heatmap(vid)
            ready.append(r)
            print(f"[{k}/{len(todo)}] {vid} transcript ok, heatmap {len(h)} points  {time.strftime('%H:%M')}", flush=True)
        except Exception as e:
            r["status"] = f"failed: {type(e).__name__} {str(e)[:60]}"
            print(f"[{k}/{len(todo)}] {vid} {r['status']}", flush=True)
        save_registry(reg)

    # 2. ChatGPT picks, a few in parallel
    cl = lp.client()

    def gpt(r):
        try:
            d = lp.pick(r["video_id"], cl)
            r["status"] = "done"
            return f"{r['video_id']} {len(d['moments'])} moments, tokens {d.get('input_tokens')}/{d.get('output_tokens')}"
        except Exception as e:
            r["status"] = f"failed: {type(e).__name__} {str(e)[:60]}"
            return f"{r['video_id']} {r['status']}"

    with ThreadPoolExecutor(GPT_WORKERS) as ex:
        for k, msg in enumerate(ex.map(gpt, ready), 1):
            print(f"GPT [{k}/{len(ready)}] {msg}", flush=True)
            save_registry(reg)
    save_registry(reg)
    tin = tout = 0
    for r in reg:
        p = lp.OUT / f"{r['video_id']}.json"
        if p.exists():
            d = json.loads(p.read_text())
            tin += d.get("input_tokens") or 0
            tout += d.get("output_tokens") or 0
    print(f"done: {sum(r['status'] == 'done' for r in reg)}/{len(reg)} episodes; "
          f"all ChatGPT calls so far: {tin:,} input + {tout:,} output tokens", flush=True)


if __name__ == "__main__":
    main()
