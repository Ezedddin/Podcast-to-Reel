"""Prototype: suggest the best moments to clip from a new episode.

Steps:
  1. transcript (cached YouTube captions or local Whisper) and the full video
     (source_cache.py, 360p)
  2. candidate moments: start on a transcript line, end on a line, lengths
     around CANDIDATE_LENGTHS seconds, skipping intro / outro
  3. the whole episode is embedded once (CLIP 1 frame/s, CLAP 10 s blocks,
     loudness), and every candidate takes the average over its own seconds;
     text features as in text_features.py
  4. two models trained on the dataset (logistic regression, as in
     train_baseline.py / train_ranking.py):
       clipworthy  "would a clip channel cut this?"   clips vs unclipped, all features
       good        "would it get views?"              label 1 vs 0, small features
                   (stats + traits + lexical: best within an episode)
     Stage 1 scores every candidate with a clipworthy model without the
     zero-shot traits (cheap); the top STAGE2 get traits and both models.
  5. YouTube's "Most replayed" heatmap (where viewers rewatch), if the episode
     has one: alone it found more real clips than the models (21 vs 15 of 50
     on 5 held-out episodes). Final score = weighted average of percentile
     ranks: clipworthy + good + heat_weight x heatmap (default 2: heatmap
     counts as much as both models together). It is also mixed into stage 1
     so replayed peaks are not dropped early. The top N that do not overlap
     are printed and saved to suggestions/{id}.csv (scores in {id}_scores.npz).

--holdout: if the episode is in the dataset, train without it and report how
many of its real clips were found (a fair test on an episode the model never saw).

Usage: python suggest_clips.py VIDEO_ID [--top 10] [--holdout] [--heat-weight 2]
"""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import embed_segments as es
import text_features as tf
import train_baseline as tb
from source_cache import source_file

HERE = Path(__file__).parent
CANDIDATE_LENGTHS = (25, 40, 55, 75)
START_STEP = 5         # seconds between candidate starts
SKIP_START, SKIP_END = 120, 60
STAGE2 = 150
MIN_GAP = 20           # seconds between two suggestions
SR, BLOCK = 48000, 10  # audio sample rate, CLAP block length (s)
ALL_KEYS = tb.SETS[:-1]
CHEAP_KEYS = [k for k in ALL_KEYS if k != "traits"]
SMALL_KEYS = ["stats", "traits", "lexical"]


# ---------- training ----------
def training_data(exclude=None):
    clips = [r for r in csv.DictReader(open(HERE / "shorts_dataset.csv"))
             if r["pure_clip"] == "yes" and (tb.EMB / f"{r['short_id']}.npz").exists()
             and (tb.TXT / f"{r['short_id']}.npz").exists() and r["source_video_id"] != exclude]
    negs = [r for r in csv.DictReader(open(HERE / "negatives.csv"))
            if (tb.EMB / f"{r['segment_id']}.npz").exists() and (tb.TXT / f"{r['segment_id']}.npz").exists()
            and r["source_video_id"] != exclude]
    return clips, negs


def fit(items, y, keys):
    X = np.stack([np.concatenate([it[k] for k in keys]) for it in items])
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000, class_weight="balanced")).fit(X, y)


def train(exclude=None):
    clips, negs = training_data(exclude)
    items = [tb.load(r["short_id"]) for r in clips] + [tb.load(r["segment_id"]) for r in negs]
    y = np.array([1] * len(clips) + [0] * len(negs))
    lab = [(it, int(r["label"])) for it, r in zip(items, clips) if r["label"] in ("0", "1")]
    print(f"trained on {len(clips)} clips, {len(negs)} unclipped, {len(lab)} labelled"
          + (f" (without {exclude})" if exclude else ""), flush=True)
    return {"cheap": fit(items, y, CHEAP_KEYS), "clipworthy": fit(items, y, ALL_KEYS),
            "good": fit([i for i, _ in lab], np.array([l for _, l in lab]), SMALL_KEYS)}


# ---------- episode ----------
def transcript(vid):
    p = HERE / "transcripts" / f"{vid}.json"
    if p.exists():
        return json.loads(p.read_text())
    import whisper_transcripts as wt
    return wt.get_transcript(vid)


def candidates(snips):
    end_ep = snips[-1]["start"] + snips[-1]["duration"]
    out, last = [], -1e9
    for i, s in enumerate(snips):
        a = s["start"]
        if a < SKIP_START or a > end_ep - SKIP_END or a - last < START_STEP:
            continue
        last = a
        for want in CANDIDATE_LENGTHS:
            j = i
            while j + 1 < len(snips) and snips[j]["start"] + snips[j]["duration"] - a < want:
                j += 1
            b = snips[j]["start"] + snips[j]["duration"]
            if b <= end_ep - SKIP_END and 0.8 * want <= b - a <= 1.3 * want:
                out.append((round(a, 2), round(b, 2), " ".join(x["text"].replace("\n", " ") for x in snips[i:j + 1])))
    return sorted(set(out))


def episode_frames(path, m):
    """CLIP embedding of 1 frame per second of the whole video, streamed through ffmpeg."""
    torch = m["torch"]
    w, h = 640, 360
    proc = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-i", str(path), "-vf", f"fps=1,scale={w}:{h}",
                             "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    out, batch = [], []
    while True:
        buf = proc.stdout.read(w * h * 3)
        if len(buf) < w * h * 3:
            break
        batch.append(np.frombuffer(buf, np.uint8).reshape(h, w, 3))
        if len(batch) == 64:
            out.append(_clip(batch, m, torch))
            batch = []
            if len(out) % 20 == 0:
                print(f"  frames {len(out) * 64}", flush=True)
    if batch:
        out.append(_clip(batch, m, torch))
    proc.wait()
    return np.concatenate(out)


def _clip(frames, m, torch):
    with torch.no_grad():
        inp = m["clip_p"](images=frames, return_tensors="pt").to(m["dev"])
        return torch.nn.functional.normalize(es._vec(m["clip"].get_image_features(**inp)), dim=-1).cpu().numpy()


def episode_audio(path, m):
    """CLAP embedding per 10 s block and loudness (rms, librosa defaults) of the whole episode."""
    import librosa
    torch = m["torch"]
    proc = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(SR),
                             "-f", "f32le", "-"], stdout=subprocess.PIPE)
    blocks, rms, pending = [], [], []
    while True:
        buf = proc.stdout.read(SR * BLOCK * 4)
        if not buf:
            break
        a = np.frombuffer(buf, np.float32).copy()
        rms.append(librosa.feature.rms(y=a)[0])
        if len(a) > SR:
            pending.append(a)
        if len(pending) == 16:
            blocks.append(_clap(pending, m, torch))
            pending = []
    if pending:
        blocks.append(_clap(pending, m, torch))
    proc.wait()
    return np.concatenate(blocks), rms


def _clap(windows, m, torch):
    with torch.no_grad():
        inp = m["clap_p"](audio=windows, sampling_rate=SR, return_tensors="pt").to(m["dev"])
        return torch.nn.functional.normalize(es._vec(m["clap"].get_audio_features(**inp)), dim=-1).cpu().numpy()


def segment_features(cands, frames, clap, rms):
    m = es.models()
    texts = [tf.clean(t) for _, _, t in cands]
    words = [t.split() for t in texts]
    emb = m["text"].encode([t or " " for _, _, t in cands], normalize_embeddings=True, batch_size=128)
    hooks = [" ".join(w[:tf.HOOK_WORDS]) for w in words]
    ends = [" ".join(w[-tf.HOOK_WORDS:]) for w in words]
    he = tf.models()["emb"].encode([x or " " for x in hooks + ends], normalize_embeddings=True, batch_size=128)
    rms = np.concatenate(rms)
    rps = len(rms) / max(len(frames), 1)  # loudness frames per second (frames = 1 per second)
    out = []
    for k, (a, b, raw) in enumerate(cands):
        fr = frames[int(a):max(int(np.ceil(b)), int(a) + 1)]
        bl = clap[int(a // BLOCK):max(int(np.ceil(b / BLOCK)), int(a // BLOCK) + 1)]
        r = rms[int(a * rps):max(int(b * rps), int(a * rps) + 1)]
        out.append({"image": fr.mean(0), "audio": bl.mean(0), "text": emb[k],
                    "stats": np.array([r.mean(), r.std(), round(len(raw.split()) / max(b - a, 1), 2), round(b - a, 1)]),
                    "hook": he[k], "ending": he[len(cands) + k], "lexical": tf.lexical(texts[k]),
                    "_text": texts[k], "_hook": hooks[k]})
    return out


def add_traits(feat):
    for f in feat:
        f["traits"] = np.concatenate([tf.zero_shot(f["_text"], tf.TRAITS), tf.zero_shot(f["_hook"], tf.HOOK_TRAITS)])


def score(model, feats, keys):
    return model.decision_function(np.stack([np.concatenate([f[k] for k in keys]) for f in feats]))


def pct(x):
    return np.argsort(np.argsort(x)) / max(len(x) - 1, 1)


def heatmap(vid):
    j = subprocess.run([sys.executable, "-m", "yt_dlp", "-q", "--no-warnings", "--force-ipv4", "--skip-download", "-j", vid],
                       capture_output=True, text=True)
    try:
        return json.loads(j.stdout).get("heatmap") or []
    except json.JSONDecodeError:
        return []


def heat_mean(heat, a, b):
    """Average Most replayed value over a..b (heatmap buckets weighted by overlap)."""
    v = [p["value"] * (min(b, p["end_time"]) - max(a, p["start_time"])) for p in heat
         if p["end_time"] > a and p["start_time"] < b]
    return sum(v) / max(b - a, 1e-6)


def fmt(t):
    t = int(t)
    return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}" if t >= 3600 else f"{t // 60}:{t % 60:02d}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--holdout", action="store_true")
    ap.add_argument("--heat-weight", type=float, default=2.0,
                    help="weight of the Most replayed heatmap vs each model (0 = ignore it)")
    args = ap.parse_args()
    vid = args.video.split("v=")[-1].split("&")[0].split("/")[-1]

    models = train(vid if args.holdout else None)
    snips = transcript(vid)
    cands = candidates(snips)
    print(f"{len(cands)} candidate moments", flush=True)
    path = source_file(vid)
    m = es.models()
    frames = episode_frames(path, m)
    clap, rms = episode_audio(path, m)
    print(f"embedded {len(frames)} s of video, {len(clap)} audio blocks", flush=True)
    feats = segment_features(cands, frames, clap, rms)

    heat = heatmap(vid)
    hv = lambda a, b: max([p["value"] for p in heat if p["end_time"] > a and p["start_time"] < b] or [float("nan")])
    heat_all = np.array([heat_mean(heat, a, b) for a, b, _ in cands]) if heat else None
    w = args.heat_weight if heat else 0.0
    print("most replayed heatmap: " + (f"{len(heat)} points, weight {w}" if heat else "not available"), flush=True)

    s1 = score(models["cheap"], feats, CHEAP_KEYS)
    s1p = pct(s1) + (w / 2) * pct(heat_all) if heat else s1  # stage 1 must not drop the replayed peaks
    keep = np.argsort(-s1p)[:STAGE2]
    top = [feats[i] for i in keep]
    add_traits(top)
    cw, good = score(models["clipworthy"], top, ALL_KEYS), score(models["good"], top, SMALL_KEYS)
    hk = pct(heat_all[keep]) if heat else 0.0
    final = (pct(cw) + pct(good) + w * hk) / (2 + w)
    out_dir = HERE / "suggestions"
    out_dir.mkdir(exist_ok=True)
    np.savez(out_dir / f"{vid}_scores.npz", cands=np.array([(a, b) for a, b, _ in cands]), keep=keep, s1=s1, cw=cw,
             good=good, heat=heat_all if heat else np.array([]))  # for re-weighting without recomputing
    chosen = []
    for k in np.argsort(-final):
        a, b, _ = cands[keep[k]]
        if all(b + MIN_GAP <= x or a >= y + MIN_GAP for x, y, *_ in chosen):
            chosen.append((a, b, k))
        if len(chosen) == args.top:
            break

    rows = []
    print(f"\nTop {len(chosen)} moments for {vid}:")
    for n, (a, b, k) in enumerate(chosen, 1):
        f = top[k]
        traits = sorted(zip(tf.TRAITS, f["traits"][:len(tf.TRAITS)]), key=lambda t: -t[1])[:2]
        rows.append({"rank": n, "start_sec": a, "end_sec": b, "start": fmt(a), "end": fmt(b),
                     "score": round(float(final[k]), 3), "clipworthy": round(float(pct(cw)[k]), 2),
                     "good": round(float(pct(good)[k]), 2), "most_replayed": round(hv(a, b), 2),
                     "traits": "; ".join(t for t, s in traits if s > 0.5),
                     "text": f["_text"], "url": f"https://www.youtube.com/watch?v={vid}&t={int(a)}s"})
        r = rows[-1]
        print(f"{n:2}. {r['start']}-{r['end']} ({b - a:.0f}s)  score {r['score']:.2f}  "
              f"[clipworthy {r['clipworthy']:.2f}, good {r['good']:.2f}, most replayed {r['most_replayed']}]")
        print(f"    \"{' '.join(f['_text'].split()[:30])} ...\"")
        print(f"    {r['url']}")
    with open(out_dir / f"{vid}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    if args.holdout:
        real = [(float(r["start_sec"]), float(r["end_sec"])) for r in csv.DictReader(open(HERE / "shorts_dataset.csv"))
                if r["source_video_id"] == vid and r["pure_clip"] == "yes" and r["start_sec"]]
        real = sorted(set(real))
        hit = sum(any(a < y and b > x for a, b, _ in chosen) for x, y in real)
        covered = sum(b - a for a, b, _ in chosen) / (snips[-1]["start"] - SKIP_START - SKIP_END)
        hits_sugg = sum(any(a < y and b > x for x, y in real) for a, b, _ in chosen)
        rng = np.random.default_rng(0)
        base = []
        for _ in range(500):
            pick = []
            for i in rng.permutation(len(cands)):
                a, b, _ = cands[i]
                if all(b + MIN_GAP <= x or a >= y + MIN_GAP for x, y in pick):
                    pick.append((a, b))
                if len(pick) == len(chosen):
                    break
            base.append(sum(any(a < y and b > x for x, y in real) for a, b in pick))
        print(f"\nRandom moments would overlap a real clip {np.mean(base):.1f}/{len(chosen)} times on average")
        print(f"\nHoldout: {hits_sugg}/{len(chosen)} suggestions overlap a real clip; "
              f"{hit}/{len(real)} real clips were hit. Suggestions cover {covered:.0%} of the episode "
              f"(random picks would hit about that share).")


if __name__ == "__main__":
    main()
