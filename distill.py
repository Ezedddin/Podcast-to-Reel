"""Route A: our own small model that imitates ChatGPT + heatmap (distillation).

Teacher labels (from build_llm_set.py), per candidate window of an episode:
  gpt   how much the window overlaps one of ChatGPT's 20 moments (IoU) x that
        moment's score (overall + the other criteria / 100), 0 if no overlap
  heat  percentile of the "Most replayed" value within the episode (only
        episodes with a heatmap)
Student: local text features only (no API, no video):
  MiniLM embedding of the whole window, of its first and of its last 15 words,
  + lexical word counts (text_features.lexical) + length.
Two ridge regressions (one per teacher); the final score is
pct(gpt head) + pct(heat head), the same recipe as pick_clips.py.

Test: 5-fold GroupKFold over episodes; every episode is scored by a model that
never saw it. Same metric as eval_picks.py: real clips hit in the top 10 on the
dataset episodes.

Features are cached in distill_cache/{id}.npz. The final model (trained on all
episodes) is saved to models/distill.joblib.

Usage: python distill.py            (features + test + final model)
       DISTILL_EMB=BAAI/bge-base-en-v1.5 python distill.py   (other embedding model)
"""
import csv
import json
import os
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import llm_pick as lp
import suggest_clips as sc
import text_features as tf

HERE = Path(__file__).parent
# embedding model: MiniLM by default, DISTILL_EMB=BAAI/bge-base-en-v1.5 (etc.) for a stronger one;
# every model gets its own feature cache and its own saved model
EMB_MODEL = os.environ.get("DISTILL_EMB", tf.TEXT_MODEL)
_tag = "" if EMB_MODEL == tf.TEXT_MODEL else "_" + EMB_MODEL.split("/")[-1]
CACHE = HERE / f"distill_cache{_tag}"
MODEL_OUT = HERE / "models" / f"distill{_tag}.joblib"
EDGE_WORDS = 15
TOP = 10
ALPHA = 30.0
BATCH = 32          # small encode batches: big ones swap a 16 GB Mac to a standstill with bge
TRAIN_STRIDE = 3    # fit on every 3rd window (neighbours overlap heavily); predict on all
_emb = {}


def embedder():
    if not _emb:
        import torch
        from sentence_transformers import SentenceTransformer
        _emb["m"] = SentenceTransformer(EMB_MODEL, device="mps" if torch.backends.mps.is_available() else "cpu")
    return _emb["m"]


def window_features(cands):
    """(n, d) feature matrix for candidate windows [(a, b, text), ...]."""
    texts = [tf.clean(t) or " " for _, _, t in cands]
    hooks = [" ".join(t.split()[:EDGE_WORDS]) for t in texts]
    ends = [" ".join(t.split()[-EDGE_WORDS:]) for t in texts]
    m = embedder()
    enc = lambda xs: m.encode(xs, normalize_embeddings=True, batch_size=BATCH, convert_to_numpy=True)
    lex = np.stack([tf.lexical(t) for t in texts])
    length = np.array([[b - a, len(t.split()) / max(b - a, 1)] for (a, b, _), t in zip(cands, texts)], np.float32)
    return np.hstack([enc(texts), enc(hooks), enc(ends), lex, length]).astype(np.float32)


def episode(vid):
    path = CACHE / f"{vid}.npz"
    if path.exists():
        d = np.load(path)
        return {k: d[k] for k in d.files}
    cands = sc.candidates(sc.transcript(vid))
    a = np.array([c[0] for c in cands]); b = np.array([c[1] for c in cands])
    gpt = json.loads((lp.OUT / f"{vid}.json").read_text())["moments"]
    y_gpt = np.zeros(len(cands), np.float32)
    for m in gpt:
        inter = np.clip(np.minimum(b, m["end_sec"]) - np.maximum(a, m["start_sec"]), 0, None)
        iou = inter / (np.maximum(b, m["end_sec"]) - np.minimum(a, m["start_sec"]))
        y_gpt = np.maximum(y_gpt, iou * (m["overall"] + sum(m[c] for c in lp.CRITERIA[:-1]) / 100) / 10)
    hp = HERE / "heatmaps" / f"{vid}.json"
    heat = json.loads(hp.read_text()) if hp.exists() else []
    y_heat = sc.pct(np.array([sc.heat_mean(heat, x, y) for x, y in zip(a, b)])) if heat else np.full(len(a), np.nan)
    d = {"a": a, "b": b, "X": window_features(cands), "y_gpt": y_gpt, "y_heat": y_heat.astype(np.float32)}
    CACHE.mkdir(exist_ok=True)
    np.savez_compressed(path, **d)
    return d


def ridge():
    return make_pipeline(StandardScaler(), Ridge(alpha=ALPHA))


def fit(eps, stride=None):
    k = stride or TRAIN_STRIDE
    stack = lambda es, key: np.concatenate([e[key][::k] for e in es]) if key != "X" else \
        np.vstack([e["X"][::k].astype(np.float32) for e in es])
    g = ridge().fit(stack(eps, "X"), stack(eps, "y_gpt"))
    hx = [e for e in eps if not np.isnan(e["y_heat"]).all()]
    h = ridge().fit(stack(hx, "X"), stack(hx, "y_heat"))
    return {"gpt": g, "heat": h}


def predict(model, X):
    return model.predict(X.astype(np.float32))


def nms(a, b, score, n=TOP):
    out = []
    for i in np.argsort(-score):
        if all(b[i] + sc.MIN_GAP <= a[j] or a[i] >= b[j] + sc.MIN_GAP for j in out):
            out.append(i)
        if len(out) == n:
            break
    return out


def main():
    reg = [r for r in csv.DictReader(open(HERE / "episodes.csv")) if (lp.OUT / f"{r['video_id']}.json").exists()]
    real_by = {}
    for r in csv.DictReader(open(HERE / "shorts_dataset.csv")):
        if r["pure_clip"] == "yes" and r["start_sec"]:
            real_by.setdefault(r["source_video_id"], []).append((float(r["start_sec"]), float(r["end_sec"])))
    eps = []
    for k, r in enumerate(reg, 1):
        e = episode(r["video_id"])
        e["X"] = e["X"].astype(np.float16)  # halves memory; cast back to float32 per use
        e.update(vid=r["video_id"], group=r["group"])
        eps.append(e)
        print(f"\rfeatures {k}/{len(reg)}", end="", flush=True)
    if _emb:  # free the embedder (GPU memory) before the regressions
        import torch
        _emb.clear(); torch.mps.empty_cache() if torch.backends.mps.is_available() else None
    print(f"\n{len(eps)} episodes, {sum(len(e['a']) for e in eps):,} candidate windows")

    groups = np.arange(len(eps))
    for tr, te in GroupKFold(5).split(groups, groups=groups):
        m = fit([eps[i] for i in tr])
        for i in te:
            eps[i]["p_gpt"] = predict(m["gpt"], eps[i]["X"])
            eps[i]["p_heat"] = predict(m["heat"], eps[i]["X"])

    res = {k: [] for k in ("own (gpt head)", "own (gpt + heat head)", "own + real heatmap",
                           "chatgpt teacher", "chatgpt + heatmap teacher")}
    corr = []
    for e in eps:
        corr.append(np.corrcoef(e["p_gpt"], e["y_gpt"])[0, 1])
        real = real_by.get(e["vid"])
        if e["group"] != "dataset" or not real:
            continue
        hits = lambda idx: sum(any(e["a"][i] < y and e["b"][i] > x for x, y in real) for i in idx)
        has_heat = not np.isnan(e["y_heat"]).all()
        own = sc.pct(e["p_gpt"]) + sc.pct(e["p_heat"])
        res["own (gpt head)"].append(hits(nms(e["a"], e["b"], e["p_gpt"])))
        res["own (gpt + heat head)"].append(hits(nms(e["a"], e["b"], own)))
        res["own + real heatmap"].append(hits(nms(e["a"], e["b"], sc.pct(e["p_gpt"]) + e["y_heat"] if has_heat else own)))
        res["chatgpt teacher"].append(hits(nms(e["a"], e["b"], e["y_gpt"] + 1e-6 * e["p_gpt"])))
        res["chatgpt + heatmap teacher"].append(
            hits(nms(e["a"], e["b"], (sc.pct(e["y_gpt"] + 1e-6 * e["p_gpt"]) + e["y_heat"]) if has_heat
                     else e["y_gpt"] + 1e-6 * e["p_gpt"])))
    n = len(res["own (gpt head)"])
    print(f"\ncorrelation own gpt head vs ChatGPT label (per episode, held out): {np.nanmean(corr):.2f}")
    print(f"real clips hit in the top {TOP}, {n} dataset episodes (held out), average per episode:")
    for k, v in res.items():
        print(f"  {k:<27} {np.mean(v):.2f}   ({sum(v)} of {n * TOP})")

    MODEL_OUT.parent.mkdir(exist_ok=True)
    joblib.dump(fit(eps), MODEL_OUT)
    print(f"final model (all {len(eps)} episodes) saved to {MODEL_OUT}")


if __name__ == "__main__":
    main()
