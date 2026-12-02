"""First test: is there signal in the embeddings?

Two questions, each answered with a plain logistic regression:
  1. clipped vs unclipped : pure clips (any label) vs negatives.csv stretches
  2. good vs bad          : label 1 (>=100k views) vs label 0 (<10k views)

Cross-validation is grouped by source episode: the model is always tested on
episodes it never saw, like a new podcast later. Score = ROC AUC
(0.5 = coin flip, 1.0 = perfect).

Each question is run per feature set (image / audio / text / stats, and the
text_features.py sets hook / ending / traits / lexical, then all) to see which
part carries the signal. For question 2 the edit features of the
Short (cuts, crop, captions) are tested too, as a comparison.

Usage: python train_baseline.py
"""
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).parent
EMB = HERE / "embeddings"
STATS = ["rms_mean", "rms_std", "words_per_sec", "duration"]
CROPS = ["crop", "landscape", "full_frame_bars", "split_screen"]
FOLDS = 5
REPEATS = 5


TXT = HERE / "text_features"
SETS = ["image", "audio", "text", "stats", "hook", "ending", "traits", "lexical", "all"]


def load(seg_id):
    z = np.load(EMB / f"{seg_id}.npz")
    st = json.loads(str(z["stats"]))
    out = {"image": z["image_mean"], "audio": z["audio"], "text": z["text"],
           "stats": np.array([st[k] for k in STATS], dtype=float)}
    if (TXT / f"{seg_id}.npz").exists():   # from text_features.py
        t = np.load(TXT / f"{seg_id}.npz")
        out.update(hook=t["hook"], ending=t["ending"], lexical=t["lexical"],
                   traits=np.concatenate([t["traits"], t["hook_traits"]]))
    return out


def edit_features(r):
    num = lambda k: float(r[k]) if r.get(k) not in ("", None) else 0.0
    return np.array([num("cuts_per_min"), num("has_captions"), num("source_area_shown")]
                    + [float(r.get("crop_type") == c) for c in CROPS])


def build(items, key):
    if key == "all":
        return np.stack([np.concatenate([it[k] for k in SETS[:-1] if k in it]) for it in items])
    return np.stack([it[key] for it in items])


def auc(X, y, groups):
    scores = []
    for rep in range(REPEATS):
        cv = GroupKFold(n_splits=FOLDS, shuffle=True, random_state=rep)
        pred = np.zeros(len(y))
        for tr, te in cv.split(X, y, groups):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=2000, class_weight="balanced"))
            m.fit(X[tr], y[tr])
            pred[te] = m.predict_proba(X[te])[:, 1]
        scores.append(roc_auc_score(y, pred))
    return np.mean(scores), np.std(scores)


def report(title, items, y, groups, extra=None):
    print(f"\n{title}  (n={len(y)}: {int(y.sum())} vs {int(len(y) - y.sum())}, {len(set(groups))} episodes)")
    for key in [k for k in SETS if k == "all" or k in items[0]]:
        m, s = auc(build(items, key), y, groups)
        print(f"  {key:<10} AUC {m:.2f} ± {s:.2f}")
    for name, X in (extra or {}).items():
        m, s = auc(X, y, groups)
        print(f"  {name:<10} AUC {m:.2f} ± {s:.2f}")


def main():
    clips = [r for r in csv.DictReader(open(HERE / "shorts_dataset.csv"))
             if r["pure_clip"] == "yes" and (EMB / f"{r['short_id']}.npz").exists()]
    negs = [r for r in csv.DictReader(open(HERE / "negatives.csv")) if (EMB / f"{r['segment_id']}.npz").exists()]

    items = [load(r["short_id"]) for r in clips] + [load(r["segment_id"]) for r in negs]
    y = np.array([1] * len(clips) + [0] * len(negs))
    groups = np.array([r["source_video_id"] for r in clips + negs])
    report("1. clipped vs unclipped", items, y, groups)

    lab = [r for r in clips if r["label"] in ("0", "1")]
    items = [load(r["short_id"]) for r in lab]
    y = np.array([int(r["label"]) for r in lab])
    groups = np.array([r["source_video_id"] for r in lab])
    edit = np.stack([edit_features(r) for r in lab])
    report("2. good vs bad (views)", items, y, groups,
           {"edit": edit, "all+edit": np.hstack([build(items, "all"), edit])})


if __name__ == "__main__":
    main()
