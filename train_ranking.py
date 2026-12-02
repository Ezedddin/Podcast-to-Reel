"""Rank moments WITHIN one episode instead of comparing views across episodes.

In practice the tool gets one new episode and must pick its best moments, so the
question that matters is: within the same episode, does the model put the clip
that did well above the clip that did not? Differences between episodes (a
Trump episode gets more views than a niche one) are noise for that question.

Two changes versus train_baseline.py:
  - features are centred per episode (episode mean subtracted), so the model
    only sees how a moment differs from the rest of its own episode
  - scored as within-episode pairwise accuracy: over all pairs from the same
    held-out episode, how often the better one gets the higher score
    (0.5 = coin flip, like AUC)

Questions:
  A. good vs bad          label 1 vs 0, pairs within an episode
  B. more vs fewer views  all pure clips (also unlabelled) on log_views, ridge
                          regression, pairs that differ > 0.5 in log10 views (~3x)
  C. clipped vs unclipped clips vs negatives.csv stretches of the same episode
Each is compared with the same model without centring ("global").
Episodes are still split with GroupKFold: tested on episodes never seen.

Usage: python train_ranking.py
"""
import csv
import warnings
from collections import defaultdict

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import train_baseline as tb

warnings.filterwarnings("ignore")
REPEATS = 5
SETS = {"all": tb.SETS[:-1], "audio+stats": ["audio", "stats"], "stats": ["stats"],
        "hook": ["hook"], "small": ["stats", "traits", "lexical"]}
MIN_GAP = 0.5  # task B: only pairs at least ~3x apart in views


def matrix(items, keys):
    return np.stack([np.concatenate([it[k] for k in keys]) for it in items])


def centre(X, groups):
    X = X.copy()
    for g in set(groups):
        m = groups == g
        X[m] -= X[m].mean(0)
    return X


def pair_acc(score, target, groups, gap=0.0):
    """Share of same-episode pairs (target differs > gap) ordered correctly; ties count half."""
    by = defaultdict(list)
    for i, g in enumerate(groups):
        by[g].append(i)
    good = total = 0.0
    for idx in by.values():
        s, t = score[idx], target[idx]
        ds, dt = s[:, None] - s[None, :], t[:, None] - t[None, :]
        mask = dt > gap
        total += mask.sum()
        good += (ds[mask] > 0).sum() + 0.5 * (ds[mask] == 0).sum()
    return good / total if total else float("nan"), int(total)


def evaluate(X, y, groups, regression, gap):
    scores = []
    for rep in range(REPEATS):
        pred = np.zeros(len(y))
        for tr, te in GroupKFold(n_splits=tb.FOLDS, shuffle=True, random_state=rep).split(X, y, groups):
            if regression:
                m = make_pipeline(StandardScaler(), Ridge(alpha=3000.0)).fit(X[tr], y[tr])
                pred[te] = m.predict(X[te])
            else:
                m = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000,
                                                                       class_weight="balanced")).fit(X[tr], y[tr])
                pred[te] = m.decision_function(X[te])
        scores.append(pair_acc(pred, y, groups, gap)[0])
    return np.mean(scores), np.std(scores)


def run(title, items, y, groups, regression=False, gap=0.0):
    n_pairs = pair_acc(np.zeros(len(y)), y, groups, gap)[1]
    print(f"\n{title}  (n={len(y)}, {len(set(groups))} episodes, {n_pairs} same-episode pairs)")
    print(f"  {'features':<12} {'global':>12}  {'per episode':>12}")
    for name, keys in SETS.items():
        keys = [k for k in keys if k in items[0]]
        X = matrix(items, keys)
        g, gs = evaluate(X, y, groups, regression, gap)
        c, cs = evaluate(centre(X, groups), y, groups, regression, gap)
        print(f"  {name:<12} {g:.2f} ± {gs:.2f}   {c:.2f} ± {cs:.2f}")


def main():
    clips = [r for r in csv.DictReader(open(tb.HERE / "shorts_dataset.csv"))
             if r["pure_clip"] == "yes" and (tb.EMB / f"{r['short_id']}.npz").exists()]
    negs = [r for r in csv.DictReader(open(tb.HERE / "negatives.csv")) if (tb.EMB / f"{r['segment_id']}.npz").exists()]

    # A: only episodes that have both a good and a bad clip can form pairs
    lab = [r for r in clips if r["label"] in ("0", "1")]
    has = defaultdict(set)
    for r in lab:
        has[r["source_video_id"]].add(r["label"])
    lab = [r for r in lab if len(has[r["source_video_id"]]) == 2]
    run("A. good vs bad, within episode", [tb.load(r["short_id"]) for r in lab],
        np.array([int(r["label"]) for r in lab]), np.array([r["source_video_id"] for r in lab]))

    viewed = [r for r in clips if r["log_views"]]
    run("B. more vs fewer views (log_views, all pure clips), within episode",
        [tb.load(r["short_id"]) for r in viewed], np.array([float(r["log_views"]) for r in viewed]),
        np.array([r["source_video_id"] for r in viewed]), regression=True, gap=MIN_GAP)

    run("C. clipped vs unclipped, within episode",
        [tb.load(r["short_id"]) for r in clips] + [tb.load(r["segment_id"]) for r in negs],
        np.array([1] * len(clips) + [0] * len(negs)), np.array([r["source_video_id"] for r in clips + negs]))


if __name__ == "__main__":
    main()
