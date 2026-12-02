"""Compare bigger models against the logistic regression of train_baseline.py.

Same data, same grouped cross-validation (tested on unseen episodes), same AUC.
Models:
  logreg      logistic regression (the baseline)
  pca+logreg  first compress the ~2900 numbers to 64, then logistic regression
  svm         RBF support vector machine (curved decision boundary)
  mlp         small neural network, 2 hidden layers, strong regularisation
  boosting    gradient-boosted trees on the small, readable features only
              (stats, traits, lexical, + edit for question 2): trees cannot
              use 2900 embedding numbers well with this few examples
Also reports AUC on the training data: a big gap train vs test = memorising.

Usage: python train_models.py
"""
import csv
import warnings

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import train_baseline as tb

warnings.filterwarnings("ignore")
REPEATS = 5

MODELS = {
    "logreg": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000, class_weight="balanced")),
    "pca+logreg": lambda: make_pipeline(StandardScaler(), PCA(64, random_state=0),
                                        LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced")),
    "svm": lambda: make_pipeline(StandardScaler(), SVC(C=1.0, gamma="scale", class_weight="balanced")),
    "mlp": lambda: make_pipeline(StandardScaler(), PCA(48, random_state=0),
                                 MLPClassifier((64, 32), alpha=1.0, max_iter=2000, early_stopping=True,
                                               validation_fraction=0.15, random_state=0)),
}
SMALL = ["stats", "traits", "lexical"]


def boosting():
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=10,
                                          l2_regularization=1.0, class_weight="balanced", random_state=0)


def score(model, X, y, groups):
    test, train = [], []
    for rep in range(REPEATS):
        pred = np.zeros(len(y))
        tr_auc = []
        for tr, te in GroupKFold(n_splits=tb.FOLDS, shuffle=True, random_state=rep).split(X, y, groups):
            m = model().fit(X[tr], y[tr])
            f = m.decision_function if hasattr(m, "decision_function") else (lambda Z: m.predict_proba(Z)[:, 1])
            pred[te] = f(X[te])
            tr_auc.append(roc_auc_score(y[tr], f(X[tr])))
        test.append(roc_auc_score(y, pred))
        train.append(np.mean(tr_auc))
    return np.mean(test), np.std(test), np.mean(train)


def run(title, items, y, groups, edit=None):
    print(f"\n{title}  (n={len(y)}, {len(set(groups))} episodes)")
    print(f"  {'model':<12} {'test AUC':>12}  {'train AUC':>9}")
    X = tb.build(items, "all")
    if edit is not None:
        X = np.hstack([X, edit])
    for name, model in MODELS.items():
        m, s, t = score(model, X, y, groups)
        print(f"  {name:<12} {m:.2f} ± {s:.2f}   {t:.2f}")
    Xs = np.stack([np.concatenate([it[k] for k in SMALL]) for it in items])
    if edit is not None:
        Xs = np.hstack([Xs, edit])
    m, s, t = score(boosting, Xs, y, groups)
    print(f"  {'boosting':<12} {m:.2f} ± {s:.2f}   {t:.2f}")


def main():
    clips = [r for r in csv.DictReader(open(tb.HERE / "shorts_dataset.csv"))
             if r["pure_clip"] == "yes" and (tb.EMB / f"{r['short_id']}.npz").exists()]
    negs = [r for r in csv.DictReader(open(tb.HERE / "negatives.csv")) if (tb.EMB / f"{r['segment_id']}.npz").exists()]
    items = [tb.load(r["short_id"]) for r in clips] + [tb.load(r["segment_id"]) for r in negs]
    run("1. clipped vs unclipped", items, np.array([1] * len(clips) + [0] * len(negs)),
        np.array([r["source_video_id"] for r in clips + negs]))

    lab = [r for r in clips if r["label"] in ("0", "1")]
    run("2. good vs bad (views), with edit features", [tb.load(r["short_id"]) for r in lab],
        np.array([int(r["label"]) for r in lab]), np.array([r["source_video_id"] for r in lab]),
        np.stack([tb.edit_features(r) for r in lab]))


if __name__ == "__main__":
    main()
