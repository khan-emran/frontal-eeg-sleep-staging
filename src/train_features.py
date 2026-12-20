"""Train and test a feature-based model.

    python -m src.data                  # compute and cache features first
    python -m src.train_features rf
    python -m src.train_features xgb

Experiments (choose some with --only):
    cv_*        cross-validation within one dataset
    *_to_isruc  train on all of Sleep-EDF, test on ISRUC
    combined    cross-validation on Sleep-EDF-78 and ISRUC together, scored separately

Settings were fixed in advance, not tuned on the test folds.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_sample_weight

from .data import load_features
from .metrics import scores
from .splits import N_FOLDS, SEED, subject_folds

OUT = Path(__file__).resolve().parents[1] / "results" / "predictions"


def make_model(name, threads):
    if name == "rf":
        from sklearn.ensemble import RandomForestClassifier

        return RandomForestClassifier(
            n_estimators=400, min_samples_leaf=5, max_features="sqrt",
            n_jobs=threads, random_state=SEED,
        )
    from xgboost import XGBClassifier

    return XGBClassifier(
        n_estimators=400, learning_rate=0.05, max_depth=6, subsample=0.8,
        colsample_bytree=0.8, tree_method="hist", n_jobs=threads, random_state=SEED,
    )


def fit(name, x, y, threads):
    # Balanced weights: without them N1 is mostly ignored
    return make_model(name, threads).fit(x, y, sample_weight=compute_sample_weight("balanced", y))


def save(name, experiment, info, pred, fold, importance):
    OUT.mkdir(parents=True, exist_ok=True)
    info.assign(pred=pred, fold=fold).to_csv(OUT / f"{name}_{experiment}.csv.gz", index=False)
    importance.to_csv(OUT / f"{name}_{experiment}_importance.csv")
    s = scores(info.y.to_numpy(), pred)
    print(name, experiment, " ".join(f"{k}={v:.3f}" for k, v in s.items()), flush=True)


def cross_validate(name, datasets, threads):
    """Train on the training folds of all datasets together; score each separately.

    Each dataset is split on its own, so its test folds are the same in every experiment.
    """
    data = [load_features(d) for d in datasets]
    folds = [list(subject_folds(info.subject)) for _, info in data]
    preds = [np.full(len(info), -1) for _, info in data]
    fold_ids = [np.full(len(info), -1) for _, info in data]
    importance = []
    for k in range(N_FOLDS):
        x = pd.concat([x[f[k][0]] for (x, _), f in zip(data, folds)])
        y = np.concatenate([info.y[f[k][0]] for (_, info), f in zip(data, folds)])
        model = fit(name, x, y, threads)
        importance.append(model.feature_importances_)
        for (x, _), f, pred, fold in zip(data, folds, preds, fold_ids):
            pred[f[k][1]], fold[f[k][1]] = model.predict(x[f[k][1]]), k
    importance = pd.Series(np.mean(importance, axis=0), index=data[0][0].columns, name="importance")
    prefix = "cv" if len(datasets) == 1 else "combined"
    for d, (_, info), pred, fold in zip(datasets, data, preds, fold_ids):
        save(name, f"{prefix}_{d}", info, pred, fold, importance)


def transfer(name, source, target, threads):
    (x, info), (x_test, info_test) = load_features(source), load_features(target)
    model = fit(name, x, info.y, threads)
    importance = pd.Series(model.feature_importances_, index=x.columns, name="importance")
    save(name, f"{source}_to_{target}", info_test, model.predict(x_test), 0, importance)


EXPERIMENTS = {
    "cv_sleepedf20": lambda m, t: cross_validate(m, ["sleepedf20"], t),
    "cv_sleepedf78": lambda m, t: cross_validate(m, ["sleepedf78"], t),
    "cv_isruc": lambda m, t: cross_validate(m, ["isruc"], t),
    "sleepedf20_to_isruc": lambda m, t: transfer(m, "sleepedf20", "isruc", t),
    "sleepedf78_to_isruc": lambda m, t: transfer(m, "sleepedf78", "isruc", t),
    "combined": lambda m, t: cross_validate(m, ["sleepedf78", "isruc"], t),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("model", choices=["rf", "xgb"])
    ap.add_argument("--only", nargs="+", choices=EXPERIMENTS, default=list(EXPERIMENTS))
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    for experiment in args.only:
        EXPERIMENTS[experiment](args.model, args.threads)


if __name__ == "__main__":
    main()
