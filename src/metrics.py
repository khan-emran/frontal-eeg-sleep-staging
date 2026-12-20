"""Metrics reported for every model."""

import numpy as np

from .preprocessing.common import STAGES


def confusion(y_true, y_pred):
    """Rows are true stages, columns are predicted stages."""
    cm = np.zeros((len(STAGES), len(STAGES)), dtype=int)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def scores(y_true, y_pred):
    cm = confusion(y_true, y_pred)
    n, hit = cm.sum(), np.diag(cm)
    true, pred = cm.sum(axis=1), cm.sum(axis=0)
    f1 = 2 * hit / np.maximum(true + pred, 1)
    chance = (true * pred).sum() / n**2
    accuracy = hit.sum() / n
    return {
        "accuracy": accuracy,
        "macro_f1": f1.mean(),
        "kappa": (accuracy - chance) / (1 - chance),
        **{f"f1_{s}": v for s, v in zip(STAGES, f1)},
    }
