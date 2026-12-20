"""Load preprocessed nights."""

from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .features.band_power import extract

PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"


def _night_features(path):
    with np.load(path) as z:
        table = pd.DataFrame(extract(z["x"], int(z["fs"])))
        info = {
            "subject": str(z["subject"]),
            "night": int(z["night"]),
            "epoch_index": z["epoch_index"],
            "y": z["y"],
        }
    return table, pd.DataFrame(info, index=table.index)


def load_features(dataset, jobs=6):
    """Returns (features, info), one row per epoch. Cached until its inputs change."""
    files = sorted((PROCESSED / dataset).glob("*.npz"))
    if not files:
        raise SystemExit(f"Run first: python -m src.preprocessing.run {dataset}")
    cache = PROCESSED / f"features_{dataset}.pkl"
    inputs = [*files, Path(extract.__code__.co_filename), Path(__file__)]
    if cache.exists() and cache.stat().st_mtime > max(p.stat().st_mtime for p in inputs):
        return pd.read_pickle(cache)
    parts = Parallel(n_jobs=jobs)(delayed(_night_features)(f) for f in files)
    features, info = (pd.concat(p, ignore_index=True) for p in zip(*parts))
    pd.to_pickle((features, info), cache)
    return features, info


if __name__ == "__main__":  # python -m src.data: build every cache
    for name in ("isruc", "sleepedf20", "sleepedf78"):
        print(name, len(load_features(name)[1]), "epochs")
