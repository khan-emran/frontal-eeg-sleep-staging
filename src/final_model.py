"""Train the XGBoost model on all healthy data and save it for use on new recordings.

    python -m src.final_model

    from src.final_model import predict_night
    stages = predict_night(signal, fs)   # 0 W, 1 N1, 2 N2, 3 N3, 4 REM, one per 30 s

This model has seen every subject, so never report its score on these datasets.
Use the cross-validated results instead.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .features.band_power import extract
from .preprocessing.common import STAGES, filter_and_resample

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "xgb_sleepedf78_isruc.json"
INFO = MODEL.with_name(MODEL.stem + "_info.json")
DATASETS = ["sleepedf78", "isruc"]


def train(threads=5):
    from .data import load_features
    from .train_features import fit

    cfg = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    data = [load_features(d) for d in DATASETS]
    x = pd.concat([x for x, _ in data])
    y = np.concatenate([info.y for _, info in data])
    model = fit("xgb", x, y, threads)
    MODEL.parent.mkdir(exist_ok=True)
    model.save_model(MODEL)
    INFO.write_text(json.dumps({
        "features": list(x.columns),
        "stages": STAGES,
        "trained_on": {d: int(info.subject.nunique()) for d, (_, info) in zip(DATASETS, data)},
        "epochs": len(y),
        "signal": cfg["signal"],  # new recordings must get the same filtering
    }, indent=2), encoding="utf-8")


def predict_night(signal, fs, model_path=MODEL):
    """Stage every full 30 s epoch of one raw single-channel frontal recording.

    Pass a whole night: amplitudes are scaled relative to the rest of the recording.
    Remove long stretches of daytime wake or sensor-off signal first.
    model_path may also be a CNN or AttnSleep .pt file exported from Colab.
    """
    deep = Path(model_path).suffix == ".pt"
    if deep:
        from .train_deep import load_saved, predict

        net, info = load_saved(model_path)
    else:
        info = json.loads(INFO.read_text(encoding="utf-8"))
    s = info["signal"]
    x = filter_and_resample(np.asarray(signal, float), fs, s["fs"], s["band"], s["filter_order"])
    n = s["fs"] * s["epoch_sec"]
    x = x[: len(x) // n * n].reshape(-1, n)
    x = (x - x.mean()) / x.std()
    if deep:
        import torch

        return predict(net, torch.from_numpy(x.astype(np.float32)), np.arange(len(x)), "cpu")

    from xgboost import XGBClassifier

    model = XGBClassifier()
    model.load_model(model_path)
    return model.predict(pd.DataFrame(extract(x, s["fs"]))[info["features"]])


if __name__ == "__main__":
    train()
    print("Saved", MODEL)
