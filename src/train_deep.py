"""Train the simple CNN or AttnSleep on raw 30 s epochs.

    python -m src.train_deep cnn cv_isruc --data data/colab --out results

Uses the same subject folds, metrics and prediction files as the feature models.
Each finished fold is saved, so a run that stops can be started again and will
continue from the next fold.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from .metrics import scores
from .splits import SEED, subject_folds

# Both models use AttnSleep's published optimiser settings
SETTINGS = {"lr": 1e-3, "lr_late": 1e-4, "lr_drop_epoch": 10, "weight_decay": 1e-3,
            "batch": 128, "patience": 8, "val_fraction": 0.15}

OUT_OF_TIME = 3  # exit code when --hours has run out

# experiment: (training datasets, test datasets); the same list means cross-validation
EXPERIMENTS = {
    "cv_sleepedf20": (["sleepedf20"], None),
    "cv_sleepedf78": (["sleepedf78"], None),
    "cv_isruc": (["isruc"], None),
    "combined": (["sleepedf78", "isruc"], None),
    "sleepedf20_to_isruc": (["sleepedf20"], "isruc"),
    "sleepedf78_to_isruc": (["sleepedf78"], "isruc"),
}


class OutOfTime(Exception):
    pass


class SimpleCNN(nn.Module):
    """Plain 1D CNN without attention, as the deep learning baseline."""

    def __init__(self, n_classes=5):
        super().__init__()
        layers, c_in = [], 1
        for c_out, kernel, stride in [(32, 50, 6), (64, 8, 1), (128, 8, 1), (128, 8, 1)]:
            layers += [nn.Conv1d(c_in, c_out, kernel, stride, padding=kernel // 2, bias=False),
                       nn.BatchNorm1d(c_out), nn.ReLU(), nn.MaxPool1d(4)]
            c_in = c_out
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.5),
                                  nn.Linear(c_in, n_classes))

    def forward(self, x):
        return self.head(self.features(x))


def make_model(name):
    if name == "cnn":
        return SimpleCNN()
    from braindecode.models import AttnSleep

    return AttnSleep(n_outputs=5, n_chans=1, n_times=3000, sfreq=100)


def load_saved(path):
    """Load a model exported by src.present, ready to predict."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = make_model(saved["model"])
    model.load_state_dict(saved["state_dict"])
    return model.eval(), saved


def load(data_dir, dataset):
    """Returns (epochs as float16, info table). Sleep-EDF-20 is subjects 00-19 of the 78."""
    source = "sleepedf78" if dataset == "sleepedf20" else dataset
    x = np.load(Path(data_dir) / f"{source}_x.npy", mmap_mode="r")
    info = pd.read_csv(Path(data_dir) / f"{source}_info.csv")
    if dataset == "sleepedf20":
        keep = info.subject.str[-2:].astype(int) < 20
        x, info = x[keep.to_numpy()], info[keep].reset_index(drop=True)
    return np.asarray(x), info


def validation_mask(subjects, train, seed):
    """Hold out some training subjects to decide when to stop. Test subjects are never used."""
    names = np.unique(subjects[train])
    n = int(np.ceil(SETTINGS["val_fraction"] * len(names)))
    return train & np.isin(subjects, np.random.default_rng(seed).choice(names, n, replace=False))


def predict(model, x, idx, device):
    model.eval()
    out = []
    with torch.no_grad(), torch.autocast(device, enabled=device == "cuda"):
        for part in torch.as_tensor(idx, device=x.device).split(1024):
            out.append(model(x[part].float().unsqueeze(1)).argmax(1))
    return torch.cat(out).cpu().numpy()


def train_fold(name, x, y, train, val, device, max_epochs, seed, deadline=float("inf")):
    """Returns (weights of the epoch with the best validation macro-F1, history)."""
    torch.manual_seed(seed)
    model = make_model(name).to(device)
    optimiser = torch.optim.Adam(model.parameters(), SETTINGS["lr"], amsgrad=True,
                                 weight_decay=SETTINGS["weight_decay"])
    count = np.bincount(y[train], minlength=5)
    weight = torch.tensor(count.sum() / (5 * np.maximum(count, 1)), dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    y_gpu = torch.as_tensor(y, dtype=torch.long, device=device)
    train_idx = torch.as_tensor(np.flatnonzero(train), device=device)
    val_idx = np.flatnonzero(val)

    best, best_state, history = -1.0, None, []
    for epoch in range(max_epochs):
        if time.time() > deadline:
            raise OutOfTime
        if epoch == SETTINGS["lr_drop_epoch"]:
            optimiser.param_groups[0]["lr"] = SETTINGS["lr_late"]
        start, total = time.time(), 0.0
        model.train()
        order = train_idx[torch.randperm(len(train_idx), device=device)]
        batches = [b for b in order.split(SETTINGS["batch"]) if len(b) > 1]  # BatchNorm needs 2
        for b in batches:
            optimiser.zero_grad(set_to_none=True)
            with torch.autocast(device, enabled=device == "cuda"):
                loss = loss_fn(model(x[b].float().unsqueeze(1)), y_gpu[b])
            scaler.scale(loss).backward()
            scaler.step(optimiser)
            scaler.update()
            total += loss.detach()
        f1 = float(scores(y[val_idx], predict(model, x, val_idx, device))["macro_f1"])
        history.append({"epoch": epoch, "loss": float(total) / len(batches), "val_macro_f1": f1})
        print(f"    epoch {epoch:2d}  loss {history[-1]['loss']:.3f}  "
              f"val macro-F1 {f1:.3f}  {time.time() - start:.0f}s", flush=True)
        if f1 > best:
            best, best_epoch = f1, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= SETTINGS["patience"]:
            break
    return best_state, history


def run(name, experiment, data_dir, out_dir, max_epochs, deadline=float("inf")):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_sets, target = EXPERIMENTS[experiment]
    sets = [*train_sets, target] if target else train_sets
    parts = [load(data_dir, d) for d in sets]
    info = pd.concat([i.assign(dataset=d) for d, (_, i) in zip(sets, parts)], ignore_index=True)
    # Kept on the GPU as float16: all 204,343 epochs need about 1.2 GB
    x = torch.from_numpy(np.concatenate([p[0] for p in parts])).to(device)
    del parts
    y, subjects, dataset = (info[c].to_numpy(copy=True) for c in ("y", "subject", "dataset"))

    if target:
        folds = [(dataset != target, dataset == target)]
    else:
        # Each dataset is split on its own, exactly as for the feature models
        folds = [(np.zeros(len(y), bool), np.zeros(len(y), bool)) for _ in subject_folds(subjects)]
        for d in sets:
            rows = np.flatnonzero(dataset == d)
            for (train, test), (a, b) in zip(folds, subject_folds(subjects[rows])):
                train[rows[a]], test[rows[b]] = True, True

    ckpt_dir = Path(out_dir) / "checkpoints"
    pred_dir = Path(out_dir) / "predictions"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)
    config = {**SETTINGS, "max_epochs": max_epochs, "n": len(y)}
    pred, fold_id = np.full(len(y), -1), np.full(len(y), -1)

    for k, (train, test) in enumerate(folds):
        assert not set(subjects[train]) & set(subjects[test])
        path = ckpt_dir / f"{name}_{experiment}_fold{k}.pt"
        saved = torch.load(path, map_location="cpu", weights_only=True) if path.exists() else None
        if saved and saved["config"] == config:
            print(f"{name} {experiment} fold {k}: already done", flush=True)
        else:
            val = np.zeros(len(y), bool)
            for d in train_sets:
                val |= validation_mask(subjects, train & (dataset == d), SEED + k)
            print(f"{name} {experiment} fold {k} on {device}: {(train & ~val).sum()} train, "
                  f"{val.sum()} validation, {test.sum()} test epochs", flush=True)
            state, history = train_fold(name, x, y, train & ~val, val, device, max_epochs,
                                        SEED + k, deadline)
            saved = {"state": state, "history": history, "config": config}
            tmp = path.with_suffix(".tmp")
            torch.save(saved, tmp)
            tmp.replace(path)  # so that a disconnect cannot leave half a file
        model = make_model(name).to(device)
        model.load_state_dict(saved["state"])
        pred[test], fold_id[test] = predict(model, x, np.flatnonzero(test), device), k

    for d in [target] if target else sets:
        rows = dataset == d
        tag = f"combined_{d}" if experiment == "combined" else experiment
        info[rows].drop(columns="dataset").assign(pred=pred[rows], fold=fold_id[rows]).to_csv(
            pred_dir / f"{name}_{tag}.csv.gz", index=False)
        s = scores(y[rows], pred[rows])
        print("RESULT", name, tag, " ".join(f"{a}={b:.3f}" for a, b in s.items()), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("model", choices=["cnn", "attnsleep"])
    ap.add_argument("experiments", nargs="+", choices=EXPERIMENTS)
    ap.add_argument("--data", required=True, help="folder with the unzipped bundle")
    ap.add_argument("--out", required=True, help="folder for checkpoints and predictions")
    ap.add_argument("--max-epochs", type=int, default=40)
    ap.add_argument("--hours", type=float, default=float("inf"), help="stop cleanly after this long")
    args = ap.parse_args()
    deadline = time.time() + args.hours * 3600
    try:
        for experiment in args.experiments:
            run(args.model, experiment, args.data, args.out, args.max_epochs, deadline)
    except OutOfTime:
        print("Out of time: finished folds are saved, run again to continue", flush=True)
        sys.exit(OUT_OF_TIME)


if __name__ == "__main__":
    main()
