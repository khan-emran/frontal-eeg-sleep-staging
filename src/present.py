"""Collect everything for the presentation into one folder and one zip.

    python -m src.present --results RESULTS --baselines baselines

Writes RESULTS/presentation with figures, the results table and the trained models.
Can be run at any time; it uses whatever has finished.
"""

import argparse
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import yaml

from .preprocessing.common import STAGES
from .report import COLORS, EXPERIMENTS, FIGURE_SETS, GRID, MODELS, build

ROOT = Path(__file__).resolve().parents[1]
DEEP = ["cnn", "attnsleep"]


def read(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def plot_training(checkpoints, out, experiment):
    """Validation macro-F1 after each pass over the data, one line per fold."""
    runs = {m: sorted(checkpoints.glob(f"{m}_{experiment}_fold*.pt")) for m in DEEP}
    runs = {m: files for m, files in runs.items() if files}
    if not runs:
        return
    fig, axes = plt.subplots(1, len(runs), figsize=(6 * len(runs), 4.2), sharey=True,
                             squeeze=False, layout="constrained")
    for ax, (m, files) in zip(axes[0], runs.items()):
        for f in files:
            history = read(f)["history"]
            f1 = [h["val_macro_f1"] for h in history]
            best = max(range(len(f1)), key=f1.__getitem__)
            ax.plot(range(1, len(f1) + 1), f1, color=COLORS[0], linewidth=1.5, alpha=0.6)
            ax.plot(best + 1, f1[best], "o", color=COLORS[1], markersize=8, markeredgecolor="white")
        ax.set(xlabel="Passes over the training data", ylim=(0, 1))
        ax.xaxis.get_major_locator().set_params(integer=True)
        ax.set_title(MODELS[m], loc="left")
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.tick_params(length=0)
    axes[0][0].set_ylabel("Validation macro-F1")
    fig.suptitle(f"Training, {EXPERIMENTS[experiment]}: one line per fold, dot = weights kept", fontsize=14)
    fig.savefig(out / "figures" / "training_curves.png")
    plt.close(fig)


def export_models(checkpoints, out):
    """Save the models trained on all of one Sleep-EDF set, with what is needed to use them."""
    signal = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))["signal"]
    (out / "models").mkdir(exist_ok=True)
    for m in DEEP:
        for source in FIGURE_SETS:
            path = checkpoints / f"{m}_{source}_to_isruc_fold0.pt"
            if path.exists():
                torch.save({"model": m, "state_dict": read(path)["state"], "trained_on": source,
                            "stages": STAGES, "signal": signal}, out / "models" / f"{m}_{source}.pt")
                print("Saved model", f"{m}_{source}.pt")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", required=True, help="the --out folder of src.train_deep")
    ap.add_argument("--baselines", required=True, help="folder with Random Forest and XGBoost predictions")
    args = ap.parse_args()
    results = Path(args.results)
    out = results / "presentation"
    shutil.rmtree(out, ignore_errors=True)  # only ever holds files made here
    dataset, _ = build([results / "predictions", args.baselines], out)
    plot_training(results / "checkpoints", out, FIGURE_SETS[dataset][0])
    export_models(results / "checkpoints", out)
    shutil.copytree(results / "predictions", out / "predictions", dirs_exist_ok=True)
    print("Saved", shutil.make_archive(str(results / "presentation"), "zip", out))


if __name__ == "__main__":
    main()
