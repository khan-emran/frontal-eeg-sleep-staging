"""Make the results table and figures from saved predictions.

    python -m src.report

Figures use one set of experiments for every model, so that they can be compared:
the Sleep-EDF set (78 or 20 subjects) on which the most models have finished all
three experiments, and the 78-subject set when both have as many.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from .metrics import confusion, scores
from .preprocessing.common import STAGES

RESULTS = Path(__file__).resolve().parents[1] / "results"
MODELS = {"rf": "Random Forest", "xgb": "XGBoost", "cnn": "Simple CNN", "attnsleep": "AttnSleep"}
EXPERIMENTS = {
    "cv_sleepedf78": "Sleep-EDF-78, 5-fold",
    "cv_isruc": "ISRUC, 5-fold",
    "sleepedf78_to_isruc": "Train Sleep-EDF-78, test ISRUC",
    "combined_sleepedf78": "Train both, test Sleep-EDF-78",
    "combined_isruc": "Train both, test ISRUC",
    "cv_sleepedf20": "Sleep-EDF-20, 5-fold",
    "sleepedf20_to_isruc": "Train Sleep-EDF-20, test ISRUC",
}
FIGURE_SETS = {
    "sleepedf78": ["cv_sleepedf78", "cv_isruc", "sleepedf78_to_isruc"],
    "sleepedf20": ["cv_sleepedf20", "cv_isruc", "sleepedf20_to_isruc"],
}
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])
plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 12, "text.color": INK,
    "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlecolor": INK, "axes.titlesize": 13, "savefig.dpi": 200, "savefig.bbox": "tight",
})


class Report:
    """Reads predictions from several folders and writes to one."""

    def __init__(self, prediction_dirs, out_dir):
        self.dirs = [Path(d) for d in prediction_dirs]
        self.out = Path(out_dir)
        (self.out / "figures").mkdir(parents=True, exist_ok=True)
        (self.out / "tables").mkdir(parents=True, exist_ok=True)

    def find(self, name):
        return next((d / name for d in self.dirs if (d / name).exists()), None)

    def has(self, model, experiment):
        return self.find(f"{model}_{experiment}.csv.gz") is not None

    def load(self, model, experiment):
        return pd.read_csv(self.find(f"{model}_{experiment}.csv.gz"))

    def save(self, fig, name):
        fig.savefig(self.out / "figures" / f"{name}.png")
        plt.close(fig)

    def figure_set(self):
        """(dataset, models that finished all three of its experiments)"""
        done = {s: [m for m in MODELS if all(self.has(m, e) for e in es)] for s, es in FIGURE_SETS.items()}
        name = "sleepedf20" if len(done["sleepedf20"]) > len(done["sleepedf78"]) else "sleepedf78"
        return name, done[name]


def results_table(rep):
    rows = []
    for m in MODELS:
        for e in EXPERIMENTS:
            if not rep.has(m, e):
                continue
            d = rep.load(m, e)
            by_subject = [scores(g.y.to_numpy(), g.pred.to_numpy()) for _, g in d.groupby("subject")]
            rows.append({
                "model": MODELS[m], "experiment": EXPERIMENTS[e],
                "subjects": d.subject.nunique(), "epochs": len(d),
                **scores(d.y.to_numpy(), d.pred.to_numpy()),
                "accuracy_subject_mean": np.mean([s["accuracy"] for s in by_subject]),
                "accuracy_subject_sd": np.std([s["accuracy"] for s in by_subject], ddof=1),
            })
    table = pd.DataFrame(rows)
    table.to_csv(rep.out / "tables" / "all_models.csv", index=False, float_format="%.4f")
    return table


def plot_comparison(rep, models, experiments):
    """Accuracy and macro-F1 of every model, side by side."""
    fig, axes = plt.subplots(2, 1, figsize=(11, 7.5), layout="constrained", sharex=True)
    width = 0.8 / len(models)
    for ax, metric, label in zip(axes, ["accuracy", "macro_f1"], ["Accuracy", "Macro-F1"]):
        for m in models:
            k = models.index(m)
            values = []
            for e in experiments:
                d = rep.load(m, e)
                values.append(scores(d.y.to_numpy(), d.pred.to_numpy())[metric])
            x = np.arange(len(experiments)) + (k - (len(models) - 1) / 2) * width
            bars = ax.bar(x, values, width * 0.93, color=COLORS[list(MODELS).index(m)], label=MODELS[m])
            ax.bar_label(bars, fmt="%.2f", fontsize=10, color=INK, padding=2)
        ax.set(ylim=(0, 1), xticks=range(len(experiments)), xticklabels=[EXPERIMENTS[e] for e in experiments])
        ax.set_title(label, loc="left")
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, labelbottom=True)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncols=len(models), loc="outside upper left")
    rep.save(fig, "model_comparison")


def plot_confusion(rep, model, experiments):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), layout="constrained")
    for ax, e in zip(axes, experiments):
        d = rep.load(model, e)
        cm = confusion(d.y.to_numpy(), d.pred.to_numpy())
        pct = 100 * cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(pct, cmap=BLUES, vmin=0, vmax=100)
        for i, j in np.ndindex(pct.shape):
            ax.text(j, i, f"{pct[i, j]:.0f}", ha="center", va="center",
                    color="white" if pct[i, j] > 55 else INK)
        ax.set(xticks=range(5), yticks=range(5), xticklabels=STAGES, yticklabels=STAGES,
               xlabel="Predicted stage", title=EXPERIMENTS[e])
        ax.set_xticks(np.arange(6) - 0.5, minor=True)
        ax.set_yticks(np.arange(6) - 0.5, minor=True)
        ax.grid(which="minor", color="white", linewidth=2)
        ax.tick_params(which="both", length=0)
        ax.spines[:].set_visible(False)
    axes[0].set_ylabel("True stage")
    fig.suptitle(f"{MODELS[model]}: % of each true stage predicted as each stage", fontsize=14)
    rep.save(fig, f"confusion_{model}")


def plot_stage_f1(rep, model, experiments):
    fig, ax = plt.subplots(figsize=(10, 4.6), layout="constrained")
    for k, e in enumerate(experiments):
        d = rep.load(model, e)
        s = scores(d.y.to_numpy(), d.pred.to_numpy())
        bars = ax.bar(np.arange(5) + (k - 1) * 0.27, [s[f"f1_{n}"] for n in STAGES], 0.25,
                      color=COLORS[k], label=EXPERIMENTS[e])
        ax.bar_label(bars, fmt="%.2f", fontsize=10, color=INK, padding=2)
    ax.set(xticks=range(5), xticklabels=STAGES, ylim=(0, 1), ylabel="F1 score")
    ax.set_title(f"{MODELS[model]}: F1 score per stage", loc="left", pad=34)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.legend(frameon=False, ncols=3, loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0.2)
    rep.save(fig, f"stage_f1_{model}")


def plot_hypnogram(rep, model, experiments):
    """The night with median accuracy, so the example is typical rather than the best."""
    d = rep.load(model, experiments[0])
    acc = (d.y == d.pred).groupby([d.subject, d.night]).mean().sort_values()
    subject, night = acc.index[len(acc) // 2]
    d = d[(d.subject == subject) & (d.night == night)]
    level = {0: 4, 4: 3, 1: 2, 2: 1, 3: 0}  # usual hypnogram order: W, REM, N1, N2, N3
    hours = (d.epoch_index - d.epoch_index.iloc[0]) * 30 / 3600
    fig, axes = plt.subplots(2, 1, figsize=(12, 5), sharex=True, layout="constrained")
    for ax, column, title, color in [(axes[0], "y", "Expert", INK), (axes[1], "pred", "Model", COLORS[0])]:
        ax.step(hours, d[column].map(level), where="post", color=color, linewidth=1.3)
        ax.set(yticks=range(5), yticklabels=["N3", "N2", "N1", "REM", "W"], ylim=(-0.4, 4.4))
        ax.set_title(title, loc="left")
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.tick_params(length=0)
    axes[1].set_xlabel("Hours from start of analysed period")
    axes[1].set_xlim(0, hours.iloc[-1])
    fig.suptitle(f"Typical night (median accuracy, {100 * acc[(subject, night)]:.0f}%): "
                 f"{subject}, night {night}, {MODELS[model]}", fontsize=14)
    rep.save(fig, f"hypnogram_{model}")


def plot_importance(rep, model, experiments):
    s = pd.read_csv(rep.find(f"{model}_{experiments[0]}_importance.csv"), index_col=0)
    s = (100 * s.importance / s.importance.sum()).nlargest(12)[::-1]
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    bars = ax.barh(s.index, s, 0.65, color=COLORS[0])
    ax.bar_label(bars, fmt="%.0f%%", padding=4, color=INK, fontsize=10)
    ax.set_title(f"{MODELS[model]}: share of total feature importance (top 12)", loc="left")
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(length=0)
    rep.save(fig, f"feature_importance_{model}")


def build(prediction_dirs, out_dir):
    rep = Report(prediction_dirs, out_dir)
    table = results_table(rep)
    print(table.drop(columns=["subjects", "epochs"]).round(3).to_string(index=False))
    dataset, models = rep.figure_set()
    if not models:
        print("No figures yet: no model has finished all three experiments of a set")
        return dataset, models
    experiments = FIGURE_SETS[dataset]
    print("Figures:", EXPERIMENTS[experiments[0]], "for", ", ".join(MODELS[m] for m in models))
    plot_comparison(rep, models, experiments)
    for m in models:
        for plot in (plot_confusion, plot_stage_f1, plot_hypnogram):
            plot(rep, m, experiments)
        if rep.find(f"{m}_{experiments[0]}_importance.csv"):
            plot_importance(rep, m, experiments)
    return dataset, models


if __name__ == "__main__":
    build([RESULTS / "predictions"], RESULTS)
