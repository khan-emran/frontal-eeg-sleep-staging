"""Extra analyses for the report, from the saved predictions.

    python -m src.analysis

1. Paired Wilcoxon signed-rank tests on per-subject accuracy and macro-F1
   (Sleep-EDF-78, 5-fold): each deep model against each feature model, and the
   two deep models against each other. Differences are model_a minus model_b.
2. Accuracy by age group on Sleep-EDF-78 (ages from SC-subjects.xls).
3. ISRUC: agreement between the two human scorers on subjects 1-7 (their files
   are identical for subjects 8-10), next to each model's agreement with scorer 1
   on the same subjects.

Writes results/tables/{wilcoxon,age,isruc_scorers}.csv.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import wilcoxon
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

from .report import MODELS, RESULTS

ROOT = Path(__file__).resolve().parents[1]
PRED = RESULTS / "predictions"
TABLES = RESULTS / "tables"
AGE_BINS = [25, 35, 50, 65, 80, 102]
AGE_LABELS = ["25-34", "35-49", "50-64", "65-79", "80-101"]
SCORER_SUBJECTS = [f"isruc_{i:02d}" for i in range(1, 8)]


def load(model, experiment):
    return pd.read_csv(PRED / f"{model}_{experiment}.csv.gz")


def per_subject(d):
    return d.groupby("subject").apply(
        lambda g: pd.Series({"accuracy": accuracy_score(g.y, g.pred),
                             "macro_f1": f1_score(g.y, g.pred, average="macro")}),
        include_groups=False)


def wilcoxon_table(experiment="cv_sleepedf78"):
    subj = {m: per_subject(load(m, experiment)) for m in MODELS}
    rows = []
    pairs = [(a, b) for a in ("cnn", "attnsleep") for b in ("rf", "xgb")] + [("cnn", "attnsleep")]
    for a, b in pairs:
        for metric in ("accuracy", "macro_f1"):
            diff = subj[a][metric] - subj[b][metric]
            rows.append({"model_a": MODELS[a], "model_b": MODELS[b], "metric": metric,
                         "subjects": len(diff), "mean_difference": diff.mean(),
                         "median_difference": diff.median(),
                         "subjects_a_better": int((diff > 0).sum()),
                         "p_value": wilcoxon(diff).pvalue})
    return pd.DataFrame(rows)


def ages():
    root = Path(yaml.safe_load((ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
                ["paths"]["sleepedf"]).parent
    a = pd.read_excel(root / "SC-subjects.xls", engine="calamine")
    return a.groupby("subject")["age"].first()


def age_table(experiment="cv_sleepedf78"):
    age = ages()
    rows = []
    for m in MODELS:
        d = load(m, experiment)
        d["age"] = d.subject.str[-2:].astype(int).map(age)
        d["group"] = pd.cut(d.age, AGE_BINS, right=False, labels=AGE_LABELS)
        for g, part in d.groupby("group", observed=True):
            rows.append({"model": MODELS[m], "age": g, "subjects": part.subject.nunique(),
                         "accuracy": accuracy_score(part.y, part.pred),
                         "macro_f1": f1_score(part.y, part.pred, average="macro")})
    return pd.DataFrame(rows)


def scorer_table():
    processed = ROOT / "data" / "processed" / "isruc"
    y1, y2 = [], []
    for s in SCORER_SUBJECTS:
        z = np.load(processed / f"{s}_n1.npz")
        y1.append(z["y"])
        y2.append(z["y_scorer2"])
    y1, y2 = np.concatenate(y1), np.concatenate(y2)
    rows = [{"who": "Scorer 2 vs scorer 1", "experiment": "-", "epochs": len(y1),
             "accuracy": accuracy_score(y1, y2), "macro_f1": f1_score(y1, y2, average="macro"),
             "kappa": cohen_kappa_score(y1, y2)}]
    for experiment in ("cv_isruc", "sleepedf78_to_isruc"):
        for m in MODELS:
            d = load(m, experiment)
            d = d[d.subject.isin(SCORER_SUBJECTS)]
            rows.append({"who": MODELS[m], "experiment": experiment, "epochs": len(d),
                         "accuracy": accuracy_score(d.y, d.pred),
                         "macro_f1": f1_score(d.y, d.pred, average="macro"),
                         "kappa": cohen_kappa_score(d.y, d.pred)})
    return pd.DataFrame(rows)


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    for name, table in (("wilcoxon", wilcoxon_table()), ("age", age_table()),
                        ("isruc_scorers", scorer_table())):
        table.to_csv(TABLES / f"{name}.csv", index=False)
        print(f"\n{name}\n" + table.to_string(index=False, float_format=lambda v: f"{v:.4g}"))


if __name__ == "__main__":
    main()
