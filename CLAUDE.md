# Project context

**Title:** Feature-Based versus Attention-Based Deep Learning for Single-Channel Frontal EEG Sleep Staging: A Cross-Dataset Evaluation with Transfer to Low-Cost Hardware

Course term project that may later become a paper. Presentation: 2026-12-21. Written report due by the end of 2026-12-28, in proposal format, 10-15 double-spaced A4 pages at 12 pt: Background (3-5 pages), Aims (1), Materials and Methods (3-5), Expected results (1-3), at most 40 references.

## Aims

1. Feature-based model: band powers, ratios and statistics into Random Forest or XGBoost.
2. Deep learning on raw epochs: a simple 1D CNN baseline, then AttnSleep.
3. Transfer from clinical frontal channels to low-cost headsets in general (MindWave, Muse, Emotiv Insight, OpenBCI). Do not frame the project around one device. This is planned work: no headset data exists yet.

## Data

Raw data is outside the repo; paths are in `configs/default.yaml`. Never commit datasets.

| Dataset | Channel | Rate | Status |
|---|---|---|---|
| Sleep-EDF Expanded, Sleep Cassette | Fpz-Cz | 100 Hz | 78 subjects, 153 nights |
| ISRUC-Sleep Cohort III | F3-A2 | 200 Hz | 10 healthy subjects, 1 night each |
| DOD-H | FP1-M2 (check it exists in each file) | - | not downloaded |

- Fpz-Cz has a central reference, so it is the least frontal of the three. State this as a limitation.
- ISRUC labels: scorer 1 is the training label. Both scorers' files are identical for subjects 8, 9 and 10, so compute inter-scorer agreement on subjects 1-7 only.
- ISRUC amplitudes are implausibly small (F3-A2 standard deviation about 2 uV), so their units cannot be trusted. Use relative, not absolute, power across datasets.
- ISRUC was already filtered at 0.3-35 Hz with a 50 Hz notch when it was recorded.

## Rules

- Classes: 0 W, 1 N1, 2 N2, 3 N3 (R&K 3+4), 4 REM. Movement and unscored epochs are dropped.
- Preprocessing: 0.3-35 Hz zero-phase band-pass, 100 Hz, 30 s epochs, 30 min of Wake kept either side of sleep, z-score per night.
- Split by the `subject` field, never by epoch or night.
- Every model uses the same data, splits and metrics: accuracy, macro-F1, Cohen's kappa, per-stage F1, confusion matrix. Report each dataset separately, including train on Sleep-EDF and test on ISRUC.
- Epochs are not always consecutive. Check `epoch_index` before using neighbouring epochs.

## Compute

Laptop: Core Ultra 9 185H, 32 GB RAM, no NVIDIA GPU expected. Run preprocessing and feature models here, and CNN and AttnSleep on Colab's free T4 with checkpoints saved to Drive.

Use `.venv/Scripts/python.exe`. Keep scikit-learn at 1.9.0: Windows Application Control blocks 1.10.0.

## Status

- Done: preprocessing for Sleep-EDF and ISRUC; subject folds (`src/splits.py`) and metrics (`src/metrics.py`), which every later model must reuse; Random Forest and XGBoost baseline (results in README); saved final XGBoost model (`src/final_model.py`).
- Use healthy subjects only: all 78 Sleep Cassette subjects and ISRUC Cohort III. Leave out Sleep Telemetry. Keep Sleep-EDF-20 for comparison with published papers.
- Done: CNN and AttnSleep (`src/train_deep.py`), trained on Kaggle (all 12 jobs) and partly repeated on Colab. Final predictions are in `results/predictions`, the table and figures in `results/`, and the README has the full results table. Colab's repeat run is in `data/colab_results` (5-fold scores agree within about 0.01; single-model cross-dataset scores vary between runs, so claim only what holds in both).
- Done: `src/analysis.py` writes `wilcoxon.csv`, `age.csv` and `isruc_scorers.csv` to `results/tables`. On Sleep-EDF-78 both deep models beat both feature models (Wilcoxon p < 1e-9); CNN and AttnSleep do not differ. Human scorers agree on 83.1% of ISRUC epochs (subjects 1-7) against 72.7-74.6% for the models.
- Results to cite with care: AttnSleep transferred best from Sleep-EDF-78 to ISRUC in both runs (0.661 and 0.652 accuracy); from Sleep-EDF-20 it did not (0.613 on Colab). Our absolute scores are below published ones because of a smaller training budget (5-fold instead of 20-fold cross-validation, early stopping on held-out subjects, at most 40 passes, the braindecode AttnSleep), not because of single-epoch input.
- `paper/` holds downloaded papers and is git-ignored: never commit publishers' PDFs.
- Next: written report (due 2026-12-28). Future work to mention: `predict_night` z-scores the whole recording, whereas training trimmed Wake first.
