# Frontal EEG Sleep Staging

**Feature-Based versus Attention-Based Deep Learning for Single-Channel Frontal EEG Sleep Staging: A Cross-Dataset Evaluation with Transfer to Low-Cost Hardware**

This project compares hand-designed EEG features with attention-based deep learning (AttnSleep) for five-stage sleep staging (W, N1, N2, N3, REM). It uses one frontal channel from each clinical dataset, because low-cost consumer headsets place their sensors on the forehead.

**Status:** Random Forest, XGBoost, a simple CNN and AttnSleep are trained and evaluated on Sleep-EDF and ISRUC, including cross-dataset tests. DOD-H and transfer to low-cost headsets are planned.

## Datasets

Download these from their official sources; they are not included here.

| Dataset | Channel | Source | Cite |
|---|---|---|---|
| Sleep-EDF Expanded (Sleep Cassette) | Fpz-Cz | [PhysioNet](https://physionet.org/content/sleep-edfx/1.0.0/) | [Kemp et al., 2000](https://doi.org/10.1109/10.867928) |
| ISRUC-Sleep Cohort III | F3-A2 | [ISRUC](https://sleeptight.isr.uc.pt/) | [Khalighi et al., 2016](https://doi.org/10.1016/j.cmpb.2015.10.013) |
| DOD-H (planned) | FP1-M2 | [Zenodo](https://doi.org/10.5281/zenodo.15900394) | [Guillot et al., 2020](https://doi.org/10.1109/TNSRE.2020.3011181) |

## Setup

Requires Python 3.12 or later. On Windows:

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Set your dataset paths in `configs/default.yaml`.

## Preprocessing

```
python -m src.preprocessing.run sleepedf20   # subjects 00-19
python -m src.preprocessing.run sleepedf78   # all 78 subjects
python -m src.preprocessing.run isruc
python -m pytest
```

Each night is band-pass filtered (0.3-35 Hz), resampled to 100 Hz, cut into 30 s epochs, trimmed to 30 minutes of Wake either side of sleep, and z-scored. The result is one `.npz` file per night in `data/processed/`:

| Key | Contents |
|---|---|
| `x` | epochs, `(n, 3000)` float32 |
| `y` | 0 W, 1 N1, 2 N2, 3 N3, 4 REM |
| `y_scorer2` | second scorer's labels (ISRUC only) |
| `epoch_index` | position in the original recording |
| `subject`, `night`, `dataset`, `channel`, `fs` | metadata; split train and test on `subject` |
| `mean`, `std` | values used for the z-score |

Epoch counts per night are in `results/tables/`.

## Feature-based baseline

```
python -m src.data                  # compute and cache features
python -m src.train_features xgb    # all experiments; --only runs some of them
python -m src.train_features rf
python -m src.report
```

Each epoch is described by 27 features: relative band powers, band ratios, spectral shape, signal shape, and how bursty each band is within the epoch. Folds are split by subject, classes are weighted equally, and model settings were fixed in advance. Only healthy subjects are used, so the Sleep Telemetry part of Sleep-EDF is left out.

## Results

All four models use the same subject-wise folds and metrics. Accuracy / macro-F1 / Cohen's kappa:

| Experiment | Random Forest | XGBoost | Simple CNN | AttnSleep |
|---|---|---|---|---|
| Sleep-EDF-78, 5-fold | 0.718 / 0.657 / 0.621 | 0.712 / 0.658 / 0.618 | 0.761 / 0.713 / 0.681 | 0.753 / 0.713 / 0.672 |
| ISRUC, 5-fold | 0.729 / 0.702 / 0.653 | 0.745 / 0.717 / 0.672 | 0.725 / 0.699 / 0.648 | 0.717 / 0.688 / 0.639 |
| Train Sleep-EDF-78, test ISRUC | 0.614 / 0.567 / 0.500 | 0.608 / 0.570 / 0.496 | 0.609 / 0.566 / 0.492 | 0.661 / 0.625 / 0.560 |
| Train both, test Sleep-EDF-78 | 0.716 / 0.654 / 0.619 | 0.709 / 0.655 / 0.615 | 0.755 / 0.709 / 0.674 | 0.753 / 0.709 / 0.673 |
| Train both, test ISRUC | 0.673 / 0.642 / 0.581 | 0.682 / 0.653 / 0.595 | 0.702 / 0.686 / 0.621 | 0.686 / 0.668 / 0.602 |
| Sleep-EDF-20, 5-fold | 0.771 / 0.706 / 0.693 | 0.777 / 0.712 / 0.701 | 0.789 / 0.731 / 0.717 | 0.771 / 0.726 / 0.698 |
| Train Sleep-EDF-20, test ISRUC | 0.643 / 0.587 / 0.536 | 0.641 / 0.581 / 0.532 | 0.696 / 0.652 / 0.605 | 0.710 / 0.669 / 0.620 |

The deep-model results come from one full run on Kaggle (2 x T4). A second run on Colab, of the same code, agreed within about 0.01 on every 5-fold experiment. The single-model cross-dataset tests varied more between runs: Sleep-EDF-78 to ISRUC gave AttnSleep 0.652 accuracy on Colab against 0.661 here, but Sleep-EDF-20 to ISRUC gave it 0.613 against 0.710. XGBoost scores can change by a few thousandths with the number of threads.

Per-stage scores are in `results/tables/all_models.csv` and figures in `results/figures/`. On Sleep-EDF-78 they show the 5-fold, ISRUC and Sleep-EDF-78 to ISRUC experiments for all four models.

### Further analyses

```
python -m src.analysis
```

This writes three tables to `results/tables/`:

- `wilcoxon.csv`: paired Wilcoxon signed-rank tests on per-subject scores (Sleep-EDF-78, 5-fold, 78 subjects). Both deep models beat both feature models in accuracy (by 3.4 to 4.7 points, p < 1e-9) and macro-F1 (by 5.6 to 6.1 points, p < 1e-12). The CNN and AttnSleep do not differ (p = 0.13 for accuracy, 0.35 for macro-F1).
- `age.csv`: accuracy falls with age for every model. XGBoost: 77.5% at ages 25-34, 72.9% at 50-64, 68.4% at 65-79, 66.7% at 80-101. AttnSleep: 80.6%, 76.4%, 72.7%, 72.2%. Sleep Cassette has no subjects aged 35-49.
- `isruc_scorers.csv`: on ISRUC subjects 1-7, the two human scorers agree on 83.1% of epochs (kappa 0.78). Trained on ISRUC, the models agree with scorer 1 on 72.7-74.6% (kappa 0.65-0.67). Subjects 8-10 are left out because both scorers' files are identical for them.

## Training the deep models

`python -m src.colab_bundle` packs the data and code into two zip files in `data/colab/`. Upload both to Google Drive and follow [notebooks/colab_train_deep.ipynb](notebooks/colab_train_deep.ipynb). It trains a simple CNN and AttnSleep (the [braindecode](https://braindecode.org) version) on the same folds as the feature models. Some training subjects are held out to decide when to stop.

For all experiments in one go, [notebooks/kaggle_train_full.ipynb](notebooks/kaggle_train_full.ipynb) uses both of Kaggle's T4 GPUs; add the same two zip files as a private Kaggle dataset. It finished all 12 jobs in about 70 minutes. Colab's free tier ran out of GPU time before finishing the 78-subject AttnSleep runs.

Both notebooks save slide-ready figures, a results table and the trained models. To add the results here, copy the prediction files into `results/predictions/` and run `python -m src.report` and `python -m src.analysis`.

## Staging a new recording

`models/` holds an XGBoost model trained on all 88 subjects. It has not been tested on a consumer headset.

```python
from src.final_model import predict_night
stages = predict_night(signal, fs)  # 0 W, 1 N1, 2 N2, 3 N3, 4 REM, one per 30 s
```

Pass a whole night of raw single-channel frontal EEG. It z-scores the whole recording, whereas training z-scored each night after trimming Wake to 30 minutes either side of sleep, so a recording with long periods awake is scaled slightly differently. Do not report this model's score on Sleep-EDF or ISRUC, because it was trained on every subject.

## License

MIT, see [LICENSE](LICENSE). The datasets have their own licenses. AttnSleep: [Eldele et al., 2021](https://doi.org/10.1109/TNSRE.2021.3076234), [code](https://github.com/emadeldeen24/AttnSleep) (MIT).
