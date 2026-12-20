import numpy as np
import pytest
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

from src.features.band_power import BANDS, extract
from src.metrics import scores
from src.splits import subject_folds


@pytest.mark.parametrize("freq,band", [(2.5, "delta"), (6, "theta"), (10, "alpha"), (13.5, "sigma"), (20, "beta")])
def test_sine_lands_in_its_band(freq, band):
    x = np.sin(2 * np.pi * freq * np.arange(3000) / 100)[None]
    out = extract(x)
    assert out[f"rel_{band}"][0] > 0.95
    assert out["median_freq"][0] == pytest.approx(freq, abs=0.3)


def test_relative_features_ignore_amplitude_and_flat_epochs_are_finite():
    x = np.random.default_rng(0).normal(size=(3, 3000))
    a, b = extract(x), extract(10 * x)
    for name in a:
        if name not in ("log_std", "log_peak"):
            np.testing.assert_allclose(a[name], b[name], rtol=1e-4, atol=1e-6, err_msg=name)
    assert sum(a[f"rel_{n}"] for n in BANDS) == pytest.approx(np.ones(3))
    assert all(np.isfinite(v).all() for v in extract(np.zeros((1, 3000))).values())


def test_folds_never_share_subjects_and_cover_everyone_once():
    subjects = np.repeat([f"s{i}" for i in range(20)], 7)
    tested = np.zeros(len(subjects), int)
    for train, test in subject_folds(subjects):
        assert not set(subjects[train]) & set(subjects[test])
        assert (train ^ test).all()
        tested += test
    assert (tested == 1).all()


def test_scores_match_sklearn():
    rng = np.random.default_rng(1)
    y, p = rng.integers(0, 5, 500), rng.integers(0, 5, 500)
    p[:250] = y[:250]
    s = scores(y, p)
    assert s["accuracy"] == pytest.approx(accuracy_score(y, p))
    assert s["macro_f1"] == pytest.approx(f1_score(y, p, average="macro"))
    assert s["kappa"] == pytest.approx(cohen_kappa_score(y, p))
