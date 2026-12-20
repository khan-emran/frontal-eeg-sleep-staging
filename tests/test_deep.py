import numpy as np
import pandas as pd
import pytest
import torch

from src import train_deep
from src.splits import subject_folds


@pytest.fixture
def bundle(tmp_path):
    """Tiny data in which each stage is a different frequency."""
    rng = np.random.default_rng(0)
    t = np.arange(3000) / 100
    for name, prefix, n_subjects in [("sleepedf78", "sleepedf", 24), ("isruc", "isruc", 10)]:
        y = np.tile(np.arange(5), n_subjects * 2)
        x = np.sin(2 * np.pi * (2 + 4 * y[:, None]) * t) + rng.normal(0, 0.3, (len(y), 3000))
        np.save(tmp_path / f"{name}_x.npy", x.astype(np.float16))
        pd.DataFrame({
            "subject": np.repeat([f"{prefix}_{i:02d}" for i in range(n_subjects)], 10),
            "night": 1, "epoch_index": np.tile(np.arange(10), n_subjects), "y": y,
        }).to_csv(tmp_path / f"{name}_info.csv", index=False)
    return tmp_path


def read(out, name):
    return pd.read_csv(out / "predictions" / f"{name}.csv.gz")


def test_combined_uses_the_feature_model_folds_and_resumes(bundle, tmp_path, capsys):
    out = tmp_path / "out"
    train_deep.run("cnn", "combined", bundle, out, max_epochs=1)
    first = {}
    for d in ("sleepedf78", "isruc"):
        first[d] = read(out, f"cnn_combined_{d}")
        assert set(first[d].pred) <= set(range(5))
        for k, (_, test) in enumerate(subject_folds(first[d].subject)):
            assert (first[d].fold[test] == k).all()

    (out / "checkpoints" / "cnn_combined_fold4.pt").unlink()  # as if Colab disconnected
    capsys.readouterr()
    train_deep.run("cnn", "combined", bundle, out, max_epochs=1)
    assert capsys.readouterr().out.count("already done") == 4
    done = first["isruc"].fold < 4
    pd.testing.assert_series_equal(read(out, "cnn_combined_isruc").pred[done], first["isruc"].pred[done])


def test_transfer_learns_and_scores_only_the_target(bundle, tmp_path):
    train_deep.run("cnn", "sleepedf20_to_isruc", bundle, tmp_path / "out", max_epochs=12)
    d = read(tmp_path / "out", "cnn_sleepedf20_to_isruc")
    assert d.subject.str.startswith("isruc").all() and d.subject.nunique() == 10
    assert (d.y == d.pred).mean() > 0.8


def test_sleepedf20_subset_and_validation_subjects(bundle):
    _, info = train_deep.load(bundle, "sleepedf20")
    assert info.subject.nunique() == 20
    subjects = info.subject.to_numpy()
    train, test = next(subject_folds(subjects))
    val = train_deep.validation_mask(subjects, train, 0)
    assert val.any() and not (val & test).any()
    assert not set(subjects[val]) & set(subjects[train & ~val])


def test_attnsleep_output_shape():
    assert train_deep.make_model("attnsleep")(torch.zeros(2, 1, 3000)).shape == (2, 5)


def test_presentation_folder_and_exported_model(bundle, tmp_path):
    from src import present
    from src.final_model import predict_night

    out = tmp_path / "out"
    for experiment in ("cv_isruc", "cv_sleepedf20", "sleepedf20_to_isruc"):
        train_deep.run("cnn", experiment, bundle, out, max_epochs=2)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("sys.argv", ["x", "--results", str(out), "--baselines", str(tmp_path / "none")])
        present.main()
    made = {p.relative_to(out / "presentation").as_posix() for p in (out / "presentation").rglob("*.*")}
    assert {"tables/all_models.csv", "figures/model_comparison.png", "figures/training_curves.png",
            "figures/confusion_cnn.png", "figures/hypnogram_cnn.png", "models/cnn_sleepedf20.pt"} <= made
    assert (out / "presentation.zip").exists()
    night = np.random.default_rng(0).normal(size=512 * 30 * 4)
    stages = predict_night(night, 512, out / "presentation" / "models" / "cnn_sleepedf20.pt")
    assert len(stages) == 4 and set(stages) <= set(range(5))


def test_queue_runs_jobs_in_parallel_stops_on_time_and_continues(bundle, tmp_path):
    from src.run_queue import run_jobs

    jobs = [("cnn", "cv_isruc"), ("cnn", "sleepedf20_to_isruc"), ("cnn", "no_such_experiment")]
    out, extra = tmp_path / "out", ("--max-epochs", "1")
    status = run_jobs(jobs[:2], bundle, out, 2, hours=0, extra=extra)
    assert set(status.values()) == {"out of time"}
    assert not list((out / "predictions").glob("*"))
    status = run_jobs(jobs, bundle, out, 2, hours=1, extra=extra)
    assert list(map(status.get, jobs)) == ["done", "done", "failed"]
    assert len(list((out / "predictions").glob("*.csv.gz"))) == 2
