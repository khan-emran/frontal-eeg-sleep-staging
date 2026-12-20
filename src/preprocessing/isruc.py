"""ISRUC-Sleep Cohort III (10 healthy subjects, one night each, two scorers)."""

from pathlib import Path

import numpy as np

from .common import Night, read_edf_channel

LABELS = {"0": 0, "1": 1, "2": 2, "3": 3, "5": 4}  # 5 = REM


def list_nights(root):
    return sorted(Path(root).glob("*/*.rec"), key=lambda p: int(p.stem))


def read_labels(path):
    return np.array([LABELS[v] for v in Path(path).read_text().split()])


def load(rec_path, channel):
    rec_path = Path(rec_path)
    signal, fs = read_edf_channel(rec_path, channel)
    # Scorer 1 is the training label everywhere; scorer 2 is kept for agreement
    y1, y2 = (read_labels(rec_path.with_name(f"{rec_path.stem}_{k}.txt")) for k in (1, 2))
    n_epochs = len(signal) / fs / 30
    if not len(y1) == len(y2) == n_epochs:
        raise ValueError(f"{rec_path.name}: {n_epochs} epochs, labels {len(y1)}/{len(y2)}")
    return Night(
        dataset="isruc",
        subject=f"isruc_{int(rec_path.stem):02d}",
        night=1,
        channel=channel,
        signal=signal,
        fs=fs,
        labels=y1,
        labels_2=y2,
    )
