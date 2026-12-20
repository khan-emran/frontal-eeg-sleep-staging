"""Sleep-EDF Expanded, Sleep Cassette part (78 subjects, 153 nights)."""

from pathlib import Path

import mne
import numpy as np

from .common import UNSCORED, Night, read_edf_channel

# R&K stages 3 and 4 are merged into N3 (AASM)
LABELS = {
    "Sleep stage W": 0,
    "Sleep stage 1": 1,
    "Sleep stage 2": 2,
    "Sleep stage 3": 3,
    "Sleep stage 4": 3,
    "Sleep stage R": 4,
    "Sleep stage ?": UNSCORED,
    "Movement time": UNSCORED,
}


def list_nights(root, first_20=False):
    """PSG files; first_20 keeps subjects 00-19, the usual Sleep-EDF-20 subset."""
    files = sorted(Path(root).glob("SC4*-PSG.edf"))
    return [f for f in files if not first_20 or int(f.name[3:5]) < 20]


def expand_labels(onsets, durations, descriptions, epoch_sec=30):
    """One label per epoch from the hypnogram's (onset, duration, stage) runs."""
    start = np.asarray(onsets) / epoch_sec
    count = np.asarray(durations) / epoch_sec
    if np.any(start % 1) or np.any(count % 1):
        raise ValueError("hypnogram is not aligned to 30 s epochs")
    start, count = start.astype(int), count.astype(int)
    labels = np.full((start + count).max(), UNSCORED)
    for a, n, stage in zip(start, count, descriptions):
        labels[a : a + n] = LABELS[stage]
    return labels


def load(psg_path, channel):
    psg_path = Path(psg_path)
    # SC4ssNEO-PSG.edf: ss = subject, N = night
    hypnograms = list(psg_path.parent.glob(f"{psg_path.name[:7]}*-Hypnogram.edf"))
    if len(hypnograms) != 1:
        raise ValueError(f"{psg_path.name}: expected 1 hypnogram, found {len(hypnograms)}")
    for p in (psg_path, hypnograms[0]):
        with p.open("rb") as f:
            start = f.read(184)[168:184]
        if p == psg_path:
            psg_start = start
        elif start != psg_start:
            raise ValueError(f"{psg_path.name}: hypnogram starts at a different time")

    notes = mne.read_annotations(hypnograms[0])
    signal, fs = read_edf_channel(psg_path, channel)
    return Night(
        dataset="sleepedf",
        subject=f"sleepedf_{psg_path.name[3:5]}",
        night=int(psg_path.name[5]),
        channel=channel,
        signal=signal,
        fs=fs,
        labels=expand_labels(notes.onset, notes.duration, notes.description),
    )
