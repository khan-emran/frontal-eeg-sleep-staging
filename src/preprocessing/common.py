"""Steps shared by every dataset, so that all nights are processed identically."""

from dataclasses import dataclass
from math import gcd
from pathlib import Path

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

STAGES = ["W", "N1", "N2", "N3", "REM"]
UNSCORED = -1  # movement time, "?" or no annotation


@dataclass
class Night:
    """One recording, before filtering and epoching."""

    dataset: str
    subject: str  # unique across datasets: split train/test on this
    night: int
    channel: str
    signal: np.ndarray
    fs: float
    labels: np.ndarray  # one stage per 30 s epoch, UNSCORED if unknown
    labels_2: np.ndarray | None = None  # second scorer, if there is one


def read_edf_channel(path, channel):
    """Read one channel of a continuous EDF file. Returns (signal, fs).

    Works for any file extension, so ISRUC's .rec files need no renaming.
    """
    path = Path(path)
    with path.open("rb") as f:
        head = f.read(256)
        n_sig = int(head[252:256])
        sig_head = f.read(256 * n_sig)
    header_bytes = int(head[184:192])
    n_records = int(head[236:244])
    record_sec = float(head[244:252])

    fields, pos = [], 0
    for width in (16, 80, 8, 8, 8, 8, 8, 80, 8, 32):
        block = sig_head[pos : pos + width * n_sig].decode("latin-1")
        fields.append([block[i * width : (i + 1) * width].strip() for i in range(n_sig)])
        pos += width * n_sig
    labels, _, _, phys_min, phys_max, dig_min, dig_max, _, samples, _ = fields

    if channel not in labels:
        raise ValueError(f"{path.name}: no channel {channel!r}, found {labels}")
    i = labels.index(channel)
    samples = [int(s) for s in samples]
    expected = header_bytes + 2 * n_records * sum(samples)
    if path.stat().st_size != expected:
        raise ValueError(f"{path.name}: {path.stat().st_size} bytes, header says {expected}")

    raw = np.memmap(path, dtype="<i2", mode="r", offset=header_bytes)
    start = sum(samples[:i])
    digital = raw.reshape(n_records, sum(samples))[:, start : start + samples[i]]
    pmin, pmax, dmin, dmax = (float(v[i]) for v in (phys_min, phys_max, dig_min, dig_max))
    signal = (digital.astype(np.float64) - dmin) * (pmax - pmin) / (dmax - dmin) + pmin
    return signal.ravel(), samples[i] / record_sec


def filter_and_resample(signal, fs, target_fs, band, order):
    """Zero-phase band-pass, then resample to target_fs."""
    sos = butter(order, band, btype="bandpass", fs=fs, output="sos")
    signal = sosfiltfilt(sos, signal)
    if fs == target_fs:
        return signal
    if fs != int(fs) or target_fs != int(target_fs):
        raise ValueError(f"cannot resample {fs} Hz to {target_fs} Hz")
    up, down = int(target_fs), int(fs)
    g = gcd(up, down)
    return resample_poly(signal, up // g, down // g)


def kept_epochs(labels, margin):
    """Indices of scored epochs, from `margin` epochs before sleep to `margin` after.

    Unscored epochs are dropped before the margin is counted. This order gives the
    published Sleep-EDF totals (42,308 and 195,479 epochs).
    """
    scored = np.flatnonzero(labels != UNSCORED)
    asleep = np.flatnonzero(labels[scored] > 0)
    if asleep.size == 0:
        raise ValueError("recording contains no sleep")
    return scored[max(asleep[0] - margin, 0) : asleep[-1] + margin + 1]


def process(night, cfg):
    """Turn a Night into the arrays stored in its .npz file."""
    s = cfg["signal"]
    n = s["fs"] * s["epoch_sec"]
    x = filter_and_resample(night.signal, night.fs, s["fs"], s["band"], s["filter_order"])

    n_epochs = min(len(x) // n, len(night.labels))
    labels = night.labels[:n_epochs]
    idx = kept_epochs(labels, cfg["wake_margin_min"] * 60 // s["epoch_sec"])

    x = x[: n_epochs * n].reshape(n_epochs, n)[idx]
    mean, std = x.mean(), x.std()
    out = {
        "x": ((x - mean) / std).astype(np.float32),
        "y": labels[idx].astype(np.int8),
        "epoch_index": idx.astype(np.int32),  # position in the recording; gaps = dropped
        "dataset": night.dataset,
        "subject": night.subject,
        "night": night.night,
        "channel": night.channel,
        "fs": s["fs"],
        "mean": mean,
        "std": std,
    }
    if night.labels_2 is not None:
        out["y_scorer2"] = night.labels_2[idx].astype(np.int8)
    return out
