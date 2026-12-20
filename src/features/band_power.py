"""Hand-designed features, computed from one 30 s epoch at a time.

Band powers are relative. Amplitude features are relative to the night, because
each night is z-scored. Nothing depends on a recording's absolute units.
"""

import numpy as np
from scipy.signal import spectrogram
from scipy.stats import kurtosis, skew

BANDS = {
    "slow": (0.5, 1.0),
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 12.0),
    "sigma": (12.0, 15.0),
    "beta": (15.0, 30.0),
}
EPS = 1e-10


def extract(x, fs=100):
    """x: (epochs, samples). Returns {feature name: (epochs,) array}."""
    x = np.asarray(x, dtype=np.float64)
    f, _, p = spectrogram(x, fs, nperseg=4 * fs, noverlap=2 * fs, axis=-1)  # epoch, freq, time
    keep = (f >= 0.5) & (f < 30)
    f, p = f[keep], p[:, keep]
    psd = p.mean(axis=2)
    total = psd.sum(axis=1) + EPS

    out, power = {}, {}
    for name, (lo, hi) in BANDS.items():
        in_band = (f >= lo) & (f < hi)
        power[name] = psd[:, in_band].sum(axis=1)
        out[f"rel_{name}"] = power[name] / total
        # Short events (spindles, blinks, arousals) make band power uneven over time
        course = p[:, in_band].sum(axis=1)
        out[f"burst_{name}"] = np.log((course.max(axis=1) + EPS) / (np.median(course, axis=1) + EPS))

    def log_ratio(a, b):
        return np.log((sum(power[k] for k in a) + EPS) / (sum(power[k] for k in b) + EPS))

    out["delta_beta"] = log_ratio(["slow", "delta"], ["beta"])
    out["delta_theta"] = log_ratio(["slow", "delta"], ["theta"])
    out["theta_alpha"] = log_ratio(["theta"], ["alpha"])
    out["alpha_beta"] = log_ratio(["alpha"], ["beta"])
    out["sigma_beta"] = log_ratio(["sigma"], ["beta"])

    prob = psd / total[:, None]
    out["spectral_entropy"] = -(prob * np.log(prob + EPS)).sum(axis=1) / np.log(len(f))
    cumulative = np.cumsum(prob, axis=1)
    out["median_freq"] = f[(cumulative >= 0.5 - 1e-6).argmax(axis=1)]
    out["edge_freq_95"] = f[(cumulative >= 0.95 - 1e-6).argmax(axis=1)]

    d1, d2 = np.diff(x, axis=1), np.diff(x, n=2, axis=1)
    std = x.std(axis=1) + EPS
    mobility = d1.std(axis=1) / std
    out["log_std"] = np.log(std)
    out["log_peak"] = np.log(np.abs(x).max(axis=1) + EPS)
    out["mobility"] = mobility
    out["complexity"] = d2.std(axis=1) / (d1.std(axis=1) + EPS) / (mobility + EPS)
    out["zero_crossings"] = (np.diff(np.signbit(x), axis=1)).mean(axis=1)
    out["skewness"] = np.nan_to_num(skew(x, axis=1))
    out["kurtosis"] = np.nan_to_num(kurtosis(x, axis=1))
    return out
