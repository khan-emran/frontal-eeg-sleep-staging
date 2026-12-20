import numpy as np
import pytest

from src.preprocessing.common import (
    UNSCORED, Night, filter_and_resample, kept_epochs, process, read_edf_channel,
)
from src.preprocessing.isruc import read_labels
from src.preprocessing.sleepedf import expand_labels

CFG = {
    "signal": {"fs": 100, "band": [0.3, 35.0], "filter_order": 4, "epoch_sec": 30},
    "wake_margin_min": 1,
}


def write_edf(path, channels, fs, seconds):
    """channels: {label: int16 array}; physical range is a tenth of digital."""
    n = len(channels)
    head = "0".ljust(8) + " " * 160 + "01.01.0100.00.00" + str(256 * (n + 1)).ljust(8)
    head += " " * 44 + str(seconds).ljust(8) + "1".ljust(8) + str(n).ljust(4)
    for width, value in [(16, None), (80, ""), (8, "uV"), (8, "-3276.8"), (8, "3276.7"),
                         (8, "-32768"), (8, "32767"), (80, ""), (8, str(fs)), (32, "")]:
        head += "".join((c if value is None else value).ljust(width) for c in channels)
    data = np.stack([v.reshape(seconds, fs) for v in channels.values()], axis=1)
    path.write_bytes(head.encode("latin-1") + data.astype("<i2").tobytes())


def test_edf_reader_picks_channel_and_scales(tmp_path):
    a, b = np.arange(500), -np.arange(500)
    write_edf(tmp_path / "x.rec", {"A": a, "B": b}, fs=100, seconds=5)
    signal, fs = read_edf_channel(tmp_path / "x.rec", "B")
    assert fs == 100
    np.testing.assert_allclose(signal, b / 10, atol=1e-9)


def test_edf_reader_rejects_truncated_file_and_missing_channel(tmp_path):
    path = tmp_path / "x.rec"
    write_edf(path, {"A": np.arange(500)}, fs=100, seconds=5)
    with pytest.raises(ValueError, match="no channel"):
        read_edf_channel(path, "B")
    path.write_bytes(path.read_bytes()[:-10])
    with pytest.raises(ValueError, match="header says"):
        read_edf_channel(path, "A")


def test_filter_keeps_band_and_removes_the_rest():
    t = np.arange(0, 60, 1 / 200)
    for freq, kept in [(0.02, False), (10, True), (60, False)]:
        y = filter_and_resample(np.sin(2 * np.pi * freq * t), 200, 100, [0.3, 35], 4)
        assert len(y) == 6000
        assert (y[1000:-1000].std() > 0.6) == kept


def test_sleepedf_labels_merge_n3_and_drop_unscored():
    labels = expand_labels(
        [0, 60, 90, 120, 150, 180], [60, 30, 30, 30, 30, 30],
        ["Sleep stage W", "Sleep stage 3", "Sleep stage 4", "Sleep stage R",
         "Movement time", "Sleep stage ?"],
    )
    assert labels.tolist() == [0, 0, 3, 3, 4, UNSCORED, UNSCORED]
    with pytest.raises(ValueError, match="aligned"):
        expand_labels([10], [30], ["Sleep stage W"])


def test_isruc_labels_map_rem(tmp_path):
    (tmp_path / "1_1.txt").write_text("0\n1\n2\n3\n5\n")
    assert read_labels(tmp_path / "1_1.txt").tolist() == [0, 1, 2, 3, 4]


def test_trimming_keeps_margin_and_drops_unscored():
    labels = np.array([0, 0, 0, 0, 2, UNSCORED, 4, 0, 0, 0])
    assert kept_epochs(labels, margin=2).tolist() == [2, 3, 4, 6, 7, 8]
    # an unscored epoch inside the margin does not use it up
    assert kept_epochs(np.array([0, 0, 0, UNSCORED, 2, 0]), margin=2).tolist() == [1, 2, 4, 5]


def test_process_aligns_epochs_with_labels():
    # Amplitude encodes the epoch, so a shifted epoch would be caught
    labels = np.array([0, 0, 0, 0, 1, 2, UNSCORED, 3, 4, 0, 0, 0, 0])
    amp = np.arange(1, len(labels) + 1)
    t = np.arange(len(labels) * 6000) / 200
    signal = np.sin(2 * np.pi * 10 * t) * np.repeat(amp, 6000)
    out = process(Night("d", "s", 1, "c", signal, 200, labels, labels), CFG)
    assert out["epoch_index"].tolist() == [2, 3, 4, 5, 7, 8, 9, 10]
    assert out["y"].tolist() == out["y_scorer2"].tolist() == [0, 0, 1, 2, 3, 4, 0, 0]
    assert out["x"].shape == (8, 3000) and out["x"].dtype == np.float32
    assert abs(out["x"].mean()) < 1e-5 and abs(out["x"].std() - 1) < 1e-5
    ratio = out["x"].std(axis=1) / amp[out["epoch_index"]]
    np.testing.assert_allclose(ratio, ratio[0], rtol=0.02)
