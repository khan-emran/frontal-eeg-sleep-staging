"""Pack the project for Colab.

    python -m src.colab_bundle          # data (1.2 GB) and code
    python -m src.colab_bundle --code   # code only, after changing it

Writes data/colab/colab_bundle.zip (data) and data/colab/colab_code.zip (code and
the Random Forest and XGBoost predictions). Upload both to Google Drive.
"""

import argparse
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .data import PROCESSED

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "colab"


def pack_data():
    packed = []
    for dataset in ("isruc", "sleepedf78"):
        files = sorted((PROCESSED / dataset).glob("*.npz"))
        if not files:
            raise SystemExit(f"Run first: python -m src.preprocessing.run {dataset}")
        xs, infos = [], []
        for f in files:
            with np.load(f) as z:
                xs.append(z["x"].astype(np.float16))
                infos.append(pd.DataFrame({
                    "subject": str(z["subject"]), "night": int(z["night"]),
                    "epoch_index": z["epoch_index"], "y": z["y"],
                }))
        x, info = np.concatenate(xs), pd.concat(infos)
        assert np.isfinite(x).all() and len(x) == len(info)
        np.save(OUT / f"{dataset}_x.npy", x)
        info.to_csv(OUT / f"{dataset}_info.csv", index=False)
        packed += [OUT / f"{dataset}_x.npy", OUT / f"{dataset}_info.csv"]
        print(dataset, x.shape)

    with zipfile.ZipFile(OUT / "colab_bundle.zip", "w", zipfile.ZIP_STORED) as z:
        for p in packed:
            z.write(p, f"data/{p.name}")


def pack_code():
    baselines = [p for m in ("rf", "xgb") for p in (ROOT / "results" / "predictions").glob(f"{m}_*.csv*")]
    with zipfile.ZipFile(OUT / "colab_code.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in [*sorted((ROOT / "src").rglob("*.py")), ROOT / "configs" / "default.yaml"]:
            z.write(p, p.relative_to(ROOT))
        for p in baselines:
            z.write(p, f"baselines/{p.name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--code", action="store_true", help="skip the data")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not args.code:
        pack_data()
    pack_code()
    for p in sorted(OUT.glob("*.zip")):
        print(p, f"{p.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
