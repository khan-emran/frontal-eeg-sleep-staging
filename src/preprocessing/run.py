"""Preprocess raw recordings into one .npz per night.

    python -m src.preprocessing.run sleepedf20
    python -m src.preprocessing.run sleepedf78
    python -m src.preprocessing.run isruc
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed

from . import isruc, sleepedf
from .common import STAGES, process

ROOT = Path(__file__).resolve().parents[2]


def convert(module, path, channel, cfg, out_dir):
    night = module.load(path, channel)
    data = process(night, cfg)
    np.savez(out_dir / f"{night.subject}_n{night.night}.npz", **data)
    counts = np.bincount(data["y"], minlength=len(STAGES))
    return {
        "subject": night.subject,
        "night": night.night,
        "epochs": len(data["y"]),
        **dict(zip(STAGES, counts.tolist())),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dataset", choices=["sleepedf20", "sleepedf78", "isruc"])
    ap.add_argument("--config", default=ROOT / "configs" / "default.yaml")
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.dataset == "isruc":
        module, key = isruc, "isruc"
        files = isruc.list_nights(cfg["paths"][key])
    else:
        module, key = sleepedf, "sleepedf"
        files = sleepedf.list_nights(cfg["paths"][key], first_20=args.dataset == "sleepedf20")
    if not files:
        raise SystemExit(f"No recordings found in {cfg['paths'][key]}")

    out_dir = ROOT / cfg["paths"]["processed"] / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = Parallel(n_jobs=args.jobs)(
        delayed(convert)(module, f, cfg["channels"][key], cfg, out_dir) for f in files
    )

    table = pd.DataFrame(rows)
    table_path = ROOT / "results" / "tables" / f"epochs_{args.dataset}.csv"
    table_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(table_path, index=False)
    print(f"{args.dataset}: {len(table)} nights, {table.subject.nunique()} subjects -> {out_dir}")
    print(table[["epochs", *STAGES]].sum().to_string())


if __name__ == "__main__":
    main()
