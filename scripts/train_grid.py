"""Phase 7 grid: train every recipe x seed and apply the pre-registered selection rule.

python scripts/train_grid.py --grid configs/phase7_grid.yaml --data-dir DIR --out-dir OUT

DIR holds Kaggle's APTOS `train.csv` and `train_images/`. Each run goes to OUT/<run_id>/
(log.csv, summary.json, best.pt); finished runs are skipped, so the command can be
re-run after an interruption. OUT also gets grid_summary.csv (one row per run),
recipes.csv (means over seeds) and selection.json. Train and val splits only.
"""

from __future__ import annotations

import argparse
import json

from dr_grade.config import parse_overrides
from dr_grade.grid import run_grid


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", default="configs/phase7_grid.yaml")
    parser.add_argument("--data-dir", required=True, help="dir with train.csv, train_images/")
    parser.add_argument("--out-dir", default="checkpoints/phase7")
    parser.add_argument("--cache-dir", default="data/cache", help="preprocessed image cache")
    parser.add_argument("--splits-csv", default="data/splits.csv")
    parser.add_argument(
        "--set", nargs="*", default=[], metavar="KEY=VALUE",
        help="override config values for every run (e.g. epochs=1 for a dry run)",
    )  # fmt: skip
    args = parser.parse_args()
    df, selection = run_grid(
        args.grid,
        args.data_dir,
        args.out_dir,
        args.cache_dir,
        args.splits_csv,
        overrides=parse_overrides(args.set),
    )
    print(df.to_string(index=False))
    print(json.dumps(selection, indent=2))


if __name__ == "__main__":
    main()
