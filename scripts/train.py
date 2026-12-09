"""Train the baseline: python scripts/train.py --config configs/baseline.yaml --data-dir DIR.

DIR holds Kaggle's APTOS `train.csv` and `train_images/`. Outputs (log.csv, best.pt,
summary.json) go to --out-dir, which must not be inside the repo's tracked files.
"""

from __future__ import annotations

import argparse

import yaml

from dr_grade.config import load_config
from dr_grade.train import train


def parse_overrides(items: list[str]) -> dict:
    overrides = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"--set expects key=value, got {item!r}")
        overrides[key] = yaml.safe_load(value)
    return overrides


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--data-dir", required=True, help="dir with train.csv, train_images/")
    parser.add_argument("--out-dir", default="checkpoints/baseline")
    parser.add_argument("--cache-dir", default="data/cache", help="preprocessed image cache")
    parser.add_argument("--splits-csv", default="data/splits.csv")
    parser.add_argument(
        "--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config values"
    )
    args = parser.parse_args()
    cfg = load_config(args.config, **parse_overrides(args.set))
    train(cfg, args.data_dir, args.out_dir, args.cache_dir, args.splits_csv)


if __name__ == "__main__":
    main()
