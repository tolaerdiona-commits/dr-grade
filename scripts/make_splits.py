"""Write the seeded, stratified 70/15/15 split to data/splits.csv.

    uv run python scripts/make_splits.py

The split is frozen once committed: the script refuses to overwrite it without --force.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from dr_grade.data import DEFAULT_SEED, make_splits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--labels", type=Path, default=Path("data/raw/train.csv"))
    parser.add_argument("--out", type=Path, default=Path("data/splits.csv"))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--force", action="store_true", help="overwrite an existing split")
    args = parser.parse_args()

    if args.out.exists() and not args.force:
        sys.exit(f"{args.out} exists; the split is frozen (use --force to overwrite)")

    labels = pd.read_csv(args.labels)
    splits = make_splits(labels, seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    splits.to_csv(args.out, index=False)

    # Per-split class counts, for docs/data.md.
    merged = splits.merge(labels, on="id_code")
    table = pd.crosstab(merged["diagnosis"], merged["split"], margins=True)
    table = table[["train", "val", "test", "All"]]
    print(f"wrote {len(splits)} rows to {args.out} (seed {args.seed})\n")
    print(table.to_string())


if __name__ == "__main__":
    main()
