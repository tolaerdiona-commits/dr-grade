"""Paired bootstrap of model B minus model A from saved per-image predictions.

No model is run and no image is read: the inputs are the `predictions.csv` files that
`scripts/evaluate.py` and `scripts/evaluate_idrid.py` already wrote (columns `id_code`,
`diagnosis`, `pred`). Each resample of image ids is applied to both models, so the CI is
for the difference itself, not two separate intervals.

python scripts/paired_bootstrap.py \
    --pair aptos_test v1/predictions.csv v2/predictions.csv \
    --pair idrid v1_idrid/predictions.csv v2_idrid/predictions.csv \
    --out outputs/paired_bootstrap.json

The per-image CSVs stay out of the repo (APTOS rule 7.B); the printed table and the
JSON are aggregates only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from dr_grade.evaluate import paired_bootstrap_diff

METRICS = {
    "qwk": "QWK",
    "accuracy": "Accuracy",
    "sensitivity": "Referable sensitivity",
    "specificity": "Referable specificity",
    "recall_0": "Recall grade 0",
    "recall_4": "Recall grade 4",
}


def load_pair(path_a: str | Path, path_b: str | Path) -> pd.DataFrame:
    """Join two prediction files on `id_code`; ids and labels must match one-to-one."""
    cols = ["id_code", "diagnosis", "pred"]
    a, b = pd.read_csv(path_a, usecols=cols), pd.read_csv(path_b, usecols=cols)
    for name, df in (("A", a), ("B", b)):
        if not df["id_code"].is_unique:
            raise ValueError(f"{name}: duplicate id_code values")
    if set(a["id_code"]) != set(b["id_code"]):
        raise ValueError(
            f"id sets differ: {len(set(a['id_code']) - set(b['id_code']))} only in A, "
            f"{len(set(b['id_code']) - set(a['id_code']))} only in B"
        )
    joined = a.merge(b, on="id_code", suffixes=("_a", "_b"), validate="one_to_one")
    if not (joined["diagnosis_a"] == joined["diagnosis_b"]).all():
        raise ValueError("the two files disagree on some labels")
    return joined


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pair",
        nargs=3,
        action="append",
        required=True,
        metavar=("NAME", "CSV_A", "CSV_B"),
        help="a set name and the A (baseline) and B prediction files; repeatable",
    )
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", help="optional JSON file for the aggregate results")
    args = parser.parse_args()

    results = {}
    for name, path_a, path_b in args.pair:
        df = load_pair(path_a, path_b)
        diff = paired_bootstrap_diff(
            df["diagnosis_a"], df["pred_a"], df["pred_b"], n_boot=args.n_boot, seed=args.seed
        )
        results[name] = {"n": len(df), **{k: diff[k] for k in METRICS}}
        print(f"\n{name} (n = {len(df)}, {args.n_boot} paired resamples, seed {args.seed})")
        print(f"{'metric':<24}{'A':>8}{'B':>8}{'B - A':>9}  95% CI of B - A    excludes 0")
        for key, label in METRICS.items():
            d = diff[key]
            lo, hi = d["ci95"]
            excl = "yes" if lo > 0 or hi < 0 else "no"
            print(
                f"{label:<24}{d['a']:>8.4f}{d['b']:>8.4f}{d['diff']:>+9.4f}"
                f"  [{lo:+.4f}, {hi:+.4f}]  {excl}"
            )
    if args.out:
        meta = {"n_resamples": args.n_boot, "seed": args.seed, "method": "paired percentile"}
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"bootstrap": meta, **results}, indent=2) + "\n")
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
