"""Evaluate a checkpoint once on the test split (Phase 4).

python scripts/evaluate.py --checkpoint best.pt --data-dir DIR --out-dir OUT

DIR holds Kaggle's APTOS `train.csv` and `train_images/`. The val split is re-scored
first and must reproduce the checkpoint's val QWK, otherwise the run stops before the
test split is read. Writes to OUT: metrics.json (aggregates only), confusion_matrix.png,
gradcam_correct.png, gradcam_wrong.png, predictions.csv and gallery.csv (per-image
labels: never commit these or the Grad-CAM images).
"""

from __future__ import annotations

import argparse
import json

from dr_grade.evaluate import evaluate_test
from dr_grade.heads import DECODINGS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="best.pt from Phase 3")
    parser.add_argument("--data-dir", required=True, help="dir with train.csv, train_images/")
    parser.add_argument("--out-dir", default="outputs/eval")
    parser.add_argument("--cache-dir", default="data/cache", help="preprocessed image cache")
    parser.add_argument("--splits-csv", default="data/splits.csv")
    parser.add_argument("--n-boot", type=int, default=2000, help="bootstrap resamples")
    parser.add_argument(
        "--val-tolerance", type=float, default=0.01,
        help="max |val QWK - checkpoint val QWK| before the run stops (training used fp16)",
    )  # fmt: skip
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--overwrite", action="store_true", help="replace an existing run")
    parser.add_argument(
        "--decoding", choices=DECODINGS, default=None,
        help="default: the rule registered with the weights (Phase 7: fixed 0.5/1.5/2.5/3.5; "
        "v1: its saved thresholds); a conflicting value is refused. CORN: its count rule",
    )  # fmt: skip
    args = parser.parse_args()
    metrics = evaluate_test(
        args.checkpoint,
        args.data_dir,
        args.out_dir,
        args.cache_dir,
        args.splits_csv,
        n_boot=args.n_boot,
        val_tolerance=args.val_tolerance,
        num_workers=args.num_workers,
        overwrite=args.overwrite,
        decoding=args.decoding,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
