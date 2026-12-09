"""Re-draw the aggregate plots from a metrics.json (no data or model needed).

python scripts/plot_results.py --metrics docs/metrics_test.json --out-dir docs/assets

Only the confusion matrix is drawn: it is built from counts, so it can be committed.
Grad-CAM images show the fundus photos themselves and stay out of the repo.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from dr_grade.plots import plot_confusion_matrix


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", required=True)
    parser.add_argument("--out-dir", default="docs/assets")
    args = parser.parse_args()
    metrics = json.loads(Path(args.metrics).read_text())
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = plot_confusion_matrix(
        np.asarray(metrics["confusion_matrix"]), out / "confusion_matrix.png"
    )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
