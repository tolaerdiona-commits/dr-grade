"""Phase 9 step 1: would labelling a few local photos fix v2 at a new clinic?

Uses the saved v2 IDRiD predictions (no inference, no GPU, no new read). Exploratory:
IDRiD has been read before, so this decides whether to go on, not what to claim.

    uv run python scripts/local_calibration.py \
        --predictions ~/dr-grade-kaggle/v2run/eval_v2/idrid/predictions.csv \
        --out outputs/phase9/idrid_local_calibration.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from dr_grade.evaluate import file_sha256
from dr_grade.operating_point import referral_metrics
from dr_grade.referral import local_calibration

IDRID_SHA256 = "9feda17b13b1a2c418ec4eeba94c088de61349e317a402b3e31d825783b39b1f"
PHASE8_THRESHOLD = 1.2838
N_LABELLED = (25, 50, 100, 200)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    path = Path(args.predictions).expanduser()
    if file_sha256(path) != IDRID_SHA256:
        raise RuntimeError(f"{path} is not the pinned v2 IDRiD predictions file")
    df = pd.read_csv(path)
    result = {
        "exploratory": True,
        "no_local_labels": referral_metrics(df.diagnosis, df.score >= PHASE8_THRESHOLD),
        "local": [local_calibration(df.diagnosis, df.score, n) for n in N_LABELLED],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
