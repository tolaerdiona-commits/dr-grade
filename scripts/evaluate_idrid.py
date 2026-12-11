"""External validation on IDRiD disease grading (all 516 images); v1 weights by default.

    uv sync --group data      # pyarrow, to read the parquet files
    uv run python scripts/evaluate_idrid.py --out-dir outputs/eval_idrid

Downloads the pinned IDRiD mirror (HF `amin-nejad/idrid-disease-grading`, CC BY 4.0,
original: Porwal et al., IEEE Dataport 2018, doi:10.21227/H25W98) and the pinned v1
weights (or --weights: a best.pt or HF export, regression or CORN), writes the JPEGs to
DATA_DIR/images and scores them (--decoding, see dr_grade.heads.make_decoder). Nothing
is trained or tuned. Writes to OUT: metrics.json (aggregates only),
confusion_matrix.png, predictions.csv. IDRiD images stay out of git (data/ is ignored).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dr_grade.external import (
    IDRID_CITATION,
    IDRID_REPO,
    IDRID_REVISION,
    MODEL_REPO,
    MODEL_REVISION,
    download_idrid,
    download_model,
    evaluate_external,
    read_idrid_parquet,
    write_images,
)
from dr_grade.heads import DECODINGS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/external/idrid"))
    parser.add_argument(
        "--weights", type=Path, default=None,
        help="HF export dir or best.pt (default: download the pinned v1 weights)",
    )  # fmt: skip
    parser.add_argument("--out-dir", default="outputs/eval_idrid")
    parser.add_argument("--cache-dir", default="data/cache/idrid")
    parser.add_argument("--n-boot", type=int, default=2000, help="bootstrap resamples")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true", help="replace an existing run")
    parser.add_argument(
        "--decoding", choices=DECODINGS, default=None,
        help="default: the rule registered with the weights (Phase 7: fixed 0.5/1.5/2.5/3.5; "
        "v1: its saved thresholds); a conflicting value is refused. CORN: its count rule",
    )  # fmt: skip
    args = parser.parse_args()

    snapshot = download_idrid(args.data_dir / "hf")
    labels = write_images(read_idrid_parquet(snapshot), args.data_dir / "images")
    counts = labels.diagnosis.value_counts().sort_index().tolist()
    print(f"IDRiD: {len(labels)} images, grade counts 0-4: {counts}")
    weights = args.weights or download_model(args.data_dir.parent / "dr-grade-v1")
    provenance = {
        "data": {"repo": IDRID_REPO, "revision": IDRID_REVISION, "citation": IDRID_CITATION},
        "weights": (
            {"repo": MODEL_REPO, "revision": MODEL_REVISION}
            if args.weights is None
            else {"path": str(args.weights)}
        ),
    }
    metrics = evaluate_external(
        weights,
        labels,
        args.data_dir / "images",
        args.out_dir,
        args.cache_dir,
        n_boot=args.n_boot,
        num_workers=args.num_workers,
        overwrite=args.overwrite,
        provenance=provenance,
        decoding=args.decoding,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
