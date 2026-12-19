"""Phase 8: referable-DR operating point for v2 (rule in docs/plan.md, Phase 8).

Two steps, run separately:

1. `val`: score APTOS val with the v2 checkpoint, check the val QWK reproduces the
   checkpoint's, pick t (highest threshold with >= 95% val referable sensitivity) and
   report val numbers. Writes `operating_point_val.json` (aggregates) and
   `val_scores.csv` (per image, stays out of the repo). Refuses to overwrite: t is
   chosen once.

       uv run python scripts/operating_point.py val \
           --checkpoint checkpoints/phase7/corn_bgoff_s44/best.pt --out-dir outputs/phase8

2. `apply`: apply that t once to the saved 2026-12-18 v2 predictions (no inference),
   next to the count rule. Checks each file's sha256 against the one in the plan.

       uv run python scripts/operating_point.py apply --out-dir outputs/phase8 \
           --predictions aptos_test ~/dr-grade-kaggle/v2run/eval_v2/aptos_test/predictions.csv \
           --predictions idrid ~/dr-grade-kaggle/v2run/eval_v2/idrid/predictions.csv
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from dr_grade.data import load_split
from dr_grade.dataset import cache_images
from dr_grade.evaluate import _outputs, decode, file_sha256, load_model
from dr_grade.heads import CornHead
from dr_grade.metrics import qwk
from dr_grade.operating_point import SCORE_DECIMALS, compare_rules, pick_threshold
from dr_grade.train import _git_commit

CHECKPOINT_SHA256 = "7c5916ec10e25ca03b9c43ffc0c16fdcdd7ffe359fe766537da90320dfe3a551"
PREDICTIONS_SHA256 = {
    "aptos_test": "47b68b17bdb55aefab9e72722af6b22d3b0078027a0f9a1c42a286cd209a1b53",
    "idrid": "9feda17b13b1a2c418ec4eeba94c088de61349e317a402b3e31d825783b39b1f",
}
TARGET_SENSITIVITY = 0.95
N_BOOT, BOOT_SEED = 2000, 0
VAL_TOLERANCE = 0.01


def _write_new(path: Path, obj: dict) -> None:
    if path.exists():
        raise FileExistsError(f"{path} exists: Phase 8 steps run once")
    path.write_text(json.dumps(obj, indent=2) + "\n")


def run_val(args) -> None:
    out_dir = Path(args.out_dir)
    out_path = out_dir / "operating_point_val.json"
    if out_path.exists():
        raise FileExistsError(f"{out_path} exists: t is chosen once")
    sha = file_sha256(args.checkpoint)
    if sha != CHECKPOINT_SHA256:
        raise RuntimeError(f"checkpoint sha256 {sha} is not the v2 checkpoint")
    t0 = time.time()
    device = torch.device("cpu")
    model, cfg, ckpt = load_model(args.checkpoint, device)
    if cfg.loss != "corn":
        raise RuntimeError(f"expected a CORN checkpoint, got loss={cfg.loss!r}")
    data_dir = Path(args.data_dir)
    val_df = load_split("val", args.splits_csv, data_dir / "train.csv")
    image_dir = cache_images(
        list(val_df.id_code), data_dir / "train_images", args.cache_dir, cfg.image_size,
        cfg.ben_graham, workers=max(args.num_workers, 1),
    )  # fmt: skip
    outputs = _outputs(model, val_df, image_dir, device, args.batch_size, args.num_workers)
    scores, grades = decode(CornHead(), outputs)
    scores = np.round(scores, SCORE_DECIMALS)
    y = val_df.diagnosis.to_numpy()

    val_qwk = qwk(y, grades)
    expected = float(ckpt["val_qwk"])
    print(f"val check: QWK {val_qwk:.4f} vs checkpoint {expected:.4f}", flush=True)
    if abs(val_qwk - expected) > VAL_TOLERANCE:
        raise RuntimeError("val QWK does not reproduce the checkpoint's: t was not picked")

    t = pick_threshold(y, scores, TARGET_SENSITIVITY)
    out_dir.mkdir(parents=True, exist_ok=True)
    val_df.assign(score=scores, pred=grades).to_csv(out_dir / "val_scores.csv", index=False)
    result = {
        "phase": 8,
        "split": "val",
        "n": int(len(y)),
        "n_referable": int((y >= 2).sum()),
        "rule": "refer if CORN expected grade (4 decimals) >= t; t = highest value with "
        f">= {TARGET_SENSITIVITY:.0%} referable sensitivity on val",
        "threshold": t,
        "val_check": {"qwk_count_rule": val_qwk, "expected_qwk": expected},
        "bootstrap": {"n_boot": N_BOOT, "seed": BOOT_SEED, "level": 0.95},
        "rules": compare_rules(y, scores, grades, t, N_BOOT, BOOT_SEED),
        "checkpoint": {"path": str(args.checkpoint), "sha256": sha},
        "device": str(device),
        "git_commit": _git_commit(),
        "seconds": round(time.time() - t0, 1),
    }
    _write_new(out_path, result)
    print(json.dumps(result, indent=2))


def run_apply(args) -> None:
    out_dir = Path(args.out_dir)
    val = json.loads((out_dir / "operating_point_val.json").read_text())
    t = float(val["threshold"])
    out_path = out_dir / "operating_point_applied.json"
    if out_path.exists():
        raise FileExistsError(f"{out_path} exists: t is applied once")
    result = {"phase": 8, "threshold": t, "git_commit": _git_commit(), "sets": {}}
    for name, path in args.predictions:
        sha = file_sha256(Path(path).expanduser())
        if PREDICTIONS_SHA256.get(name) != sha:
            raise RuntimeError(f"{name}: sha256 {sha} is not the pinned v2 predictions file")
        df = pd.read_csv(Path(path).expanduser())
        result["sets"][name] = {
            "n": int(len(df)),
            "predictions_sha256": sha,
            "rules": compare_rules(df.diagnosis, df.score, df.pred, t, N_BOOT, BOOT_SEED),
        }
    _write_new(out_path, result)
    print(json.dumps(result, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="step", required=True)
    v = sub.add_parser("val", help="score val and pick t")
    v.add_argument("--checkpoint", required=True)
    v.add_argument("--out-dir", required=True)
    v.add_argument("--data-dir", default="data/raw")
    v.add_argument("--cache-dir", default="data/cache")
    v.add_argument("--splits-csv", default="data/splits.csv")
    v.add_argument("--batch-size", type=int, default=16)
    v.add_argument("--num-workers", type=int, default=2)
    a = sub.add_parser("apply", help="apply t once to the saved test and IDRiD predictions")
    a.add_argument("--out-dir", required=True)
    a.add_argument("--predictions", nargs=2, action="append", required=True,
                   metavar=("NAME", "CSV"))  # fmt: skip
    args = parser.parse_args()
    run_val(args) if args.step == "val" else run_apply(args)


if __name__ == "__main__":
    main()
