"""Phase 9, Gate B: train on APTOS + Morocco + Paraguay, hold out IDRiD.

python scripts/phase9_gate_b.py --aptos-dir DIR --baseline-dir GRID_OUTPUT

DIR holds Kaggle's APTOS `train.csv` and `train_images/`. GRID_OUTPUT is the Phase 7
output with `corn_bgoff_s42/best.pt`, `..._s43` and `..._s44`: the APTOS-only baseline.
Finished runs are skipped, so the command can be repeated after an interruption.

OUT gets `<run>/` (log.csv, summary.json, best.pt), `data.json` (counts, dataset
versions, label noise), `gate_b.json` (aggregates only) and `idrid_scores.csv`.
The fresh clinics are used for training here and are never scored as held-out clinics.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dr_grade.clinics import (
    MIRRORS,
    PARAGUAY_TO_GRADE,
    cache_clinic,
    check_counts,
    morocco_label_noise,
    read_clinic,
    read_original_labels,
    write_fold,
)
from dr_grade.config import load_config, parse_overrides
from dr_grade.data import load_split
from dr_grade.dataset import cache_images
from dr_grade.evaluate import _json_safe, file_sha256, load_model
from dr_grade.external import IDRID_REVISION, download_idrid
from dr_grade.train import _git_commit, train
from dr_grade.unsure import choose_signal, combine_seeds, evaluate_system, outputs_and_features

SEEDS = (42, 43, 44)
HOLDOUT = "idrid"
TRAIN_CLINICS = ("morocco", "paraguay")
V2_SHA256 = "7c5916ec10e25ca03b9c43ffc0c16fdcdd7ffe359fe766537da90320dfe3a551"  # s44


def download(clinic: str, root: Path) -> tuple[Path, str]:
    """Fetch a clinic's parquet files; return the folder and the exact dataset version."""
    if clinic == "idrid":
        return download_idrid(root / clinic), IDRID_REVISION
    from huggingface_hub import HfApi, snapshot_download

    revision = HfApi().dataset_info(MIRRORS[clinic]).sha
    path = snapshot_download(
        MIRRORS[clinic], repo_type="dataset", revision=revision,
        local_dir=str(root / clinic), allow_patterns=["data/*", "README.md"],
    )  # fmt: skip
    return Path(path), revision


def score_system(checkpoints, train_df, val_df, new_df, image_dir, device, workers):
    """Val scores and the held-out clinic's score and signals for three checkpoints."""
    val, new = [], []
    for path in checkpoints:
        model, cfg, ckpt = load_model(path, device)
        if cfg.loss != "corn" or cfg.ben_graham:
            raise RuntimeError(f"{path}: expected the v2 recipe, got {cfg}")
        run = lambda df, m=model: outputs_and_features(  # noqa: E731
            m, df, image_dir, device, num_workers=workers
        )
        _, train_feats = run(train_df)
        probs, _ = run(val_df)
        val.append(probs.sum(1))
        probs, feats = run(new_df)
        new.append({"probs": probs, "features": feats, "train_features": train_feats})
        print(f"scored {path} (epoch {ckpt['epoch']}, val QWK {ckpt['val_qwk']:.4f})", flush=True)
    return np.mean(val, axis=0), combine_seeds(new)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aptos-dir", required=True)
    parser.add_argument("--baseline-dir", required=True)
    parser.add_argument("--out-dir", default="checkpoints/phase9_gate_b")
    parser.add_argument("--download-dir", default="data/external")
    parser.add_argument("--cache-dir", default="data/cache")
    parser.add_argument("--splits-csv", default="data/splits.csv")
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    out, aptos = Path(args.out_dir), Path(args.aptos_dir)
    out.mkdir(parents=True, exist_ok=True)
    overrides = parse_overrides(args.set)
    if {"loss", "ben_graham", "seed"} & set(overrides):
        raise SystemExit("the recipe and seeds are fixed in docs/plan.md")
    size = load_config(args.config, **overrides).image_size
    baseline = [Path(args.baseline_dir, f"corn_bgoff_s{s}", "best.pt") for s in SEEDS]
    for path in baseline:
        if not path.exists():
            raise FileNotFoundError(path)
    if file_sha256(baseline[SEEDS.index(44)]) != V2_SHA256:  # fail before hours of training
        raise RuntimeError("the baseline seed 44 is not the published v2 checkpoint")

    # 1. Photos of every clinic, preprocessed into one cache.
    info, frames = {"git_commit": _git_commit(), "clinics": {}}, {}
    for clinic in (HOLDOUT, *TRAIN_CLINICS):
        path, revision = download(clinic, Path(args.download_dir))
        original = read_original_labels(clinic, path)
        check_counts(clinic, original["label"])
        frames[clinic] = cache_clinic(
            read_clinic(clinic, path), args.cache_dir, size, workers=args.workers
        )
        grades = np.bincount(frames[clinic]["diagnosis"], minlength=5).tolist()
        info["clinics"][clinic] = {"revision": revision, "used_per_grade": grades}
        if clinic == "morocco":
            info["clinics"][clinic]["repeated_photos"] = morocco_label_noise(original)
        print(clinic, info["clinics"][clinic], flush=True)
    info["paraguay_to_grade"] = PARAGUAY_TO_GRADE
    new_df = frames.pop(HOLDOUT)

    aptos_split = {s: load_split(s, args.splits_csv, aptos / "train.csv") for s in ("train", "val")}
    image_dir = cache_images(
        [*aptos_split["train"].id_code, *aptos_split["val"].id_code],
        aptos / "train_images", args.cache_dir, size, workers=args.workers,
    )  # fmt: skip
    fold = out / "fold"
    counts = write_fold(frames, HOLDOUT, aptos / "train.csv", args.splits_csv, fold)
    info["fold"] = counts.to_dict("index")
    print(counts, flush=True)
    (out / "data.json").write_text(json.dumps(info, indent=2) + "\n")

    # 2. The v2 recipe, three seeds.
    multi = []
    for seed in SEEDS:
        run_dir = out / f"multi_s{seed}"
        multi.append(run_dir / "best.pt")
        if (run_dir / "summary.json").exists():
            print(f"[gate B] seed {seed}: done, skipping", flush=True)
            continue
        cfg = load_config(args.config, **{**overrides, "loss": "corn", "seed": seed})
        train(cfg, fold, run_dir, args.cache_dir, fold / "splits.csv")

    # 3. Both systems on IDRiD (development set: read before, no headline claims).
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pools = {
        "aptos_only": (baseline, aptos_split["train"], aptos_split["val"]),
        "multi": (
            multi,
            *(load_split(s, fold / "splits.csv", fold / "train.csv") for s in ("train", "val")),
        ),
    }
    result = {"holdout": HOLDOUT, "git_commit": _git_commit(), "systems": {}}
    scores = new_df[["id_code", "diagnosis"]].copy()
    for name, (checkpoints, train_df, val_df) in pools.items():
        val_scores, new = score_system(
            checkpoints, train_df, val_df, new_df, image_dir, device, args.workers
        )
        result["systems"][name] = evaluate_system(
            val_df.diagnosis, val_scores, new_df.diagnosis, new
        )
        for key, values in new.items():
            scores[f"{name}_{key}"] = values
    result["chosen"] = choose_signal(result["systems"]["multi"])
    scores.to_csv(out / "idrid_scores.csv", index=False)
    (out / "gate_b.json").write_text(json.dumps(_json_safe(result), indent=2) + "\n")
    print(json.dumps(_json_safe(result), indent=2))


if __name__ == "__main__":
    main()
