"""Fine-tune a timm backbone with a regression (v1) or CORN ordinal (Phase 7) head.

Uses the train and val splits only. The best epoch is picked by val QWK with the
head's fixed decoding (regression: thresholds 0.5, 1.5, 2.5, 3.5; CORN: its count
rule, see `dr_grade.heads`). For a regression head, the rounding thresholds are then
tuned on the best epoch's val predictions and stored in the checkpoint (v1 used them;
Phase 7 does not).
"""

from __future__ import annotations

import csv
import json
import math
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import timm
import torch
from torch import nn
from torch.utils.data import DataLoader

from dr_grade.config import TrainConfig
from dr_grade.data import load_split
from dr_grade.dataset import FundusDataset, cache_images
from dr_grade.heads import REGISTERED_DECODING, RegressionHead, make_head
from dr_grade.metrics import DEFAULT_THRESHOLDS, optimize_thresholds, per_class_recall, qwk

LOG_FIELDS = ("epoch", "lr", "train_loss", "val_loss", "val_qwk", "val_recall_4", "seconds")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 - seeds the legacy global RNG for libraries
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(cfg: TrainConfig) -> nn.Module:
    """Backbone with as many outputs as the config's head needs (1, or 4 for CORN)."""
    return timm.create_model(
        cfg.model_name,
        pretrained=cfg.pretrained,
        num_classes=make_head(cfg.loss).num_outputs,
        drop_rate=cfg.drop_rate,
    )


def warmup_cosine(optimizer, warmup_steps: int, total_steps: int):
    """Linear warmup to the base LR, then cosine decay to zero (stepped per batch)."""

    def factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


@torch.no_grad()
def predict(model, loader, device, use_amp: bool, head) -> tuple[np.ndarray, np.ndarray, float]:
    """Return continuous scores, decoded grades and the mean loss over `loader`."""
    model.eval()
    scores, grades, total, count = [], [], 0.0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            out = model(x)
        out = out.float()
        total += head.loss(out, y).item() * len(y)
        count += len(y)
        scores.append(head.score(out).cpu().numpy())
        grades.append(head.grades(out).cpu().numpy())
    return np.concatenate(scores), np.concatenate(grades), total / max(count, 1)


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip()


def train(
    cfg: TrainConfig,
    data_dir: str | Path,
    out_dir: str | Path,
    cache_dir: str | Path,
    splits_csv: str | Path = "data/splits.csv",
) -> dict:
    """Train, write `log.csv`, `best.pt`, `summary.json` to `out_dir`; return the summary.

    `data_dir` holds Kaggle's `train.csv` and `train_images/`.
    """
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    seed_everything(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = cfg.amp and device.type == "cuda"
    print(f"device={device} amp={use_amp} config={cfg.to_dict()}", flush=True)

    # Data: train + val only. The test split stays locked until Phase 4.
    labels_csv = data_dir / "train.csv"
    train_df = load_split("train", splits_csv, labels_csv)
    val_df = load_split("val", splits_csv, labels_csv)
    t0 = time.time()
    image_dir = cache_images(
        list(train_df.id_code) + list(val_df.id_code),
        data_dir / "train_images",
        cache_dir,
        cfg.image_size,
        cfg.ben_graham,
        workers=max(cfg.num_workers, 1),
    )
    print(f"cached {len(train_df) + len(val_df)} images in {time.time() - t0:.0f}s", flush=True)

    model = build_model(cfg).to(device)
    mean, std = model.pretrained_cfg["mean"], model.pretrained_cfg["std"]
    fill = 128 if cfg.ben_graham else 0
    train_ds = FundusDataset(
        train_df.id_code, train_df.diagnosis, image_dir, mean, std, True, cfg.seed, fill
    )
    val_ds = FundusDataset(val_df.id_code, val_df.diagnosis, image_dir, mean, std)
    loader_kw = {
        "batch_size": cfg.batch_size,
        "num_workers": cfg.num_workers,
        "pin_memory": device.type == "cuda",
    }
    # Not persistent: workers must be re-created each epoch to see `set_epoch`.
    train_loader = DataLoader(
        train_ds,
        shuffle=True,
        drop_last=True,
        generator=torch.Generator().manual_seed(cfg.seed),
        **loader_kw,
    )
    val_loader = DataLoader(
        val_ds, shuffle=False, persistent_workers=cfg.num_workers > 0, **loader_kw
    )
    y_val = val_df.diagnosis.to_numpy()

    steps_per_epoch = len(train_loader)
    if cfg.max_steps_per_epoch is not None:
        steps_per_epoch = min(steps_per_epoch, cfg.max_steps_per_epoch)
    if steps_per_epoch == 0:
        raise ValueError(f"train split has fewer images than batch_size={cfg.batch_size}")
    total_steps = steps_per_epoch * cfg.epochs
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = warmup_cosine(
        optimizer, min(round(cfg.warmup_epochs * steps_per_epoch), total_steps), total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    head = make_head(cfg.loss)

    (out_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
    log_path, ckpt_path = out_dir / "log.csv", out_dir / "best.pt"
    best = {"val_qwk": -math.inf, "epoch": None, "preds": None}
    with log_path.open("w", newline="") as log_file:
        writer = csv.DictWriter(log_file, fieldnames=LOG_FIELDS)
        writer.writeheader()
        for epoch in range(1, cfg.epochs + 1):
            t0 = time.time()
            train_ds.set_epoch(epoch)
            model.train()
            total, count = 0.0, 0
            for step, (x, y) in enumerate(train_loader):
                if step >= steps_per_epoch:
                    break
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                    out = model(x)
                loss = head.loss(out.float(), y)
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                total += loss.item() * len(y)
                count += len(y)

            val_scores, val_grades, val_loss = predict(model, val_loader, device, use_amp, head)
            val_qwk = qwk(y_val, val_grades)
            val_recall = per_class_recall(y_val, val_grades)
            row = {
                "epoch": epoch,
                "lr": f"{optimizer.param_groups[0]['lr']:.3e}",
                "train_loss": f"{total / max(count, 1):.4f}",
                "val_loss": f"{val_loss:.4f}",
                "val_qwk": f"{val_qwk:.4f}",
                "val_recall_4": "" if val_recall[4] is None else f"{val_recall[4]:.4f}",
                "seconds": f"{time.time() - t0:.0f}",
            }
            writer.writerow(row)
            log_file.flush()
            print(" ".join(f"{k}={v}" for k, v in row.items()), flush=True)

            if val_qwk > best["val_qwk"]:
                best = {
                    "val_qwk": val_qwk,
                    "epoch": epoch,
                    "scores": val_scores,
                    "recall": val_recall,
                }
                torch.save(
                    {
                        "model": model.state_dict(),
                        "config": cfg.to_dict(),
                        "epoch": epoch,
                        "val_qwk": val_qwk,
                        "val_recall": val_recall,
                        # How evaluations must decode these weights (Phase 7 rule):
                        # regression at 0.5/1.5/2.5/3.5, not the val-tuned thresholds.
                        "decoding": REGISTERED_DECODING,
                        # Regression: default thresholds until tuned below. CORN: none
                        # (it decodes with its own rule).
                        "thresholds": (
                            list(DEFAULT_THRESHOLDS) if isinstance(head, RegressionHead) else None
                        ),
                    },
                    ckpt_path,
                )

    # Regression head: tune rounding thresholds on the best epoch's val scores (never on
    # test). Stored for reference; Phase 7 selects and reports with the fixed decoding.
    thresholds, val_qwk_tuned = None, None
    if isinstance(head, RegressionHead):
        thresholds, val_qwk_tuned = optimize_thresholds(best["scores"], y_val)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        ckpt["thresholds"] = thresholds
        ckpt["val_qwk_tuned"] = val_qwk_tuned
        torch.save(ckpt, ckpt_path)

    summary = {
        "best_epoch": best["epoch"],
        "best_val_qwk": round(best["val_qwk"], 4),
        "best_val_recall": [None if r is None else round(r, 4) for r in best["recall"]],
        "val_qwk_tuned": None if val_qwk_tuned is None else round(val_qwk_tuned, 4),
        "thresholds": None if thresholds is None else [round(t, 3) for t in thresholds],
        "loss": cfg.loss,
        "decoding": REGISTERED_DECODING,
        "ben_graham": cfg.ben_graham,
        "seed": cfg.seed,
        "n_train": len(train_df),
        "n_val": len(val_df),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "seconds": round(time.time() - t_start, 1),
        "git_commit": _git_commit(),
        "checkpoint": str(ckpt_path),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    return summary
