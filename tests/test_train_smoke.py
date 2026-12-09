"""CPU smoke test: 2 training steps on synthetic fundus images, no pretrained download."""

import csv
import json

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from dr_grade.config import TrainConfig
from dr_grade.dataset import FundusDataset, cache_images
from dr_grade.train import LOG_FIELDS, train


def write_fake_dataset(root, n_train=8, n_val=5):
    """Kaggle-like layout: train.csv + train_images/*.png, plus a splits.csv."""
    rng = np.random.default_rng(0)
    img_dir = root / "train_images"
    img_dir.mkdir(parents=True)
    rows, splits = [], []
    for i in range(n_train + n_val):
        id_code = f"img{i:03d}"
        grade = i % 5
        img = np.zeros((90, 120, 3), np.uint8)
        cv2.circle(img, (60, 45), 40, (40 + 20 * grade, 90, 180), thickness=-1)
        img = np.clip(img + rng.integers(0, 20, img.shape), 0, 255).astype(np.uint8)
        cv2.imwrite(str(img_dir / f"{id_code}.png"), img)
        rows.append({"id_code": id_code, "diagnosis": grade})
        splits.append({"id_code": id_code, "split": "train" if i < n_train else "val"})
    pd.DataFrame(rows).to_csv(root / "train.csv", index=False)
    pd.DataFrame(splits).to_csv(root / "splits.csv", index=False)


@pytest.fixture
def fake_data(tmp_path):
    root = tmp_path / "aptos"
    write_fake_dataset(root)
    return root


def test_cache_and_dataset(fake_data, tmp_path):
    ids = [f"img{i:03d}" for i in range(3)]
    out = cache_images(ids, fake_data / "train_images", tmp_path / "cache", 32, workers=1)
    assert sorted(p.stem for p in out.glob("*.png")) == ids
    ds = FundusDataset(ids, [0, 1, 2], out, (0.5,) * 3, (0.25,) * 3, train=True)
    x, y = ds[1]
    assert x.shape == (3, 32, 32) and x.dtype == torch.float32
    assert y.item() == 1.0
    # Augmentation is seeded per (seed, epoch, index).
    assert torch.equal(ds[1][0], x)
    ds.set_epoch(1)
    assert not torch.equal(ds[1][0], x)


def test_train_two_steps_on_cpu(fake_data, tmp_path):
    cfg = TrainConfig(
        pretrained=False,
        image_size=64,
        batch_size=2,
        epochs=1,
        max_steps_per_epoch=2,
        num_workers=0,
        amp=True,  # must silently fall back to fp32 on CPU
    )
    out_dir = tmp_path / "run"
    summary = train(
        cfg, fake_data, out_dir, tmp_path / "cache", splits_csv=fake_data / "splits.csv"
    )

    with (out_dir / "log.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1 and tuple(rows[0]) == LOG_FIELDS
    assert np.isfinite(float(rows[0]["train_loss"]))
    assert -1.0 <= float(rows[0]["val_qwk"]) <= 1.0

    ckpt = torch.load(out_dir / "best.pt", map_location="cpu", weights_only=True)
    assert ckpt["epoch"] == 1 and len(ckpt["thresholds"]) == 4
    assert json.loads((out_dir / "summary.json").read_text())["n_val"] == 5
    assert summary["val_qwk_tuned"] >= summary["best_val_qwk"]
