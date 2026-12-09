"""Shared fixtures: a tiny Kaggle-like APTOS layout made of synthetic images."""

import cv2
import numpy as np
import pandas as pd
import pytest


def write_fake_dataset(root, n_train=8, n_val=5, n_test=10):
    """Kaggle-like layout: train.csv + train_images/*.png, plus a splits.csv."""
    rng = np.random.default_rng(0)
    img_dir = root / "train_images"
    img_dir.mkdir(parents=True)
    rows, splits = [], []
    for i in range(n_train + n_val + n_test):
        id_code = f"img{i:03d}"
        grade = i % 5
        img = np.zeros((90, 120, 3), np.uint8)
        cv2.circle(img, (60, 45), 40, (40 + 20 * grade, 90, 180), thickness=-1)
        img = np.clip(img + rng.integers(0, 20, img.shape), 0, 255).astype(np.uint8)
        cv2.imwrite(str(img_dir / f"{id_code}.png"), img)
        rows.append({"id_code": id_code, "diagnosis": grade})
        split = "train" if i < n_train else "val" if i < n_train + n_val else "test"
        splits.append({"id_code": id_code, "split": split})
    pd.DataFrame(rows).to_csv(root / "train.csv", index=False)
    pd.DataFrame(splits).to_csv(root / "splits.csv", index=False)


@pytest.fixture
def fake_data(tmp_path):
    root = tmp_path / "aptos"
    write_fake_dataset(root)
    return root
