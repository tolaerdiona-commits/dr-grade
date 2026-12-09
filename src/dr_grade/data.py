"""Labels, the stratified train/val/test split and split loading.

`data/splits.csv` holds only `id_code` and `split`. Labels stay in Kaggle's `train.csv`
(not committed: the competition rules forbid redistributing the data) and are joined
at load time.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

GRADES = {0: "No DR", 1: "Mild", 2: "Moderate", 3: "Severe", 4: "Proliferative DR"}
SPLITS = ("train", "val", "test")
DEFAULT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
DEFAULT_SEED = 42


def make_splits(
    labels: pd.DataFrame,
    ratios: dict[str, float] | None = None,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Assign each image to train/val/test, stratified by `diagnosis`.

    Returns a frame with columns `id_code`, `split`, sorted by `id_code`.
    """
    ratios = ratios or DEFAULT_RATIOS
    if set(ratios) != set(SPLITS):
        raise ValueError(f"ratios must have keys {SPLITS}, got {sorted(ratios)}")
    if abs(sum(ratios.values()) - 1.0) > 1e-9:
        raise ValueError(f"ratios must sum to 1, got {sum(ratios.values())}")
    if labels["id_code"].duplicated().any():
        raise ValueError("duplicate id_code in labels")

    # Two stages: carve off test, then split the rest into train and val.
    rest, test = train_test_split(
        labels,
        test_size=ratios["test"],
        stratify=labels["diagnosis"],
        random_state=seed,
    )
    train, val = train_test_split(
        rest,
        test_size=ratios["val"] / (ratios["train"] + ratios["val"]),
        stratify=rest["diagnosis"],
        random_state=seed,
    )
    parts = [
        frame[["id_code"]].assign(split=name)
        for name, frame in (("train", train), ("val", val), ("test", test))
    ]
    return pd.concat(parts).sort_values("id_code").reset_index(drop=True)


def load_split(
    split: str,
    splits_csv: str | Path = "data/splits.csv",
    labels_csv: str | Path = "data/raw/train.csv",
    allow_test: bool = False,
) -> pd.DataFrame:
    """Return `id_code`, `diagnosis` for one split.

    The test split is held out until the final evaluation (Phase 4): reading it
    requires `allow_test=True`.
    """
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    if split == "test" and not allow_test:
        raise PermissionError("test split is held out until Phase 4; pass allow_test=True")

    splits = pd.read_csv(splits_csv)
    labels = pd.read_csv(labels_csv)
    ids = splits.loc[splits["split"] == split, ["id_code"]]
    merged = ids.merge(labels[["id_code", "diagnosis"]], on="id_code", how="left")
    if merged["diagnosis"].isna().any():
        raise ValueError(f"{merged['diagnosis'].isna().sum()} split ids missing from labels")
    return merged.astype({"diagnosis": int}).reset_index(drop=True)
