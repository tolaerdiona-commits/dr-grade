from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dr_grade.data import load_split, make_splits

SPLITS_CSV = Path(__file__).parents[1] / "data" / "splits.csv"


@pytest.fixture
def labels() -> pd.DataFrame:
    """Synthetic, imbalanced labels shaped like train.csv."""
    rng = np.random.default_rng(0)
    counts = {0: 500, 1: 100, 2: 280, 3: 50, 4: 80}
    diagnosis = np.repeat(list(counts), list(counts.values()))
    ids = [f"{i:012x}" for i in rng.permutation(10**6)[: len(diagnosis)]]
    return pd.DataFrame({"id_code": ids, "diagnosis": diagnosis})


def test_splits_cover_every_id_once(labels):
    splits = make_splits(labels)
    assert list(splits.columns) == ["id_code", "split"]
    assert sorted(splits["id_code"]) == sorted(labels["id_code"])
    assert set(splits["split"]) == {"train", "val", "test"}


def test_split_sizes_match_ratios(labels):
    sizes = make_splits(labels)["split"].value_counts() / len(labels)
    assert sizes["train"] == pytest.approx(0.70, abs=0.01)
    assert sizes["val"] == pytest.approx(0.15, abs=0.01)
    assert sizes["test"] == pytest.approx(0.15, abs=0.01)


def test_splits_are_stratified(labels):
    merged = make_splits(labels).merge(labels, on="id_code")
    overall = labels["diagnosis"].value_counts(normalize=True)
    for _, part in merged.groupby("split"):
        share = part["diagnosis"].value_counts(normalize=True)
        assert (share - overall).abs().max() < 0.02


def test_splits_are_seeded(labels):
    assert make_splits(labels, seed=1).equals(make_splits(labels, seed=1))
    assert not make_splits(labels, seed=1).equals(make_splits(labels, seed=2))


def test_bad_ratios_rejected(labels):
    with pytest.raises(ValueError):
        make_splits(labels, ratios={"train": 0.8, "val": 0.1, "test": 0.2})


@pytest.fixture
def csvs(tmp_path, labels):
    splits_csv, labels_csv = tmp_path / "splits.csv", tmp_path / "train.csv"
    make_splits(labels).to_csv(splits_csv, index=False)
    labels.to_csv(labels_csv, index=False)
    return {"splits_csv": splits_csv, "labels_csv": labels_csv}


def test_load_split_joins_labels(csvs, labels):
    train = load_split("train", **csvs)
    assert list(train.columns) == ["id_code", "diagnosis"]
    assert train["diagnosis"].dtype == int
    expected = labels.set_index("id_code").loc[train["id_code"], "diagnosis"]
    assert (train["diagnosis"].to_numpy() == expected.to_numpy()).all()


def test_test_split_is_locked(csvs):
    with pytest.raises(PermissionError):
        load_split("test", **csvs)
    assert len(load_split("test", allow_test=True, **csvs)) > 0


@pytest.mark.skipif(not SPLITS_CSV.exists(), reason="data/splits.csv not generated")
def test_committed_splits_file_has_no_labels():
    # Competition rules forbid redistributing the data: the file holds ids only.
    splits = pd.read_csv(SPLITS_CSV)
    assert list(splits.columns) == ["id_code", "split"]
    assert splits["id_code"].is_unique
    assert splits["split"].value_counts().to_dict() == {"train": 2562, "val": 550, "test": 550}
