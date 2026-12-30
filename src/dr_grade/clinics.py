"""Photos from several clinics in one training pool, with one clinic held out (Phase 9).

Sources, read from Hugging Face mirrors in parquet form:
- morocco: FDR26 (Lamti et al., Zenodo 23101200, doi:10.1016/j.dib.2026.113379, CC BY 4.0)
- paraguay: Castillo Benitez et al., Zenodo 4891308, doi:10.1016/j.dib.2021.107068, CC BY 4.0
- idrid: see `dr_grade.external`

APTOS keeps its frozen Phase 2 split, and its test rows are never included. Every other
clinic gets a seeded train/val split (about 85/15) by patient. Ids are prefixed with the
clinic name. Photos go straight into the training image cache, so `dr_grade.train.train`
runs unchanged on a fold directory.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from dr_grade.data import load_split
from dr_grade.evaluate import REFERABLE_FROM
from dr_grade.external import read_idrid_parquet
from dr_grade.preprocess import preprocess

MIRRORS = {
    "morocco": "dronefreak/FDR26-Diabetic-Retinopathy",
    "paraguay": "dronefreak/Paraguay-Diabetic-Retinopathy",
}
# Photos per original label, to notice a changed or incomplete download.
EXPECTED_COUNTS = {
    "morocco": [504, 701, 583, 632, 579],
    "paraguay": [711, 6, 110, 210, 139, 116, 145],
    "idrid": [168, 25, 168, 93, 62],
}
# Seven stages to 0-4: severe and very severe -> 3, proliferative and advanced -> 4.
PARAGUAY_TO_GRADE = (0, 1, 2, 3, 3, 4, 4)
VAL_FOLDS = 7  # one of seven groups of patients is val (about 14%)
SPLIT_SEED = 42


class Photo(NamedTuple):
    id_code: str
    grade: int
    patient: str
    data: bytes


# --- Reading ----------------------------------------------------------------------------


def _parquet_rows(snapshot_dir: str | Path, columns: list[str]) -> Iterator[dict]:
    """Rows of every parquet file, a few at a time (the files are ~500 MB each)."""
    import pyarrow.parquet as pq

    files = sorted(Path(snapshot_dir).glob("data/*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet files under {snapshot_dir}/data")
    for file in files:
        for batch in pq.ParquetFile(file).iter_batches(batch_size=32, columns=columns):
            yield from batch.to_pylist()


def check_counts(clinic: str, labels: Iterable[int]) -> None:
    expected = EXPECTED_COUNTS[clinic]
    got = np.bincount(np.asarray(list(labels), int), minlength=len(expected)).tolist()
    if got != expected:
        raise ValueError(f"{clinic}: photos per label {got}, expected {expected}")


def keep_morocco(row: dict) -> bool:
    """Drop repeated photos whose copies have different grades, and one copy of the rest."""
    twin = row["same_photo_as"]
    return not row["copy_has_other_grade"] and (not twin or row["id"] < twin)


def morocco_label_noise(meta: pd.DataFrame) -> dict[str, int]:
    """How often the two copies of one photo disagree: an estimate of label noise."""
    grade = dict(zip(meta["id"], meta["label"], strict=True))
    twins = meta["same_photo_as"].fillna("")
    pairs = [(a, b) for a, b in zip(meta["id"], twins, strict=True) if b and a < b]
    referable = [(grade[a] >= REFERABLE_FROM, grade[b] >= REFERABLE_FROM) for a, b in pairs]
    return {
        "pairs": len(pairs),
        "different_grade": sum(grade[a] != grade[b] for a, b in pairs),
        "different_referable": sum(a != b for a, b in referable),
    }


def read_clinic(clinic: str, snapshot_dir: str | Path) -> Iterator[Photo]:
    """Yield the usable photos of one clinic with grades on the 0-4 scale."""
    if clinic == "idrid":
        for split, name, data, grade in read_idrid_parquet(snapshot_dir):
            id_code = f"idrid_{split}_{Path(name).stem}"
            yield Photo(id_code, grade, id_code, data)
    elif clinic == "paraguay":
        for row in _parquet_rows(snapshot_dir, ["image", "label", "id"]):
            id_code = f"paraguay_{row['id']}"  # no patient ids in this release
            yield Photo(id_code, PARAGUAY_TO_GRADE[row["label"]], id_code, row["image"]["bytes"])
    elif clinic == "morocco":
        columns = ["image", "label", "id", "patient_id", "same_photo_as", "copy_has_other_grade"]
        for row in _parquet_rows(snapshot_dir, columns):
            if keep_morocco(row):
                yield Photo(
                    f"morocco_{row['id']}", int(row["label"]), f"morocco_{row['patient_id']}",
                    row["image"]["bytes"],
                )  # fmt: skip
    else:
        raise ValueError(f"unknown clinic {clinic!r}")


def read_original_labels(clinic: str, snapshot_dir: str | Path) -> pd.DataFrame:
    """The label columns only (no images), before any photo is dropped."""
    columns = ["label"]
    if clinic == "morocco":
        columns += ["id", "same_photo_as"]
    return pd.DataFrame(_parquet_rows(snapshot_dir, columns))


# --- Cache and folds --------------------------------------------------------------------


def _cache_photo(args: tuple[bytes, Path, int]) -> None:
    data, dst, size = args
    if dst.exists():
        return
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"cannot decode the photo for {dst.name}")
    out = preprocess(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), size=size, use_ben_graham=False)
    # Write, then rename: an interrupted run must not leave half a file in the cache.
    tmp = dst.with_suffix(".tmp.png")
    if not cv2.imwrite(str(tmp), cv2.cvtColor(out, cv2.COLOR_RGB2BGR)):
        raise OSError(f"cannot write {dst}")
    tmp.replace(dst)


def cache_clinic(
    photos: Iterable[Photo], cache_dir: str | Path, size: int, workers: int = 4
) -> pd.DataFrame:
    """Preprocess photos into `<cache_dir>/<size>/<id>.png`; return id_code, diagnosis, patient."""
    out_dir = Path(cache_dir) / str(size)  # same layout as dataset.cache_images
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, photos = [], iter(photos)
    pool = ProcessPoolExecutor(workers) if workers > 1 else None
    try:
        while chunk := list(islice(photos, 64)):
            jobs = [(p.data, out_dir / f"{p.id_code}.png", size) for p in chunk]
            list(pool.map(_cache_photo, jobs) if pool else map(_cache_photo, jobs))
            rows += [(p.id_code, p.grade, p.patient) for p in chunk]
    finally:
        if pool:
            pool.shutdown()
    df = pd.DataFrame(rows, columns=["id_code", "diagnosis", "patient"])
    if df["id_code"].duplicated().any():
        raise ValueError("duplicate id_code")
    return df


def split_by_patient(labels: pd.DataFrame, seed: int = SPLIT_SEED) -> pd.Series:
    """'train' or 'val' per row, stratified by grade; a patient is never in both."""
    folds = StratifiedGroupKFold(n_splits=VAL_FOLDS, shuffle=True, random_state=seed)
    _, val = next(folds.split(labels, labels["diagnosis"], labels["patient"]))
    split = pd.Series("train", index=labels.index)
    split.iloc[val] = "val"
    return split


def write_fold(
    clinics: dict[str, pd.DataFrame],
    holdout: str,
    aptos_labels: str | Path,
    aptos_splits: str | Path,
    out_dir: str | Path,
) -> pd.DataFrame:
    """Write `train.csv` and `splits.csv` for a fold and return photos per clinic and split.

    `clinics` maps a name to the frame from `cache_clinic`. The held-out clinic is left
    out of both files and must not be in `clinics`.
    """
    if holdout in clinics:
        raise ValueError(f"{holdout} is held out: do not pass it as a training clinic")
    parts = [
        load_split(split, aptos_splits, aptos_labels).assign(split=split, clinic="aptos")
        for split in ("train", "val")
    ]
    for name, df in clinics.items():
        parts.append(df.assign(split=split_by_patient(df), clinic=name))
    pool = pd.concat(parts, ignore_index=True)
    if pool["id_code"].duplicated().any():
        raise ValueError("duplicate id_code across clinics")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pool[["id_code", "diagnosis"]].to_csv(out_dir / "train.csv", index=False)
    pool[["id_code", "split"]].to_csv(out_dir / "splits.csv", index=False)
    return pool.groupby(["clinic", "split"]).size().unstack(fill_value=0)
