"""Phase 9 multi-clinic pool, unsure signals and an end-to-end run (synthetic images only)."""

import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from dr_grade import clinics
from dr_grade.clinics import (
    Photo,
    cache_clinic,
    check_counts,
    keep_morocco,
    morocco_label_noise,
    split_by_patient,
    write_fold,
)
from dr_grade.unsure import (
    SIGNALS,
    choose_signal,
    combine_seeds,
    evaluate_system,
    grade_entropy,
    neighbour_distance,
)

REPO = Path(__file__).parents[1]


def _photos(clinic, n):
    for i in range(n):
        img = np.zeros((60, 80, 3), np.uint8)
        cv2.circle(img, (40, 30), 26, (40 + 30 * (i % 5), 90, 180), thickness=-1)
        data = cv2.imencode(".jpg", img)[1].tobytes()
        yield Photo(f"{clinic}_{i:03d}", i % 5, f"{clinic}_p{i // 2}", data)


def test_morocco_repeats():
    rows = [
        {"id": "a", "same_photo_as": "b", "copy_has_other_grade": False, "label": 2},
        {"id": "b", "same_photo_as": "a", "copy_has_other_grade": False, "label": 2},
        {"id": "c", "same_photo_as": "d", "copy_has_other_grade": True, "label": 1},
        {"id": "d", "same_photo_as": "c", "copy_has_other_grade": True, "label": 2},
        {"id": "e", "same_photo_as": "f", "copy_has_other_grade": True, "label": 3},
        {"id": "f", "same_photo_as": "e", "copy_has_other_grade": True, "label": 4},
        {"id": "g", "same_photo_as": None, "copy_has_other_grade": None, "label": 0},
    ]
    assert [r["id"] for r in rows if keep_morocco(r)] == ["a", "g"]
    noise = morocco_label_noise(pd.DataFrame(rows))
    assert noise == {"pairs": 3, "different_grade": 2, "different_referable": 1}


def test_check_counts_rejects_a_changed_dataset():
    labels = np.repeat(np.arange(5), clinics.EXPECTED_COUNTS["idrid"])
    check_counts("idrid", labels)
    with pytest.raises(ValueError, match="expected"):
        check_counts("idrid", labels[:-1])


def test_split_never_shares_a_patient():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"diagnosis": rng.integers(0, 5, 700), "patient": rng.integers(0, 350, 700)})
    split = split_by_patient(df)
    assert not set(df.patient[split == "train"]) & set(df.patient[split == "val"])
    assert 0.10 < (split == "val").mean() < 0.19
    assert split.equals(split_by_patient(df))


def test_fold_has_no_aptos_test_rows_and_no_holdout(fake_data, tmp_path):
    frames = {"morocco": cache_clinic(_photos("morocco", 70), tmp_path / "cache", 64, workers=1)}
    counts = write_fold(
        frames, "idrid", fake_data / "train.csv", fake_data / "splits.csv", tmp_path / "fold"
    )
    ids = pd.read_csv(tmp_path / "fold/splits.csv")
    aptos = pd.read_csv(fake_data / "splits.csv")
    assert not set(ids.id_code) & set(aptos.id_code[aptos.split == "test"])
    assert set(ids.split) == {"train", "val"}
    assert counts.loc["aptos"].to_dict() == {"train": 8, "val": 5}
    assert counts.loc["morocco"].sum() == 70
    with pytest.raises(ValueError, match="held out"):
        write_fold(frames, "morocco", fake_data / "train.csv", fake_data / "splits.csv", tmp_path)


def test_signals():
    sure, torn = [0.0, 0.0, 0.0, 0.0], [1.0, 0.5, 0.0, 0.0]
    entropy = grade_entropy(np.array([sure, torn]))
    assert entropy[0] == pytest.approx(0, abs=1e-6) and entropy[1] == pytest.approx(np.log(2))
    train = np.array([[1.0, 0.0], [1.0, 0.0]])
    dist = neighbour_distance(np.array([[1.0, 0.0], [0.0, 1.0]]), train)
    assert dist == pytest.approx([0, 1])
    seeds = [
        {"probs": np.array([sure, p]), "features": train, "train_features": train}
        for p in (sure, torn)
    ]
    out = combine_seeds(seeds)
    assert out["score"].tolist() == [0, 0.75]
    assert out["disagreement"].tolist() == [0, 0.75]


def test_evaluate_system_finds_the_signal_that_marks_the_misses():
    rng = np.random.default_rng(0)
    y_val, y = rng.integers(0, 5, 500), rng.integers(0, 5, 500)
    score = np.clip(y - 0.8 + rng.normal(0, 0.8, 500), 0, 4)
    noise = rng.random(500)
    new = {"score": score, "disagreement": noise, "distance": noise, "entropy": noise.copy()}
    val_scores = np.clip(y_val + rng.normal(0, 0.8, 500), 0, 4)
    t = evaluate_system(y_val, val_scores, y, new, n_boot=20)["threshold"]
    new["distance"] = ((y >= 2) & (score < t)).astype(float)
    result = evaluate_system(y_val, val_scores, y, new, n_boot=20)
    chosen = choose_signal(result)
    assert chosen["signal"] == "distance" and chosen["beats_lower_threshold"]
    assert set(result["signals"]) == set(SIGNALS)
    assert [c["n_labelled"] for c in result["local_calibration"]] == [25, 50, 100, 200]


def test_gate_b_script_end_to_end(fake_data, tmp_path, monkeypatch):
    """The whole command on tiny images: cache, fold, three runs, scoring, resume."""
    spec = importlib.util.spec_from_file_location("gate_b", REPO / "scripts/phase9_gate_b.py")
    gate_b = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate_b)
    from dr_grade.config import load_config
    from dr_grade.evaluate import file_sha256
    from dr_grade.train import train

    small = {
        "image_size": 64, "epochs": 1, "batch_size": 4, "num_workers": 0,
        "pretrained": False, "max_steps_per_epoch": 1,
    }  # fmt: skip
    for seed in gate_b.SEEDS:
        cfg = load_config(REPO / "configs/baseline.yaml", loss="corn", seed=seed, **small)
        run_dir = tmp_path / f"grid/corn_bgoff_s{seed}"
        train(cfg, fake_data, run_dir, tmp_path / "cache", fake_data / "splits.csv")
    v2 = file_sha256(tmp_path / "grid/corn_bgoff_s44/best.pt")
    monkeypatch.setattr(gate_b, "V2_SHA256", v2)
    monkeypatch.setattr(gate_b, "download", lambda clinic, root: (clinic, "rev"))
    monkeypatch.setattr(
        gate_b, "read_original_labels",
        lambda clinic, path: pd.DataFrame({"label": [0], "id": ["a"], "same_photo_as": [None]}),
    )  # fmt: skip
    monkeypatch.setattr(gate_b, "check_counts", lambda clinic, labels: None)
    monkeypatch.setattr(gate_b, "read_clinic", lambda clinic, path: _photos(clinic, 40))
    out = tmp_path / "out"
    argv = [
        "gate_b", "--aptos-dir", str(fake_data), "--baseline-dir", str(tmp_path / "grid"),
        "--out-dir", str(out), "--cache-dir", str(tmp_path / "cache"),
        "--splits-csv", str(fake_data / "splits.csv"), "--workers", "0",
        "--config", str(REPO / "configs/baseline.yaml"),
        "--set", *(f"{k}={str(v).lower()}" for k, v in small.items()),
    ]  # fmt: skip
    monkeypatch.setattr(sys, "argv", argv)
    gate_b.main()
    result = json.loads((out / "gate_b.json").read_text())
    assert set(result["systems"]) == {"aptos_only", "multi"}
    assert result["systems"]["multi"]["n"] == 40
    assert result["chosen"]["signal"] in SIGNALS
    fold_ids = pd.read_csv(out / "fold/splits.csv").id_code
    assert not fold_ids.str.startswith("idrid").any()
    assert len(pd.read_csv(out / "idrid_scores.csv")) == 40

    monkeypatch.setattr(gate_b, "train", lambda *a, **k: pytest.fail("finished run was repeated"))
    gate_b.main()


def test_read_clinics_from_parquet(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    data = [p.data for p in _photos("x", 3)]
    images = [{"bytes": d, "path": None} for d in data]
    for clinic, columns in {
        "morocco": {
            "label": [0, 3, 3], "id": ["a", "b", "c"], "patient_id": ["p", "q", "r"],
            "same_photo_as": [None, "c", "b"], "copy_has_other_grade": [False, False, False],
        },
        "paraguay": {"label": [0, 4, 6], "id": ["1", "2", "3"]},
    }.items():  # fmt: skip
        (tmp_path / clinic / "data").mkdir(parents=True)
        table = pa.table({"image": images, **columns})
        pq.write_table(table, tmp_path / clinic / "data/train-00000.parquet")
    got = list(clinics.read_clinic("morocco", tmp_path / "morocco"))
    assert [(p.id_code, p.grade, p.patient) for p in got] == [
        ("morocco_a", 0, "morocco_p"), ("morocco_b", 3, "morocco_q"),
    ]  # fmt: skip
    assert got[1].data == data[1]
    got = list(clinics.read_clinic("paraguay", tmp_path / "paraguay"))
    assert [(p.id_code, p.grade) for p in got] == [
        ("paraguay_1", 0), ("paraguay_2", 3), ("paraguay_3", 4),
    ]  # fmt: skip
    assert clinics.read_original_labels("morocco", tmp_path / "morocco").label.tolist() == [0, 3, 3]
