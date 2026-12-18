"""Paired bootstrap of B - A (synthetic labels only)."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dr_grade.evaluate import bootstrap_ci, grade_metrics, paired_bootstrap_diff

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "paired_bootstrap.py"


def _script():
    spec = importlib.util.spec_from_file_location("paired_bootstrap", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _data(n=400, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 5, n)
    a = np.clip(y + rng.integers(-1, 2, n), 0, 4)  # noisy model
    b = np.where(rng.random(n) < 0.3, y, a)  # same errors, 30% of them fixed
    return y, a, b


def test_identical_models_give_zero_difference():
    y, a, _ = _data()
    out = paired_bootstrap_diff(y, a, a, n_boot=200, seed=0)
    for d in out.values():
        assert d["diff"] == 0.0
        assert d["ci95"] == [0.0, 0.0]


def test_point_values_and_seeded_reproducibility():
    y, a, b = _data()
    out = paired_bootstrap_diff(y, a, b, n_boot=300, seed=0)
    pa, pb = grade_metrics(y, a), grade_metrics(y, b)
    for key in pa:
        assert out[key]["a"] == pytest.approx(pa[key])
        assert out[key]["diff"] == pytest.approx(pb[key] - pa[key])
        lo, hi = out[key]["ci95"]
        assert lo <= hi
    assert paired_bootstrap_diff(y, a, b, n_boot=300, seed=0) == out


def test_paired_ci_is_narrower_than_separate_cis():
    # B only fixes some of A's errors: its accuracy is higher in every resample, so the
    # paired CI excludes 0 even where the two separate CIs overlap.
    y, a, b = _data(n=200)
    paired = paired_bootstrap_diff(y, a, b, n_boot=500, seed=0)["accuracy"]
    ci_a = bootstrap_ci(y, a, n_boot=500, seed=0)["accuracy"]
    ci_b = bootstrap_ci(y, b, n_boot=500, seed=0)["accuracy"]
    assert paired["ci95"][0] > 0
    assert paired["ci95"][1] - paired["ci95"][0] < (ci_b[1] - ci_b[0]) + (ci_a[1] - ci_a[0])


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        paired_bootstrap_diff([0, 1], [0, 1], [0], n_boot=10)


def test_load_pair_checks_ids_and_labels(tmp_path):
    load_pair = _script().load_pair
    a = pd.DataFrame({"id_code": ["x", "y", "z"], "diagnosis": [0, 2, 4], "pred": [0, 1, 4]})
    b = a.sample(frac=1, random_state=0).assign(pred=[4, 2, 0])  # other order, same ids
    a.to_csv(tmp_path / "a.csv", index=False)
    b.to_csv(tmp_path / "b.csv", index=False)
    joined = load_pair(tmp_path / "a.csv", tmp_path / "b.csv")
    assert len(joined) == 3
    assert (joined["diagnosis_a"] == joined["diagnosis_b"]).all()

    b.assign(id_code=["x", "y", "w"]).to_csv(tmp_path / "b_ids.csv", index=False)
    with pytest.raises(ValueError, match="id sets differ"):
        load_pair(tmp_path / "a.csv", tmp_path / "b_ids.csv")

    b.assign(diagnosis=[1, 1, 1]).to_csv(tmp_path / "b_labels.csv", index=False)
    with pytest.raises(ValueError, match="disagree"):
        load_pair(tmp_path / "a.csv", tmp_path / "b_labels.csv")

    pd.concat([a, a.iloc[:1]]).to_csv(tmp_path / "a_dup.csv", index=False)
    with pytest.raises(ValueError, match="duplicate"):
        load_pair(tmp_path / "a_dup.csv", tmp_path / "b.csv")
