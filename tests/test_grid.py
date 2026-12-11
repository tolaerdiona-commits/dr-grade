"""Phase 7 grid: grid file, the pre-registered selection rule, resumable runs."""

import json
from pathlib import Path

import pandas as pd
import pytest

from dr_grade.grid import SUMMARY_COLUMNS, grid_runs, load_grid, run_grid, select_recipe

REPO = Path(__file__).resolve().parents[1]
GRID = {
    "base": "baseline.yaml",
    "factors": {"loss": ["mse", "corn"], "ben_graham": [False, True]},
    "seeds": [42, 43, 44],
    "overrides": {},
}
ORDER = [("mse", False), ("mse", True), ("corn", False), ("corn", True)]


def summary(qwks: dict, recall4: dict) -> pd.DataFrame:
    """Grid summary from {recipe: [qwk per seed]} and {recipe: [grade-4 recall per seed]}."""
    rows = []
    for loss, bg in ORDER:
        for seed, q, r in zip(GRID["seeds"], qwks[(loss, bg)], recall4[(loss, bg)], strict=True):
            rows.append(
                {"run_id": f"{loss}_{bg}_{seed}", "loss": loss, "ben_graham": bg, "seed": seed,
                 "best_val_qwk": q, "val_recall_4": r, "val_recall_3": 0.5, "best_epoch": 10}
            )  # fmt: skip
    return pd.DataFrame(rows)


def flat(value):
    return [value] * 3


def test_phase7_grid_file():
    grid = load_grid(REPO / "configs/phase7_grid.yaml")
    runs = grid_runs(grid)
    assert len(runs) == 12 and len({r["run_id"] for r in runs}) == 12
    assert [(r["loss"], r["ben_graham"]) for r in runs[::3]] == ORDER
    assert runs[0] == {"run_id": "mse_bgoff_s42", "loss": "mse", "ben_graham": False, "seed": 42}
    assert (REPO / "configs" / grid["base"]).exists()


def test_load_grid_rejects_bad_files(tmp_path):
    bad = [
        {**GRID, "sedes": [1]},
        {**GRID, "seeds": [1, 1]},
        {**GRID, "factors": {"loss": ["mse"]}},
        {**GRID, "factors": {"loss": [], "ben_graham": [False]}},
    ]
    for i, grid in enumerate(bad):
        path = tmp_path / f"g{i}.yaml"
        path.write_text(json.dumps(grid))  # JSON is valid YAML
        with pytest.raises(ValueError):
            load_grid(path)


def test_clear_winner_beats_better_grade4_recall():
    qwks = {("mse", False): flat(0.88), ("mse", True): flat(0.86),
            ("corn", False): flat(0.869), ("corn", True): flat(0.85)}  # fmt: skip
    recall = {k: flat(0.9 if k != ("mse", False) else 0.3) for k in ORDER}
    sel = select_recipe(summary(qwks, recall), GRID)
    assert (sel["loss"], sel["ben_graham"]) == ("mse", False)  # others > 0.01 behind
    assert len(sel["candidates"]) == 1


def test_within_margin_grade4_recall_decides():
    qwks = {("mse", False): flat(0.880), ("mse", True): flat(0.875),
            ("corn", False): flat(0.870), ("corn", True): flat(0.860)}  # fmt: skip
    recall = {("mse", False): flat(0.30), ("mse", True): flat(0.35),
              ("corn", False): flat(0.50), ("corn", True): flat(0.90)}  # fmt: skip
    sel = select_recipe(summary(qwks, recall), GRID)
    # corn/off is exactly 0.01 behind (inclusive), corn/on 0.02 behind (out).
    assert (sel["loss"], sel["ben_graham"]) == ("corn", False)
    assert {(c["loss"], c["ben_graham"]) for c in sel["candidates"]} == set(ORDER[:3])


def test_ties_fall_back_to_qwk_then_grid_order():
    qwks = {("mse", False): flat(0.870), ("mse", True): flat(0.875),
            ("corn", False): flat(0.875), ("corn", True): flat(0.80)}  # fmt: skip
    recall = {k: flat(0.4) for k in ORDER}
    sel = select_recipe(summary(qwks, recall), GRID)
    assert (sel["loss"], sel["ben_graham"]) == ("mse", True)  # QWK tie -> earlier in order


def test_median_seed_is_the_test_checkpoint():
    qwks = {("mse", False): [0.86, 0.90, 0.87], ("mse", True): flat(0.5),
            ("corn", False): flat(0.5), ("corn", True): flat(0.5)}  # fmt: skip
    recall = {k: flat(0.4) for k in ORDER}
    sel = select_recipe(summary(qwks, recall), GRID)
    assert sel["seed"] == 44 and sel["run_val_qwk"] == 0.87  # median, not the best (43)
    qwks[("mse", False)] = [0.87, 0.90, 0.87]  # median value shared by seeds 42 and 44
    assert select_recipe(summary(qwks, recall), GRID)["seed"] == 42


def test_selection_needs_every_seed():
    df = summary({k: flat(0.8) for k in ORDER}, {k: flat(0.4) for k in ORDER})
    with pytest.raises(ValueError, match="3 finished seeds"):
        select_recipe(df.iloc[:-1], GRID)


def fake_train(calls):
    def train_fn(cfg, data_dir, out_dir, cache_dir, splits_csv):
        calls.append((cfg.loss, cfg.ben_graham, cfg.seed, cfg.epochs))
        out_dir.mkdir(parents=True, exist_ok=True)
        q = 0.8 + 0.01 * cfg.seed + (0.05 if cfg.loss == "corn" else 0)
        (out_dir / "summary.json").write_text(
            json.dumps({"best_epoch": 1, "best_val_qwk": q, "best_val_recall": [0.5] * 5,
                        "seconds": 1.0, "checkpoint": str(out_dir / "best.pt")})
        )  # fmt: skip

    return train_fn


def test_run_grid_resumes_and_writes_outputs(tmp_path):
    grid_path = tmp_path / "configs" / "grid.yaml"
    grid_path.parent.mkdir()
    (grid_path.parent / "baseline.yaml").write_text((REPO / "configs/baseline.yaml").read_text())
    grid_path.write_text(json.dumps({**GRID, "seeds": [1, 2, 3], "overrides": {"epochs": 2}}))
    out = tmp_path / "out"
    (out / "mse_bgoff_s1").mkdir(parents=True)  # pretend one run finished earlier
    fake_train([])(load_config_stub(), None, out / "mse_bgoff_s1", None, None)

    calls = []
    df, sel = run_grid(grid_path, "data", out, "cache", overrides={"epochs": 1},
                       train_fn=fake_train(calls))  # fmt: skip
    assert len(calls) == 11 and ("mse", False, 1, 1) not in calls  # resumed, CLI wins
    assert len(df) == 12 and tuple(df.columns) == SUMMARY_COLUMNS
    assert (sel["loss"], sel["seed"]) == ("corn", 2)  # median of seeds 1-3
    for name in ("grid_summary.csv", "recipes.csv", "selection.json"):
        assert (out / name).exists()
    assert len(pd.read_csv(out / "grid_summary.csv")) == 12
    with pytest.raises(ValueError, match="factors or the seed"):
        run_grid(grid_path, "data", out, "cache", overrides={"seed": 1}, train_fn=fake_train([]))


def load_config_stub():
    from dr_grade.config import TrainConfig

    return TrainConfig(seed=1)


def test_run_grid_end_to_end_on_cpu(fake_data, tmp_path):
    """Real training (2 tiny runs: MSE and CORN) through the grid on synthetic images."""
    grid_path = tmp_path / "grid.yaml"
    grid_path.write_text(
        json.dumps({"base": str(REPO / "configs/baseline.yaml"),
                    "factors": {"loss": ["mse", "corn"], "ben_graham": [False]}, "seeds": [5]})
    )  # fmt: skip
    small = {"pretrained": False, "image_size": 32, "batch_size": 2, "epochs": 1,
             "max_steps_per_epoch": 1, "num_workers": 0}  # fmt: skip
    df, sel = run_grid(grid_path, fake_data, tmp_path / "out", tmp_path / "cache",
                       splits_csv=fake_data / "splits.csv", overrides=small)  # fmt: skip
    assert list(df["run_id"]) == ["mse_bgoff_s5", "corn_bgoff_s5"]
    assert df["val_qwk_tuned"].isna().tolist() == [False, True]  # tuned only for MSE
    assert sel["seed"] == 5 and Path(sel["checkpoint"]).exists()


def test_committed_phase7_grid_selects_corn_bgoff_s44():
    """The real grid summary (val only, docs/phase7/) re-selects the checkpoint that got
    the one-time reads, with the rule as implemented now."""
    df = pd.read_csv(REPO / "docs/phase7/grid_summary.csv")
    sel = select_recipe(df, load_grid(REPO / "configs/phase7_grid.yaml"))
    assert (sel["loss"], sel["ben_graham"], sel["run_id"]) == ("corn", False, "corn_bgoff_s44")
    assert {(c["loss"], c["ben_graham"]) for c in sel["candidates"]} == {
        ("corn", False),
        ("corn", True),
    }
    committed = json.loads((REPO / "docs/phase7/selection.json").read_text())
    assert committed["run_id"] == sel["run_id"]
