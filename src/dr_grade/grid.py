"""Phase 7 grid: train every recipe x seed, summarise, and apply the selection rule.

The grid file (e.g. `configs/phase7_grid.yaml`) names a base config, the factor levels
and the seeds. `run_grid` trains each run into `<out_dir>/<run_id>/` and skips runs
that already have a `summary.json`, so an interrupted Kaggle session can resume. It then
writes `grid_summary.csv` (one row per run), `recipes.csv` (means over seeds) and
`selection.json` (the outcome of `select_recipe`).

The selection rule is fixed in docs/plan.md (Phase 7) before any run:
1. Mean best-epoch val QWK per recipe over its seeds.
2. Candidates: the best recipe and every recipe within `margin` (0.01) of it.
3. Highest mean val grade-4 recall among the candidates; then higher mean val QWK;
   then the earlier recipe in grid order (simplest first).
4. The test checkpoint is that recipe's run with the median val QWK (ties: lower seed).
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from dr_grade.config import load_config

FACTORS = ("loss", "ben_graham")
SUMMARY_COLUMNS = (
    "run_id", "loss", "ben_graham", "seed", "best_epoch", "best_val_qwk",
    *(f"val_recall_{g}" for g in range(5)),
    "val_qwk_tuned", "seconds", "gpu", "git_commit", "checkpoint",
)  # fmt: skip


def load_grid(path: str | Path) -> dict:
    """Read a grid file: `base` (path relative to the grid file), `factors` (loss,
    ben_graham), `seeds`, optional `overrides`."""
    grid = yaml.safe_load(Path(path).read_text())
    unknown = sorted(set(grid) - {"base", "factors", "seeds", "overrides"})
    if unknown:
        raise ValueError(f"unknown grid keys: {unknown}")
    if set(grid["factors"]) != set(FACTORS):
        raise ValueError(f"factors must be exactly {FACTORS}, got {sorted(grid['factors'])}")
    if any(not grid["factors"][f] for f in FACTORS):
        raise ValueError("every factor needs at least one level")
    if len(set(grid["seeds"])) != len(grid["seeds"]) or not grid["seeds"]:
        raise ValueError("seeds must be a non-empty list without repeats")
    grid.setdefault("overrides", {})
    return grid


def recipes(grid: dict) -> list[tuple[str, bool]]:
    """(loss, ben_graham) pairs in grid order: the order of the levels in the file."""
    return list(itertools.product(grid["factors"]["loss"], grid["factors"]["ben_graham"]))


def run_id(loss: str, ben_graham: bool, seed: int) -> str:
    return f"{loss}_bg{'on' if ben_graham else 'off'}_s{seed}"


def grid_runs(grid: dict) -> list[dict]:
    """One dict per run: run_id, loss, ben_graham, seed (recipe order, then seed)."""
    return [
        {"run_id": run_id(loss, bg, seed), "loss": loss, "ben_graham": bg, "seed": seed}
        for loss, bg in recipes(grid)
        for seed in grid["seeds"]
    ]


def summary_row(run: dict, summary: dict) -> dict:
    recall = summary["best_val_recall"]
    return {
        **run,
        "best_epoch": summary["best_epoch"],
        "best_val_qwk": summary["best_val_qwk"],
        **{f"val_recall_{g}": recall[g] for g in range(5)},
        "val_qwk_tuned": summary.get("val_qwk_tuned"),
        "seconds": summary.get("seconds"),
        "gpu": summary.get("gpu"),
        "git_commit": summary.get("git_commit"),
        "checkpoint": summary.get("checkpoint"),
    }


def recipe_table(df: pd.DataFrame, grid: dict) -> pd.DataFrame:
    """Mean and SD over seeds per recipe, in grid order."""
    rows = []
    for order, (loss, bg) in enumerate(recipes(grid)):
        sub = df[(df["loss"] == loss) & (df["ben_graham"] == bg)]
        rows.append(
            {
                "order": order,
                "loss": loss,
                "ben_graham": bg,
                "n_seeds": len(sub),
                "mean_val_qwk": sub["best_val_qwk"].mean(),
                "sd_val_qwk": sub["best_val_qwk"].std(ddof=1) if len(sub) > 1 else np.nan,
                "mean_val_recall_4": sub["val_recall_4"].mean(),
                "mean_val_recall_3": sub["val_recall_3"].mean(),
                "mean_best_epoch": sub["best_epoch"].mean(),
            }
        )
    return pd.DataFrame(rows)


def select_recipe(df: pd.DataFrame, grid: dict, margin: float = 0.01) -> dict:
    """Apply the pre-registered selection rule to a grid summary (see module docstring)."""
    n_seeds = len(grid["seeds"])
    table = recipe_table(df, grid)
    incomplete = table[table["n_seeds"] != n_seeds]
    if len(incomplete):
        bad = [f"{r.loss}/bg={r.ben_graham}: {r.n_seeds}" for r in incomplete.itertuples()]
        raise ValueError(f"every recipe needs {n_seeds} finished seeds; got {bad}")
    tol = 1e-9
    top = table["mean_val_qwk"].max()
    cand = table[table["mean_val_qwk"] >= top - margin - tol]
    cand = cand[np.isclose(cand["mean_val_recall_4"], cand["mean_val_recall_4"].max(), atol=tol)]
    cand = cand[np.isclose(cand["mean_val_qwk"], cand["mean_val_qwk"].max(), atol=tol)]
    chosen = cand.sort_values("order").iloc[0]

    runs = df[(df["loss"] == chosen["loss"]) & (df["ben_graham"] == chosen["ben_graham"])]
    median = float(np.sort(runs["best_val_qwk"].to_numpy())[(n_seeds - 1) // 2])
    at_median = runs[np.isclose(runs["best_val_qwk"], median, atol=tol)]
    run = at_median.sort_values("seed").iloc[0]
    candidates = table[table["mean_val_qwk"] >= top - margin - tol]
    return {
        "rule": (
            f"highest mean val QWK over {n_seeds} seeds; recipes within {margin} of it are "
            "tied and the highest mean val grade-4 recall wins (then mean QWK, then grid "
            "order); test checkpoint = median-QWK seed of the chosen recipe (ties: lower seed)"
        ),
        "loss": str(chosen["loss"]),
        "ben_graham": bool(chosen["ben_graham"]),
        "mean_val_qwk": float(chosen["mean_val_qwk"]),
        "mean_val_recall_4": float(chosen["mean_val_recall_4"]),
        "candidates": [
            {
                "loss": str(r.loss),
                "ben_graham": bool(r.ben_graham),
                "mean_val_qwk": r.mean_val_qwk,
                "mean_val_recall_4": r.mean_val_recall_4,
            }
            for r in candidates.itertuples()
        ],  # fmt: skip
        "run_id": str(run["run_id"]),
        "seed": int(run["seed"]),
        "run_val_qwk": float(run["best_val_qwk"]),
        "checkpoint": None if pd.isna(run.get("checkpoint")) else str(run["checkpoint"]),
    }


def run_grid(
    grid_path: str | Path,
    data_dir: str | Path,
    out_dir: str | Path,
    cache_dir: str | Path,
    splits_csv: str | Path = "data/splits.csv",
    overrides: dict | None = None,
    train_fn=None,
) -> tuple[pd.DataFrame, dict]:
    """Train all runs (skipping finished ones), write the summaries, return (df, selection).

    `overrides` apply on top of the grid's own (smoke tests use them to shrink runs).
    `train_fn` defaults to `dr_grade.train.train` (injectable for tests).
    """
    if train_fn is None:
        from dr_grade.train import train as train_fn

    grid_path, out_dir = Path(grid_path), Path(out_dir)
    grid = load_grid(grid_path)
    base = grid_path.parent / grid["base"]  # relative to the grid file
    # Precedence: grid-file overrides < caller overrides < the run's factor levels + seed.
    shared = {**grid["overrides"], **(overrides or {})}
    clash = sorted(set(shared) & {*FACTORS, "seed"})
    if clash:
        raise ValueError(f"overrides cannot set grid factors or the seed: {clash}")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for run in grid_runs(grid):
        run_dir = out_dir / run["run_id"]
        summary_path = run_dir / "summary.json"
        if summary_path.exists():
            print(f"[grid] {run['run_id']}: done, skipping", flush=True)
        else:
            print(f"[grid] {run['run_id']}: training", flush=True)
            factors = {"loss": run["loss"], "ben_graham": run["ben_graham"], "seed": run["seed"]}
            cfg = load_config(base, **{**shared, **factors})
            train_fn(cfg, data_dir, run_dir, cache_dir, splits_csv)
        rows.append(summary_row(run, json.loads(summary_path.read_text())))
        df = pd.DataFrame(rows, columns=SUMMARY_COLUMNS)
        df.to_csv(out_dir / "grid_summary.csv", index=False)  # rewritten after every run

    recipe_table(df, grid).to_csv(out_dir / "recipes.csv", index=False)
    selection = select_recipe(df, grid)
    (out_dir / "selection.json").write_text(json.dumps(selection, indent=2))
    return df, selection
