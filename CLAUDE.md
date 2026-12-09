# DR Grade

Diabetic retinopathy grading (0-4) from retina photos + Grad-CAM + in-browser demo (static HF Space). Portfolio project, not clinical.

## Commands
- Install: `uv sync`
- Lint: `uv run ruff check . && uv run ruff format --check .`
- Test: `uv run pytest`

## Layout
- `src/dr_grade/`: package code
- `tests/`: pytest, synthetic images only (no real data in CI)
- `configs/`: YAML configs
- `scripts/`: CLI entry points (download, train, eval)
- `docs/`: plan.md, progress.md, data.md, results.md

## Rules
- Plan is in docs/plan.md, progress in docs/progress.md; out-of-scope ideas go under "Ideas" there.
- Work on `dev`, PR to `main`, CI green before merge.
- Never commit images, data/, checkpoints, *.pt, kaggle.json or .env.
- No AI co-author lines in commits.
- Test split is touched only in Phase 4.
