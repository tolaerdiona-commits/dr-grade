# Progress

## Phase 1: Setup (M0) - done 2026-12-09
- Built: uv package layout (src/, tests/, configs/, scripts/, docs/), ruff (lint + format), pytest, pre-commit, GitHub Actions CI, README with "Not for clinical use", MIT license, .gitignore for data/checkpoints/weights/credentials/images.
- Done when: `ruff check .` and `pytest` pass locally (2 tests); CI green on PR #1 (job runs in ~11 s).
- Decisions:
  - uv for env + lockfile: pins Python 3.11 (system has 3.15) and makes CI installs reproducible with `uv sync --locked`.
  - Dependencies get added in the phase that needs them (torch/timm in Phase 3), so CI stays fast and tests stay CPU-only.
  - Pinned `astral-sh/setup-uv@v10.4.2`: the action no longer publishes floating major tags, and `@v10` broke CI.
  - Commits use the GitHub noreply email (repo-local git config) because the account blocks pushes that expose the private email.
  - .gitignore blocks all images except `docs/assets/`, which is reserved for the Phase 4 plots and heatmap gallery.
  - Dataset assumed to be APTOS 2019 Blindness Detection (Kaggle, grades 0-4); to be confirmed in Phase 2.

## Ideas
- Dependabot for GitHub Actions and uv to keep pinned versions current.
