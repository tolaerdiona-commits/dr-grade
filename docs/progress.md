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

## Phase 2: Data + preprocessing (M1, M2) - done 2026-12-09
- Built: `scripts/download_data.py` (kaggle CLI, token from `KAGGLE_API_TOKEN` in env or .env), `scripts/make_splits.py`, `dr_grade.data` (stratified split, split loader), `dr_grade.preprocess` (border crop, pad to square, resize 512, Ben Graham, augmentations), docs/data.md data card.
- Done when: data/splits.csv committed (3,662 ids: 2,562 train / 550 val / 550 test, class shares equal across splits); docs/data.md written with real counts from train.csv; 26 tests pass (synthetic images only).
- Data: 3,662 labelled images. Grade 0/1/2/3/4 = 1,805/370/999/193/295 (49.3/10.1/27.3/5.3/8.1%); referable DR (>= 2) 40.6%.
- Decisions:
  - splits.csv holds `id_code` + `split` only, no labels: competition rule 7.B forbids redistributing the data, and the repo is public. Labels are joined at load time; a test enforces the columns.
  - Test split locked in code: `load_split("test")` raises without `allow_test=True`; `make_splits.py` won't overwrite the frozen split without `--force`.
  - Our test split comes from train.csv: Kaggle's 1,928 test images have no public labels.
  - Pad to square before resizing instead of stretching: many APTOS photos are cut off at the top and bottom.
  - Ben Graham with a masked (normalised-convolution) blur: the plain version left bright bands at the rim and the cut edges of real APTOS images (seen in a visual check on 4 train-split images, none committed).
  - Hand-written cv2/numpy augmentations instead of albumentations: the MIT albumentations is no longer maintained (its successor is AGPL), and four seeded transforms are easy to test.
  - scikit-learn `train_test_split` (two stages) for the stratified split; sklearn is needed for QWK in Phase 4 anyway.
  - kaggle CLI in its own `data` dependency group so CI doesn't install it; kaggle 2.2.5 imports `six` without declaring it, so `six` is added explicitly.
  - Rules and data description read through `kaggle competitions pages` (the kaggle.com pages need JavaScript).
- Known limitation: APTOS has no patient ids, so both eyes of one patient can land in different splits.

## Ideas
- Dependabot for GitHub Actions and uv to keep pinned versions current.
- Report a Kaggle-API bug: kaggle 2.2.5 imports `six` but doesn't list it as a dependency.
- Patient-level grouping if a dataset with patient ids is ever used (avoids left/right-eye leakage).
