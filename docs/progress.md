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

## Phase 3: Baseline training (M3) - done 2026-12-09
- Built: `dr_grade.config` (YAML -> dataclass, unknown keys rejected), `dr_grade.metrics` (QWK, threshold rounding, threshold search), `dr_grade.dataset` (one-off preprocessed image cache + seeded augmenting dataset), `dr_grade.train` (training loop), `scripts/train.py`, `configs/baseline.yaml`, `notebooks/train_kaggle.ipynb`, CPU smoke test (2 steps, synthetic images, no weight download).
- Done when: Kaggle GPU run of commit 2d129c5 (merge of PR #3) finished end to end; `best.pt` is in the Kaggle output (not in git), and `log.csv` logs val QWK for all 15 epochs. CI green on PR #3, smoke test included. Locally: 36 tests pass.
- Results (val split, 550 images; test not touched):
  - Best val QWK **0.878** at epoch 12 (default thresholds 0.5/1.5/2.5/3.5).
  - Val QWK with tuned thresholds: 0.890, thresholds 0.772 / 1.482 / 2.302 / 3.352. Optimistic, because they were tuned on the same val set; Phase 4 reports the test number.
  - Training: about 37 s per epoch (47 s for epoch 1), about 9.5 min for 15 epochs, plus the one-off image cache.
- Val QWK curve: 0.53 -> 0.82 over epochs 1-5. Epoch 6 collapsed to 0.47 (val loss 3.41, up from 0.51) at LR 3.6e-4 and recovered by epoch 8: one unstable epoch at high LR, not a trend. From epoch 8 on, as the cosine LR decays, it plateaus at 0.84-0.88. Epochs 12/14/15 score 0.878/0.877/0.876, so the best epoch is not an isolated spike. Train loss 0.35 vs val loss 0.39 at the end: little overfitting. Swings of up to 0.04 between neighbouring late epochs (e.g. 0.878 -> 0.839) show how noisy val QWK is on 550 images, so the +0.012 from threshold tuning is within that noise.
- Decisions:
  - Regression head (1 output) + MSE: grades are ordinal, so predicting 3 for a 4 should cost less than predicting 0; thresholds turn the score into a grade.
  - Best epoch chosen by val QWK at the default thresholds (0.5/1.5/2.5/3.5); thresholds tuned only once, on that epoch's val predictions. Tuning every epoch and picking the max would fit val twice. The tuned val QWK is optimistic; Phase 4 test gives the honest number.
  - Threshold search: coordinate search on a 0.01 grid between neighbouring thresholds; keeps them sorted and never ends worse than the defaults.
  - Own 10-line QWK instead of sklearn's: returns 0 instead of NaN when kappa is undefined (tiny smoke-test batches); a test checks it matches sklearn.
  - Preprocessed images cached once at training size: raw APTOS PNGs are up to ~3000 px, and decoding them every epoch would starve the GPU.
  - Augmentation RNG seeded from (seed, epoch, index), so runs are reproducible regardless of worker count. Train DataLoader workers are not persistent: persistent workers keep a stale copy of the dataset and would repeat epoch 1's augmentations (caught in a local check).
  - Full cuDNN determinism not forced (speed); seeds are fixed, so runs are close but not bit-identical on GPU.
  - torch/torchvision come from the PyTorch CPU index locally and in CI (the default Linux wheels pull several GB of CUDA libraries). Kaggle uses its preinstalled CUDA torch: the notebook runs the code with `PYTHONPATH=src` instead of installing the package, so pip cannot replace it.
  - Ben Graham off for the baseline: natural colours match the ImageNet-pretrained weights; it stays a config switch.
  - Checkpoints and logs go to `/kaggle/working/baseline` (Kaggle output); the image cache goes to `/tmp` so it doesn't bloat the output.

## Phase 4: Evaluation + Grad-CAM (M4, M5) - done 2026-12-09
- Built: `dr_grade.evaluate` (metrics, percentile-bootstrap CIs, case selection, `evaluate_test` pipeline), `dr_grade.gradcam` (Grad-CAM for the regression head), `dr_grade.plots` (confusion matrix, Grad-CAM gallery), `scripts/evaluate.py`, `scripts/plot_results.py`, `notebooks/evaluate_kaggle.ipynb`, docs/results.md, `docs/metrics_test.json`, `docs/assets/confusion_matrix.png`. 47 tests pass (synthetic images only); CI green on PR #5.
- Done when: Kaggle run of commit dabe061 (merge of PR #5), CPU, 546 s, test split read once. docs/results.md has the numbers and the confusion matrix; README shows QWK, referable-DR sensitivity and links to the Kaggle notebook for the heatmap gallery.
- Results (test, 550 images, 95% bootstrap CI):
  - QWK **0.872** (0.842-0.895); accuracy 70.2% (66.4-74.0%); 96.5% within one grade.
  - Referable DR (>= 2): sensitivity **91.0%** (87.1-94.6%), specificity **92.0%** (89.1-95.0%); TP 203 / FN 20 / FP 26 / TN 301.
  - Recall by grade 0-4: 95.2 / 35.7 / 52.7 / 48.3 / 34.1%.
  - Val check passed: val QWK 0.8764 vs 0.8780 in the checkpoint (fp32 CPU vs fp16 GPU).
  - Tuned thresholds gave no gain on test: 0.8716 vs 0.8723 with defaults. The +0.012 on val was noise.
  - Main failure: grade 4 under-called (22 predicted vs 44 true; 61% called severe or moderate) and severe over-predicted (88 vs 29). Typical pull towards the middle of an MSE regression head. All 5 worst Grad-CAM cases are under-called grade 4.
  - Grad-CAM maps are faint and diffuse (16x16 last-block resolution).
- Decisions:
  - Val check before test: the pipeline re-scores val and must reproduce the checkpoint's val QWK (within 0.01), or it stops before the test split is read. A broken eval pipeline must not use up the one test run.
  - Saved thresholds only; QWK at the default thresholds reported as a secondary number. Nothing tuned on test, and the tuned thresholds stay the headline even though the defaults scored 0.0007 higher: they were the choice fixed before test was read.
  - `metrics.json` holds aggregates only, so it is committed (`docs/metrics_test.json`); per-image labels and predictions stay in `predictions.csv` / `gallery.csv` on Kaggle.
  - APTOS rule 7: 7.A allows non-commercial and academic use (incl. on Kaggle.com), 7.B forbids publishing the data outside the competition. A Grad-CAM overlay shows the photo, so no real heatmaps in the repo; the README links to the public Kaggle notebook instead (user decision; plan's Done-when updated). Plots built from counts are committed.
  - Evaluation in fp32, no AMP: it runs once, so exact numbers matter more than speed.
  - Percentile bootstrap over test images (2,000 resamples, seed 42) for every metric, including per-class recall: with 29 grade-3 images the CI shows how little one recall number says.
  - Own 30-line Grad-CAM (forward hook + tensor gradient hook) instead of the `grad-cam` package: one target (the regression score), one layer (`bn2`), easy to unit-test.
  - Grad-CAM cases: one *random* correct image per grade (no cherry-picking) and the 5 largest |score - grade| errors.
  - Confusion matrix shaded by row share (recall), not count, so the small grades are as readable as grade 0; one-hue blue ramp. Grad-CAM drawn as a blue tint, which stands out on the orange fundus.

## Ideas
- Dependabot for GitHub Actions and uv to keep pinned versions current.
- Report a Kaggle-API bug: kaggle 2.2.5 imports `six` but doesn't list it as a dependency.
- Initialise the regression head bias to the mean train grade (~1.1) for a faster start.
- Test-time augmentation (flips) for the final predictions.
- Gradient clipping or a lower peak LR (e.g. 3e-4) to avoid the one-epoch val collapse seen at epoch 6.
- An EMA of the weights to smooth the epoch-to-epoch swings in val QWK.
- Referable-DR ROC AUC from the continuous score, and an operating point chosen for a target sensitivity (e.g. 90%) on val.
- Fix grade-4 under-calling: ordinal loss (e.g. CORN/CORAL) or a linear stretch of the scores fitted on val.
- Sharper Grad-CAM: a higher-resolution layer (e.g. the stride-16 block) or Grad-CAM++; the `bn2` maps were diffuse.
- Patient-level grouping if a dataset with patient ids is ever used (avoids left/right-eye leakage).
