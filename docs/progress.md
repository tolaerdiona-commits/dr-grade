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

## Phase 5: Demo (M6) - done 2026-12-10
- Built: `dr_grade.inference` (`Predictor`: loads `best.pt` or the safetensors export; grade, score, Grad-CAM overlay; `export_onnx`), `dr_grade.hub` + `scripts/publish_hf.py` (stage, then optionally upload the model repo and the Space), `hf/model/README.md` (model card), `hf/space/` (static page: index.html, app.js, preprocess.js, style.css, examples.json), `tests/test_demo.py` (export, ONNX parity, JS parity, browser smoke test). CI installs headless Chromium.
- Done when: Space live at https://huggingface.co/spaces/erdionatola/dr-grade (static, public). Checked in headless Chromium against the public URL: model loads from the model repo in ~4 s, all three examples and an upload graded, no console errors. Weights + model card public at https://huggingface.co/erdionatola/dr-grade-efficientnet-b0 (CC BY-NC 4.0). README links both. 62 tests pass locally.
- Results:
  - Browser scores match PyTorch: 0.0365 / 0.3632 / 1.1029 vs 0.0365 / 0.3633 / 1.1028 on the three examples (JPEG decoder differences only). ~0.3-0.6 s per photo in single-threaded wasm.
  - ONNX graph vs PyTorch Grad-CAM: score within 1e-5, CAM within 3e-6 on the real weights.
  - JS preprocessing vs OpenCV: identical pixels in most cases, at most a few pixels off by 1 (fractional area resampling).
  - The examples come from other cameras (journal figure, old NEI film photo), and the model under-grades them: the DR image is graded 0 (score 0.36), the proliferative one 1 (score 1.10). The page says so next to the examples. It's the single-dataset limitation from Phase 4, seen live.
- Decisions:
  - APTOS rule 7 checked before uploading. 7.A limits the data to non-commercial use, 7.B forbids publishing the data. Neither mentions trained weights. Weights are not the data, so they are published with no images or labels, under CC BY-NC 4.0 to keep the non-commercial limit (user approved).
  - Static Space instead of Gradio: since late 2026, HF returns 402 for Gradio/Docker Spaces on free cpu-basic (PRO required). Static Spaces are free (user decision). Bonus: photos never leave the browser.
  - The Grad-CAM shortcut makes the browser version possible. The target layer feeds global average pooling and a linear head, so dScore/dA_c = w_c/(H·W) everywhere. The Grad-CAM weights are then the head weights, and Grad-CAM = relu(Σ w_c A_c) after peak scaling (plain CAM). The ONNX graph computes it in the forward pass; a test checks it against the PyTorch Grad-CAM.
  - Normalisation, CAM, upsampling and peak scaling live inside the ONNX graph, so the only JS port is crop/pad/resize. It reproduces OpenCV exactly (fixed-point RGB2GRAY, INTER_AREA coverage weights, INTER_CUBIC with A=-0.75), so the browser sees the training pixels. Images are decoded without colour management, because OpenCV ignores ICC profiles too.
  - safetensors for the Python weights (no pickle, so loading cannot run code); one self-contained `model.onnx` (16.5 MB) for the browser.
  - onnxruntime-web 1.31.1 from jsDelivr with an SRI hash; wasm only, single thread (Spaces don't send the cross-origin-isolation headers that wasm threads need).
  - Examples: three openly licensed fundus photos from Wikimedia Commons (CC0, CC BY 4.0, public domain), licenses read from the Commons API, none from APTOS. They are downloaded at deploy time, never committed, and credited on the page and in the Space card.
  - `?model=` override accepts same-origin paths only (the CI smoke test serves a tiny model locally), so a crafted link can't make the page load someone else's model.
  - Grad-CAM overlay left unmasked even though it often peaks in the black corners: masking to the fundus would hide where the model actually responds (coarse 16x16 map, a known Phase 4 limitation).
  - Gradio app removed rather than kept as a second UI: one demo to maintain, and `Predictor` covers Python use.

## Portfolio polish - 2026-12-10
- README rewritten: pitch, demo screenshot (`docs/assets/demo.jpg`, taken from the live Space with the CC0 example; thumbnails credited), architecture diagram, results incl. latency and parity, quick start, limitations and next steps.
- Dead code removed: `dr_grade.data.GRADES` (duplicate of `GRADE_NAMES`) and `inference.export_pretrained` (unused; `hub.stage_model` calls `save_pretrained`). Lint clean, 62 tests pass.
- GitHub repo: description no longer mentions Gradio, homepage set to the Space, topics updated (removed `gradio`; added `onnx`, `onnxruntime-web`, `huggingface`, `explainable-ai`, `efficientnet`).
- Secret check on the full git history: only placeholder values from `.env.example`.
- Resume bullets and talking points in `docs/talking-points.md` (gitignored).

## Phase 6: External validation (IDRiD) - done 2026-12-11 (scope change)
- Scope change: IDRiD was listed as out of scope in docs/plan.md. The user added external validation after the project was finished; plan.md now has a Phase 6, and training or tuning on IDRiD stays out of scope.
- Built: `dr_grade.external` (pinned downloads of the IDRiD mirror and the v1 weights, parquet -> JPEG extraction with split-prefixed ids, `evaluate_external`), `scripts/evaluate_idrid.py`, an `ext` option on `dataset.cache_images` (IDRiD images are JPEGs), `tests/test_external.py` (synthetic JPEGs, random 64 px model), `docs/metrics_idrid.json`, `docs/assets/confusion_matrix_idrid.png`, the "External validation (IDRiD)" section in docs/results.md, and an IDRiD section in docs/data.md. 68 tests pass locally.
- Done when: results.md has APTOS test and IDRiD side by side; run of commit 96af0b5 on CPU, 98 s; CI green on the PR.
- Results (IDRiD, 516 images, 95% bootstrap CI; APTOS test in brackets):
  - QWK **0.733** (0.691-0.769) [0.872]; accuracy 51.6% [70.2%]; within one grade 86.6% [96.5%].
  - Referable DR: sensitivity **65.9%** (60.8-71.0%) [91.0%], specificity 96.9% (94.3-99.0%) [92.0%]; TP 213 / FN 110 / FP 6 / TN 187.
  - Recall by grade 0-4: 87.5 / 32.0 / 36.9 / 40.9 / 17.7%, lower than APTOS test for every grade.
  - Systematic under-grading: 206 of 250 errors are below the true grade. Mean score by true grade is 0.30 / 0.53 / 1.42 / 2.28 / 2.65, each below that grade's lower threshold. 91 of the 110 referable misses are moderate images called mild (62) or no DR (29).
  - Default thresholds score lower still (QWK 0.713), so the gap is in the scores, not the rounding.
  - IDRiD's official 103-image test folder: QWK 0.604 (0.474-0.716), vs 0.763 (0.721-0.800) on the 413 train-folder images.
- Decisions:
  - HF mirror instead of IEEE Dataport: Dataport needs a login. The mirror holds the original 4288x2848 JPEGs, and its grade counts match the official split (train 134/20/136/74/49, test 34/5/32/19/13). It is pinned to commit 6dc04fe, and the original is cited (doi:10.21227/H25W98, CC BY 4.0).
  - All 516 images scored: nothing is trained on IDRiD, so its train/test split carries no meaning here. The official test folder is reported as a secondary number, for comparison with work that trains on IDRiD.
  - Weights from the HF model repo pinned to commit 1d9c396 (byte-identical to the Phase 5 export; `best.pt` exists only on Kaggle). The APTOS val images are not local, so instead of the Phase 4 val check, the pinned weights had to reproduce the Phase 5 PyTorch scores of the three demo examples. They did, exactly (0.0365 / 0.3633 / 1.1028).
  - Saved v1 thresholds, no re-tuning; QWK at default thresholds reported as secondary, as in Phase 4. No recalibration on IDRiD: that would turn the external test into a tuning set.
  - Metrics through `dr_grade.evaluate.summarize` (and `_scores`, the Phase 4 scoring path), unchanged; per-subset QWK CIs from `bootstrap_ci`. `evaluate_external` checks that the timm normalisation `_scores` uses equals the mean/std in the exported config.
  - Ids are `<split>_<file stem>`: IDRiD's train and test folders reuse file names (both have `IDRiD_001.jpg`).
  - JPEG bytes written unchanged and decoded by OpenCV, the same decoder as in training.
  - `metrics_idrid.json` holds aggregates only and the confusion matrix is built from counts, so both are committed. `predictions.csv` stays in `outputs/`, as in Phase 4. IDRiD images live in `data/external/` (gitignored); tests use synthetic JPEGs only.
  - pyarrow (to read the parquet) goes in the `data` dependency group, so CI does not install it.
  - Code committed before the final run, so `git_commit` in the metrics names the exact code (96af0b5).
- Follow-up (2026-12-11): HF model card (`hf/model/README.md`) updated with the IDRiD results, an IDRiD model-index entry and a revised limitation. Only README.md was uploaded (HF commit 3ba0037): weights, ONNX and config.json unchanged. The pinned revision 1d9c396 used by `dr_grade.external` still resolves to the same weights.

## Phase 7: v2 model (2x2 on APTOS val) - build done 2026-12-11, grid and reads done 2026-12-18
- **Correction (2026-12-19):** APTOS test was scored 3 times, not 2: v1 on 2026-12-09, v2 on 2026-12-11 at d91aadb (found later from downloaded outputs) and v2 on 2026-12-18 at 9f7a2c1 (the committed run). IDRiD was scored twice, both times with v2. Both v2 runs used the same checkpoint (sha256 `7c5916ec…a551`) and fixed decoding and gave identical results, and no model or decoding choice was made between them. Details under read attempt 1 below.
- Plan first: Phase 7 and its selection rule were written into docs/plan.md and committed (ec71792) before any code or run.
- Built: `dr_grade.heads` (regression head and CORN head: loss, cumulative probabilities, count-rule decoding, expected-grade score), `loss: corn` in the config, `train.py` on the head interface (val QWK with the head's fixed decoding, val grade-4 recall per epoch in `log.csv`, per-class val recall + time + GPU in `summary.json`; thresholds tuned only for regression heads), `dr_grade.grid` (grid file, resumable 12-run loop, `grid_summary.csv` / `recipes.csv` / `selection.json`, `select_recipe` = the plan's rule), `configs/phase7_grid.yaml`, `scripts/train_grid.py`, `notebooks/train_grid_kaggle.ipynb`. `parse_overrides` moved to `dr_grade.config` (used by both training scripts). 86 tests pass locally (synthetic images only), incl. 8 CORN tests and 9 grid tests.
- Done when (build): plan merged, CORN tests pass, CI green. Grid runs, selection and the two reads come next.
- Kaggle GPU estimate: about 2-2.5 h for all 12 runs in one session. v1 took ~37 s per epoch (47 s for epoch 1), about 9.5 min per 15-epoch run, so 12 runs is about 1.9 h. On top of that come two one-off image caches (Ben Graham off and on, roughly 5-10 min each; v1's cache time was not logged) and per-run start-up. The CORN head (4 outputs instead of 1) adds no measurable cost. The GPU model behind v1's 37 s was not logged; `summary.json` now records it.
- Decisions:
  - Own CORN implementation (about 30 lines, unit-tested against an independent loop version of `coral-pytorch`'s loss) instead of the package, whose last release is 1.4.0 from July 2022. Reference: Shi, Cao & Raschka 2023, Pattern Anal. Appl. 26:941-955.
  - Fixed decoding per head and no threshold tuning for v2 (MSE: 0.5/1.5/2.5/3.5; CORN: grade = number of P(grade > k) > 0.5). Phase 4 showed the val-tuned thresholds added nothing on test. Rounding CORN's expected grade at fixed thresholds was rejected: it pulls extreme predictions to the middle. For example, P(grade > k) = 0.95 / 0.90 / 0.80 / 0.55 gives an expected grade of 3.2 (rounded: grade 3), while the count rule gives grade 4. That is the very grade-4 problem being fixed.
  - Test checkpoint = the median-val-QWK seed of the chosen recipe, not the best seed, so the test read is not of the luckiest run.
  - Grid factors win over overrides; an override that names a factor or the seed is an error rather than silently ignored (bug caught by a test: duplicate keys crashed the merge).
  - The Phase 4 evaluation path refuses CORN checkpoints (`NotImplementedError`) until the Phase 7 evaluation update, so a v2 checkpoint cannot be scored with the wrong decoding by accident.
  - Resumable grid: finished runs (with `summary.json`) are skipped, and `grid_summary.csv` is rewritten after every run. Kaggle resets `/kaggle/working` between sessions, so the notebook can copy a previous version's output back in (`RESUME_FROM`).

### Phase 7: evaluation update (CORN support) - 2026-12-11
- Built: `heads.make_decoder` (the one place that turns a checkpoint's loss + saved thresholds into grades); `dr_grade.evaluate` decodes with it (raw outputs -> score + grade), runs the val check with the rule training used, targets Grad-CAM at the head's score, and records `decoding` in metrics.json; `Predictor` builds 1 or 4 outputs from the config's `loss` and decodes through the same head (`from_checkpoint` / `from_pretrained` take `decoding`); `external.evaluate_external` and `scripts/evaluate_idrid.py` follow; `--decoding {saved,fixed}` on both evaluation scripts; `gradcam.grad_cam_with_output` (optional `score_fn`, returns the raw output for decoding). `tests/test_eval_corn.py` (10 tests). 96 tests pass locally; no APTOS test or IDRiD data was read.
- Decoding: CORN always uses its count rule. A regression head uses `saved` (the stored thresholds; the default, so v1 reproduces) or `fixed` (0.5/1.5/2.5/3.5; Phase 7 reports v2 with this). The reported rule and thresholds are written to metrics.json.
- Checks:
  - On CPU in fp32, the evaluation re-scores val and reproduces a CORN checkpoint's training val QWK exactly.
  - For each image, the batch path (`evaluate_test` / `evaluate_external`) and the single-image path (`Predictor.predict`) give the same grade.
  - The published v1 weights still reproduce the demo-example scores 0.0365 / 0.3633 / 1.1028 (grades 0 / 0 / 1) with both decodings.
- Decisions:
  - The val check compares against `ckpt["val_qwk"]` decoded with the training rule (regression: default thresholds; CORN: count rule), whatever decoding is reported. Its keys are renamed to `qwk_training_decoding` / `qwk_reported_decoding` (and the `expected_` pairs), because "default thresholds" means nothing for CORN. The committed Phase 4 `metrics_test.json` keeps its old keys.
  - `qwk_default_thresholds` stays as a secondary number: the continuous score rounded at 0.5/1.5/2.5/3.5. For CORN that score is the expected grade, which shows how much the count rule matters.
  - The regression decoder compares in float64, so a float32 score exactly on a threshold rounds as `metrics.apply_thresholds` does (a test caught the float32 mismatch).
  - CORN cannot be exported to ONNX (`NotImplementedError`): the forward-only CAM shortcut needs a single linear output. The demo stays on v1 anyway.
  - Test fixture: a freshly initialised EfficientNet gives nearly the same output for every image (pooled features ~1e-5), which made a consistency test pass trivially (caught by a "more than one grade" guard). The CORN test model gets BatchNorm statistics calibrated on synthetic photos, so its grades vary across images.
- Follow-up (same PR): Phase 7 checkpoints decode with the fixed rule automatically. Phase 7 MSE runs still store val-tuned thresholds, so the earlier default (`saved`) would have reported a winning MSE recipe with them, against docs/plan.md, unless someone remembered `--decoding fixed`.
  - Training writes `ckpt["decoding"] = "fixed"` (`heads.REGISTERED_DECODING`) into every checkpoint and `summary.json`. `Predictor.from_checkpoint` copies it into `config.json` on export.
  - `heads.resolve_decoding(registered, requested)` is used by `evaluate_test`, `Predictor` and `evaluate_external`. With no request it returns the registered rule, or `saved` when there is none (v1, so the Phase 4/6 numbers still reproduce). A request that contradicts the registered rule raises, and `evaluate_test` checks this before any image is cached or read.
  - `--decoding` on both scripts now defaults to automatic. No Phase 7 checkpoint existed yet, so nothing needs migrating; the grid must run on code that includes this change (the notebook clones `main`).
  - Tests: resolver rules; training registers the rule (MSE and CORN); a Phase 7 MSE checkpoint whose saved thresholds differ from the defaults is reported with 0.5/1.5/2.5/3.5 by default in `evaluate_test`, `Predictor` (including the HF round trip) and `evaluate_external`; `saved` is refused before any test image is cached. The Phase 4 end-to-end test now uses a v1-style checkpoint (no registered rule). 102 tests pass locally; no APTOS test or IDRiD data was read.
- Next: the Kaggle grid (notebooks/train_grid_kaggle.ipynb), then the one APTOS test read and the one IDRiD read (`scripts/evaluate_idrid.py --weights <v2 best.pt>`) of the selected checkpoint; both pick up the fixed rule from the checkpoint.

### Phase 7: grid results (val only) - 2026-12-11
- Run: Kaggle grid notebook at commit 35c6bde (merge of PR #12), Tesla T4, all 12 runs finished. 6,919 s of training (1.92 h): ~548 s per run, ~720 s for the first run of each Ben Graham setting (image cache included). The estimate was 2-2.5 h. Summaries (val only, no per-image data) are committed in `docs/phase7/`: `grid_summary.csv`, `recipes.csv`, `selection.json`.
- Recipes (3 seeds each; best-epoch val QWK mean ± SD; mean val recall for grades 4 and 3; mean best epoch):

  | Recipe | Val QWK | Recall 4 | Recall 3 | Best epoch |
  |---|---:|---:|---:|---:|
  | MSE, Ben Graham off (v1 recipe) | 0.8774 ± 0.0077 | 0.220 | 0.644 | 12.0 |
  | MSE, Ben Graham on | 0.8603 ± 0.0057 | 0.167 | 0.414 | 12.0 |
  | **CORN, Ben Graham off** | **0.9128 ± 0.0059** | **0.477** | 0.506 | 9.0 |
  | CORN, Ben Graham on | 0.9096 ± 0.0066 | 0.311 | 0.655 | 6.7 |

- Selection, re-run locally with `grid.select_recipe` on the downloaded CSV (same result as the notebook's `selection.json`; a test now re-applies it to the committed CSV):
  - CORN/off has the top mean val QWK (0.9128). CORN/on (0.9096) is within 0.01, so the two are tied. The tie goes to grade-4 recall, 0.477 vs 0.311: **CORN, Ben Graham off**.
  - Its seeds score 0.9061 (s42), 0.9150 (s44) and 0.9172 (s43), so the median is **`corn_bgoff_s44`**: epoch 8, val QWK 0.9150, val grade-4 recall 0.386. The best.pt sha256 is `7c5916ec10e25ca03b9c43ffc0c16fdcdd7ffe359fe766537da90320dfe3a551`.
- Observations:
  - `mse_bgoff_s42` reproduces v1's val numbers exactly: best epoch 12, val QWK 0.8780, tuned 0.8901. Same config and seed; cuDNN determinism isn't forced, yet the numbers match to 4 decimals.
  - CORN beats MSE by 0.035 val QWK (Ben Graham off), about 5 seed SDs. It also roughly doubles grade-4 val recall (0.48 vs 0.22). Caveat: each head is decoded with its own fixed rule, and val also picked the epochs, so all four means are optimistic in the same way. The test read gives the honest number.
  - Ben Graham hurts MSE (-0.017) and makes no real difference for CORN (-0.003, within seed noise). For CORN it moves recall from grade 4 to grade 3 (0.31 / 0.66 vs 0.48 / 0.51).
  - CORN peaks earlier: mean best epoch 9 (off) and 6.7 (on), against 12 for MSE. In `corn_bgoff_s44`, val loss is lowest at epoch 8 (0.230) and rises to ~0.30 by epoch 15, while train loss keeps falling (0.137 -> 0.050). The loss overfits, but val QWK plateaus at 0.90-0.91 instead of dropping.
  - The selected seed has the lowest grade-4 val recall of the three CORN/off seeds (0.386, against 0.500 and 0.545). The median rule selects on QWK, as pre-registered.
- Decisions:
  - The grid ran on code from before PRs #13/#14, so its checkpoints have no `decoding` marker. CORN's count rule doesn't depend on it. The reads pass `--decoding fixed` explicitly so the metrics record the Phase 7 rule, and a test covers a CORN checkpoint without the marker.
  - Both metrics files now record the sha256 of the weights they scored (`checkpoint.sha256` for the APTOS test read, `model.sha256` for IDRiD), so the two reads can be tied to the same file.
  - One-time reads prepared in `notebooks/evaluate_v2_kaggle.ipynb` (APTOS test, then IDRiD). It checks the best.pt sha256 and the run id against the grid's `selection.json`. It refuses to run if `docs/metrics_test_v2.json` is already in the repo. It must be run with Save & Run All (Commit) only, because each full run re-reads the test split. The demo stays on v1.
- Next: run the read notebook once. Commit its two `metrics.json` files as `docs/metrics_test_v2.json` and `docs/metrics_idrid_v2.json`. Report v1 vs v2 in docs/results.md.
- Read attempt 1 (2026-12-11, Kaggle `notebook74a813c979`, code d91aadb): logged at the time as **stopped at guard 2, before either read**. That entry was incomplete.
  - **Correction (2026-12-19):** a v2 run at code d91aadb completed both reads on 2026-12-11, on CPU: APTOS test in 512 s and IDRiD in 243 s. The evidence is its outputs, downloaded from Kaggle on 2026-12-11 at 23:36 CET and found on 2026-12-19. The one-time v2 test read was spent then, not on 2026-12-18.
  - That run loaded the grid notebook's `corn_bgoff_s44/best.pt`, sha256 `7c5916ec…a551`, the same file as on 2026-12-18.
  - Kaggle no longer holds those outputs: `notebook74a813c979` has one version, status ERROR, no output files. So the exact session is not known.
  - Its APTOS test `predictions.csv` and `gallery.csv` are byte-identical to the 2026-12-18 ones. Its two `metrics.json` files differ only in `git_commit`, `seconds`, the weights path and one IDRiD mean score (7th decimal). Its IDRiD `predictions.csv` was not kept.
  - Between d91aadb and 9f7a2c1, only the read notebook and this log changed (`src/` and `configs/` unchanged). No model, decoding or reporting choice was made between the two runs.
  - The notes below describe the guard-2 failure as logged at the time:
  - The grid notebook's output was attached (`kernel_sources: erdiona/notebook33f05910f5`), but `Path("/kaggle/input").rglob("corn_bgoff_s44/best.pt")` found nothing.
  - Likely cause: pathlib's `rglob` does not enter symlinked folders (checked locally on a mock layout), and Kaggle seems to mount attached notebook outputs through a link. This was not verified on Kaggle.
  - Fix: the guard cell searches with `os.walk(followlinks=True)`. If the checkpoint is still missing, it prints the input tree and accepts a hand-set `CHECKPOINT`; the sha256 check still applies.
  - The guards now raise `RuntimeError` instead of `SystemExit`, which a papermill-run notebook might not treat as a failure.
- Read attempt 2 (2026-12-18, Kaggle `notebook5f4c0cd852` version 1, pushed once through the Kaggle API, code 9f7a2c1 = merge of PR #16): **both reads done**. This was the project's third and last APTOS test read and the second of v2 (see the correction under read attempt 1). Its metrics are the committed ones.
  - Guards passed. Guard 1 found no `docs/metrics_test_v2.json`. Guard 2 found exactly one `corn_bgoff_s44/best.pt` with the expected sha256 `7c5916ec…a551`, and `selection.json` agreed.
  - The val check passed: 0.9173 vs 0.9150.
  - GPU was requested but the session ran on CPU (torch `+cpu` build): 418 s for APTOS test, 205 s for IDRiD.
  - Results: APTOS test QWK 0.892 (0.863-0.916) vs v1 0.872. IDRiD QWK 0.726 (0.677-0.768) vs v1 0.733. IDRiD referable sensitivity 74.3% vs v1 65.9%. The QWK CIs overlap on both sets. Details in docs/results.md.
  - Committed: `docs/metrics_test_v2.json`, `docs/metrics_idrid_v2.json` (aggregates only). Grad-CAM galleries, predictions and gallery CSVs stay on Kaggle (rule 7.B).
  - Notebook fixes, found while preparing the run; neither affected it:
    - Cell 2 now runs `%cd /tmp` before `rm -rf {CODE_DIR}`, so a re-run does not delete the folder it is in.
    - Guard 1 checks `CODE_DIR/docs/metrics_test_v2.json` instead of a path relative to the working directory. It held this time only because cell 2 had changed into `CODE_DIR`. With the metrics now on main, guard 1 stops any further v2 test read.
  - The demo and the HF model repo stay on v1.
- Paired bootstrap of v2 − v1 (2026-12-18): no new reads. The inputs are the saved per-image predictions: v1 APTOS test from the Phase 4 Kaggle output (`dr-grade-test-evaluation-grad-cam`), v1 IDRiD from the Phase 6 run (`outputs/eval_idrid/`), and v2 from today's read.
  - Checks: each file reproduces its committed QWK exactly. Ids and labels match one-to-one (550 and 516 images).
  - Built: `dr_grade.evaluate.paired_bootstrap_diff` and `scripts/paired_bootstrap.py`, with tests in `tests/test_paired_bootstrap.py`. 10,000 resamples, seed 0.
  - Result: the QWK difference includes 0 on both sets (APTOS +0.020, IDRiD −0.006).
    - CI excludes 0 on APTOS test: accuracy +11.8 pts, grade-0 recall +2.6 pts, grade-4 recall +18.2 pts.
    - CI excludes 0 on IDRiD: referable sensitivity +8.4 pts, grade-0 recall −17.3 pts.
    - Table in docs/results.md. Prediction CSVs not committed.

### Phase 7: demo and HF model switched to v2 - 2026-12-18
- Decision (user): publish v2 (`corn_bgoff_s44`) as the HF model and the demo model, and keep v1 reachable.
- Export: `Predictor.export_onnx` now supports CORN.
  - The Grad-CAM channel weights are sum_k (dS/dz_k) W[k, c], with the closed-form derivative of the expected grade: dS/dz_j = (1 - s_j) * sum_{k>=j} P_k.
  - The graph adds a `cumprobs` output.
  - cumprod is unrolled and the suffix sum is a triangular matmul, because the ONNX exporter does not convert cumprod or flip.
- Grid-era CORN checkpoints have no decoding marker, so `from_checkpoint` now registers `fixed`.
- `publish_hf.py model --metrics` defaults to `docs/metrics_test_v2.json`.
- Demo:
  - CORN decoding in JS (`cornGrade`: the count of P(grade > k) > 0.5).
  - A line under the scale shows the four probabilities, because the expected grade and the count-rule grade can disagree (the proliferative example: expected grade 1.73, graded 1).
  - The model is pinned to a model-repo commit instead of `main`.
- Export check on the three Wikimedia example photos (not APTOS), PyTorch checkpoint vs safetensors vs ONNX (Python) vs the staged page in headless Chromium:
  - grades agree (0 / 2 / 1; v1 gave 0 / 0 / 1);
  - safetensors matches exactly;
  - ONNX score and P(grade > k) are within 1e-5, and ONNX Grad-CAM within 6e-5 of backward-pass Grad-CAM;
  - browser score within 3e-5.
- Tests: CORN ONNX parity (4 seeds) and the headless-browser smoke test for both heads. 114 pass.
- HF steps, each checked before the next:
  1. Tag `v1` on `erdionatola/dr-grade-efficientnet-b0` at 3ba0037 (v1 weights + IDRiD card). It resolves to 3ba0037, and its weights are v1's.
  2. Space commit 63dd2a0: the new demo code pinned to 3ba0037 (v1), with the old Space README. The live page loaded v1 from 3ba0037 and graded the three photos with v1's scores (0.0365 / 0.3632 / 1.1029). This kept the live demo working while the model's `main` changed.
  3. Model commit 4980f1a: v2 weights, ONNX, config (`loss: corn`, `decoding: fixed`) and the v2 card. The downloaded files are identical to the staged ones and predict exactly like the checkpoint; `v1` is unchanged.
  4. Space commit 5894193: the demo pinned to 4980f1a, with the v2 Space README. The live page loads the model from 4980f1a and grades the three photos 0 / 2 / 1 with the P(grade > k) line, with no page errors.
- Model card, Space README and repo README now give the v1 vs v2 tables, the paired bootstrap and the caveat: on IDRiD, v2 calls 44 of 168 healthy eyes mild (grade-0 recall 70.2% vs 87.5%), while referable specificity is unchanged (96.9%).
- No APTOS photos or labels were uploaded: the model repo holds weights, config (aggregate test headline) and the card; the Space holds code and the Wikimedia photos.
- `docs/assets/demo.jpg` replaced (2026-12-18) by a v2 screenshot of the live demo grading the Wikimedia *Diabetic retinopathy* example (2 · Moderate, expected grade 1.80): 541x921 JPEG, 100 KB, no EXIF/ICC/text metadata.

## Phase 8: referable-DR operating point for v2 - done 2026-12-19
- Plan first: the rule was committed to docs/plan.md (e63983e, 2026-12-19 20:37) before any Phase 8 number was computed.
- Built: `dr_grade.operating_point` (`pick_threshold`, `referral_metrics`, `bootstrap_referral`, `compare_rules`) and `scripts/operating_point.py`. The script has a `val` step that scores val and picks t, and an `apply` step that applies t once to saved predictions. Neither step overwrites its output, `val` checks the checkpoint's sha256, and `apply` checks the sha256 of both prediction files against the plan. `tests/test_operating_point.py` has 7 synthetic tests, including the ceil(0.95 n) floating-point edge case and ties.
- Data check first: the saved v2 predictions hold only the expected grade and the hard grade, not the CORN cumulative probabilities, and the 2026-12-18 scratch copy in /tmp was lost on reboot. So the score is the expected grade, which the predictions do contain. The predictions were re-downloaded from the Kaggle output of `notebook5f4c0cd852` to `~/dr-grade-kaggle/v2run/`.
- Val (code 9ef2673, CPU, 121 s): the 550 val images were extracted from the competition zip (no test images). The val check passed: QWK 0.9173 vs 0.9150. **t = 1.2838**, the score of the 212th highest of 223 referable val images. Val: sensitivity 95.1%, specificity 93.9%, referral rate 42.2%; count rule 90.1% / 95.1% / 39.5%.
- Apply (once, user-approved, code 9ef2673, no inference):
  - APTOS test: sensitivity **95.5%** (92.7-98.0%), specificity 91.7% (88.7-94.6%), referral rate 43.6%. Count rule: 90.1% / 93.6% / 40.4%. Misses 10 vs 22, false referrals 27 vs 21.
  - IDRiD: sensitivity **81.7%** (77.3-85.6%), specificity 92.7% (89.1-96.2%), referral rate 53.9%. Count rule: 74.3% / 96.9% / 47.7%. Misses 59 vs 83, false referrals 14 vs 6.
  - The count-rule counts reproduce the committed Phase 7 numbers exactly.
- Committed: `docs/phase8/operating_point_val.json` and `docs/phase8/operating_point_applied.json` (aggregates only). `val_scores.csv` and the APTOS images stay out of the repo.
- Decisions:
  - The expected grade, not P(grade > 1): it is what the saved predictions hold, and re-running inference on test or IDRiD was ruled out.
  - The bootstrap seed is 0, as the plan says, rather than the Phase 4/7 seed 42. So the count-rule CIs differ slightly from the Phase 7 tables.
  - The demo and the HF model card are unchanged.

## Phase 9: does it know when not to trust itself? - in progress
### Gate A (no GPU) - passed 2026-12-30
- Input: the saved v2 IDRiD predictions (sha256 `9feda17b…b39b1f`, checked by the script). No inference and no new read. Exploratory: IDRiD is a development set.
- 1,000 random draws per row: label n photos, set the threshold for 95% referable sensitivity, score the other photos. The first row is the Phase 8 threshold (t = 1.2838) on all 516 photos.

  | Local photos labelled | Sensitivity, mean | 5% of draws are below | Specificity | Photos sent to a doctor |
  |---:|---:|---:|---:|---:|
  | 0 | 81.7% | n/a | 92.7% | 53.9% |
  | 25 | 99.4% | 95.7% | 6.4% | 97.2% |
  | 50 | 96.8% | 90.5% | 58.0% | 76.3% |
  | 100 | 95.3% | 90.1% | 68.6% | 71.4% |
  | 200 | 95.2% | 90.7% | 71.3% | 70.3% |

- Rule: 200 or fewer photos, mean sensitivity >= 94%, at least 20% of photos cleared. Met at 50 (23.7% cleared), 100 (28.6%) and 200 (29.7%).
- Cost: specificity falls from 92.7% to about 69-71%. Relabelling moves the threshold; it does not make the model better at a new clinic.
- Limits: the 95% holds on average, not for every clinic (one draw in 20 is near 90% or lower). What counts is the number of referable photos (at least 19 for 95%). 62.6% of IDRiD is referable, so a real screening clinic would have to label many more photos to find 19.

### Gate B - built 2026-12-30, not run yet
- `scripts/phase9_gate_b.py` and `notebooks/phase9_gate_b_kaggle.ipynb`: v2 recipe on APTOS + Morocco + Paraguay, IDRiD held out, next to the three APTOS-only runs of Phase 7.
- APTOS test rows are never in the pool. Morocco is split by patient. Paraguay has no patient ids, so its val photos may share patients with train.
- Morocco and Paraguay come from Hugging Face mirrors. The script checks the photos per grade against the published counts and logs the exact version used in `data.json`; Gate C must use the same versions.
- Tested on synthetic photos only. The real downloads and the GPU run have not been tried.

## Ideas
- Close the guard-1 gap in `notebooks/evaluate_v2_kaggle.ipynb`: it only checks for committed v2 test metrics, so it did not stop the 2026-12-18 re-run after the uncommitted 2026-12-11 run. A read guard should also look for downloaded or Kaggle outputs of an earlier read (e.g. existing output versions of the read notebooks), not just committed metrics.
- WebGPU execution provider in the demo (fall back to wasm) and an fp16 or int8 ONNX to halve the 16.5 MB download.
- An image-quality / "is this a fundus photo" check before grading: the model always returns a grade, even for a cat photo.
- Dependabot for the pinned onnxruntime-web version (SRI hash must be updated with it).
- Dependabot for GitHub Actions and uv to keep pinned versions current.
- Report a Kaggle-API bug: kaggle 2.2.5 imports `six` but doesn't list it as a dependency.
- Initialise the regression head bias to the mean train grade (~1.1) for a faster start.
- Test-time augmentation (flips) for the final predictions.
- Gradient clipping or a lower peak LR (e.g. 3e-4) to avoid the one-epoch val collapse seen at epoch 6.
- An EMA of the weights to smooth the epoch-to-epoch swings in val QWK.
- Referable-DR ROC AUC from the continuous score. (The operating point for a target sensitivity was done in Phase 8.)
- Fix grade-4 under-calling: ordinal loss (e.g. CORN/CORAL) or a linear stretch of the scores fitted on val.
- Sharper Grad-CAM: a higher-resolution layer (e.g. the stride-16 block) or Grad-CAM++; the `bn2` maps were diffuse.
- Patient-level grouping if a dataset with patient ids is ever used (avoids left/right-eye leakage).
- Recalibrate for a new site: fit a score shift/stretch (or a referable operating point) on part of IDRiD and report on the rest. Phase 6 showed the IDRiD scores sit about one threshold low for every grade.
- Train on several datasets (APTOS + IDRiD train folder + Messidor-2/EyePACS) and keep one site fully held out.
- Grad-CAM gallery on IDRiD: CC BY 4.0 allows republishing with attribution, so unlike APTOS the heatmaps could live in the repo.
- External validation on a second set (e.g. Messidor-2) with a different camera and country.
