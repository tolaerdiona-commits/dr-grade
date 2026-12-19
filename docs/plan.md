# DR Grade: Diabetic Retinopathy Grading from Retina Photos
## Goal
Predict the DR grade (0-4) of a retina photo, show where the model looked (Grad-CAM) and serve it in a public demo. Portfolio project, not a clinical tool.
## Stack
- Python 3.11: standard for ML
- PyTorch + timm: pretrained EfficientNet/ResNet, quick to fine-tune
- Static HF Space (ONNX + onnxruntime-web): free public demo. Was Gradio, but HF now charges for Gradio Spaces on CPU (changed in Phase 5).
- pytest + ruff: tests and lint
- GitHub Actions: CI on every PR
## Phases
### Phase 1: Setup (M0)
- Tasks: repo layout (src/, tests/, configs/, docs/, scripts/), README (goal, data, "Not for clinical use"), MIT license, ruff, pytest, CI workflow, .gitignore for data/, checkpoints/, *.pt, kaggle.json, .env
- Done when: `ruff check .` and `pytest` pass locally and CI is green on a PR
### Phase 2: Data + preprocessing (M1, M2)
- Tasks: Kaggle download script (token from env, no secrets in repo), data card in docs/data.md (source, license, class counts), seeded stratified 70/15/15 split saved to data/splits.csv, note class imbalance; preprocessing: crop black borders, resize to 512, optional Ben Graham normalization, augmentations
- Done when: splits.csv committed, docs/data.md written, preprocessing unit tests on synthetic images pass
### Phase 3: Baseline training (M3)
- Tasks: fine-tune EfficientNet-B0 with a regression head plus threshold rounding, mixed precision, fixed seeds, YAML config, CSV logs, runnable in a Kaggle/Colab notebook
- Done when: a checkpoint exists (not in git) and val QWK is logged in CSV
### Phase 4: Evaluation + Grad-CAM (M4, M5)
- Tasks: test split only: QWK, accuracy, confusion matrix, per-class recall, referable DR (grade >= 2) sensitivity/specificity; Grad-CAM on correct and wrong cases; limitations section
- Done when: docs/results.md has the numbers and plots, README shows QWK, referable-DR sensitivity and links to a public Kaggle notebook with the heatmap gallery (no real heatmaps in the repo: APTOS rule 7.B forbids republishing the photos)
### Phase 5: Demo (M6)
- Tasks: browser demo (upload, grade, heatmap, disclaimer) on a free static HF Space, model weights hosted on HF Hub. Changed from a Gradio app on CPU because HF now requires a paid plan for that.
- Done when: the public demo link works and is in the README
### Phase 6: External validation (scope change, 2026-12-11)
- Why: added after Phase 5 at the user's request. Phase 4 named the single dataset as the main limitation and the demo showed under-grading on photos from other cameras; an external test set measures it.
- Tasks: score the v1 model on IDRiD disease grading (all 516 images; HF mirror `amin-nejad/idrid-disease-grading`, CC BY 4.0; cite the IEEE Dataport original) through `dr_grade.evaluate` with the saved v1 thresholds. No retraining, no re-tuning, same metrics and bootstrap CIs as Phase 4. No IDRiD images in git or CI.
- Done when: docs/results.md has an "External validation (IDRiD)" section with APTOS test and IDRiD side by side, and CI is green
### Phase 7: v2 model (2x2 on APTOS val), started 2026-12-11
- Why: v1 (EfficientNet-B0 + MSE regression) under-calls grade 4 (test recall 34%) and under-grades on IDRiD (QWK 0.733). Two candidate fixes from the Ideas list: an ordinal loss (CORN) and Ben Graham colour normalisation (removes lighting and camera differences).
- Experiment: loss {MSE, CORN} x Ben Graham {off, on} = 4 recipes, 3 seeds each (42, 43, 44) = 12 runs. Everything else as `configs/baseline.yaml` (EfficientNet-B0, 512 px, 15 epochs, AdamW lr 5e-4, batch 16, AMP). Train split for training, val split for every choice. Grid in `configs/phase7_grid.yaml`.
- Decoding (fixed now, no threshold tuning): MSE rounds the score at 0.5 / 1.5 / 2.5 / 3.5; CORN uses its own rule, grade = number of k with P(grade > k) > 0.5. Phase 4 showed the val-tuned thresholds added nothing on test, and one fixed rule per head keeps the four recipes on equal terms. MSE runs still store val-tuned thresholds in the checkpoint, but they are not used for selection or reporting.
- Per run: the best epoch is the one with the highest val QWK (as in v1). Its val QWK and val grade-4 recall go into the summary CSV.
- **Selection rule (fixed before any run):**
  1. For each recipe, average the best-epoch val QWK over its 3 seeds.
  2. Candidates: the recipe with the highest mean val QWK, plus every recipe within 0.01 of it.
  3. Among the candidates, pick the one with the highest mean val grade-4 recall. If still tied, pick the higher mean val QWK; if still tied, the earlier recipe in the order MSE/off, MSE/on, CORN/off, CORN/on (simplest first).
  4. The v2 checkpoint is the chosen recipe's run with the **median** val QWK of its 3 seeds (ties: lower seed), so the luckiest seed is not the one tested.
  5. All 12 runs must finish; a failed run is re-run with the same seed before selecting. The rule is implemented and unit-tested in `dr_grade.grid.select_recipe` and applied by the Kaggle notebook; no hand-picking.
- Then: **one** APTOS test read of the v2 checkpoint (logged as the second test read; the first was Phase 4) and **one** IDRiD read (all 516 images), each with the decoding above, reported next to v1 (v1's pre-registered numbers and its default-threshold numbers). Nothing is tuned on test or IDRiD. Before these reads, `dr_grade.evaluate` and `dr_grade.external` get CORN support in a separate PR (CI green), including the Phase 4 val check.
- The demo and the HF model repo stay on v1 until the user decides. Decided 2026-12-18: both switched to v2, and v1 is kept under the model repo tag `v1`.
- Done when (build): this plan section with the selection rule is merged, CORN unit tests pass, the Kaggle notebook runs all 12 runs and writes one summary CSV, CI is green. Done when (results): the grid summary, the selection and the two reads are logged in docs/progress.md and docs/results.md.
### Phase 8: referable-DR operating point for v2, started 2026-12-19
- Why: v2's referable decision is a by-product of the 5-class count rule (refer if the predicted grade is >= 2). A screening tool would choose its operating point for a target sensitivity instead (Ideas list; docs/results.md, Limitations).
- Model: v2, `corn_bgoff_s44`, best.pt sha256 `7c5916ec10e25ca03b9c43ffc0c16fdcdd7ffe359fe766537da90320dfe3a551`. No retraining.
- **Rule (fixed before any Phase 8 number is computed):**
  1. Referable score s = the CORN expected grade, the sum over k of P(grade > k), in [0, 4]. It is the `score` column of the saved predictions, which is rounded to 4 decimals. Val scores are rounded the same way.
  2. An image is referred if s >= t.
  3. t is the highest value that gives at least 95% referable (grade >= 2) sensitivity on APTOS val. With the n referable val images sorted by s from high to low, t is the s of the ceil(0.95 n)-th one.
  4. t is chosen once, on val only. Before t is picked, the val re-score must reproduce the checkpoint's val QWK (0.9150, count rule) within 0.01, as in Phase 7.
  5. t is then applied once to the saved v2 predictions of the 2026-12-18 run: `eval_v2/aptos_test/predictions.csv` (550 images, sha256 `47b68b17…1a53`) and `eval_v2/idrid/predictions.csv` (516 images, sha256 `9feda17b…b39b1f`). There is no new inference on test or IDRiD, and nothing is tuned on them.
- Report for val, APTOS test and IDRiD: sensitivity, specificity and referral rate (the share of images referred), with 95% percentile-bootstrap CIs (2,000 resamples of images, seed 0). Each is reported next to the default count-rule decision (predicted grade >= 2) on the same images.
- Caveat: val also chose v2's recipe, seed and best epoch. The val numbers are therefore optimistic, and val sensitivity is >= 95% by construction.
- Done when: this rule is committed; t and the val numbers are logged; after the user's OK, the test and IDRiD numbers are in docs/results.md and docs/progress.md, and CI is green. The demo and the HF model card do not change.
## Constraints
- Dev branch + PR to main, CI green before merge
- Tests use small synthetic images only, no real data in CI
- Never commit images, checkpoints or credentials
- No AI co-author lines in commits
- Test split touched only in Phase 4 and once more in Phase 7, for the one pre-selected v2 checkpoint (Phase 6 reuses the Phase 4 numbers; Phase 8 reuses the saved Phase 7 v2 predictions, with no new inference)
- External data (Phases 6 and 7) is for evaluation only: nothing is trained or tuned on it
- Log progress in docs/progress.md; out-of-scope ideas go under "Ideas" there
## Out of scope
Extra training datasets (EyePACS, Messidor-2, IDRiD), ensembles (including averaging the Phase 7 seeds), clinical claims, a mobile app, hyperparameter sweeps beyond the Phase 7 2x2. IDRiD as an external test set moved into scope in Phase 6 (2026-12-11); training or tuning on it stays out.
