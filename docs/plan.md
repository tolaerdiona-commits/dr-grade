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
## Constraints
- Dev branch + PR to main, CI green before merge
- Tests use small synthetic images only, no real data in CI
- Never commit images, checkpoints or credentials
- No AI co-author lines in commits
- Test split touched only in Phase 4 (Phase 6 reuses the Phase 4 numbers; it does not read the APTOS test split again)
- External data (Phase 6) is for evaluation only: nothing is trained or tuned on it
- Log progress in docs/progress.md; out-of-scope ideas go under "Ideas" there
## Out of scope
Extra training datasets (EyePACS, Messidor-2, IDRiD), ensembles, clinical claims, a mobile app, hyperparameter sweeps. IDRiD as an external test set moved into scope in Phase 6 (2026-12-11); training or tuning on it stays out.
