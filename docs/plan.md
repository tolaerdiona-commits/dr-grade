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
### Phase 9: does it know when not to trust itself? (scope change, proposed 2026-12-30)
- Why: v2 catches 95.5% of referable eyes on APTOS test and 81.7% on IDRiD, with the same threshold (Phase 8). Telling a good clinic from a bad one is worth more than another point of QWK.
- **Question:** when the model moves to a clinic it has never seen, (a) can it pick out the photos it will get wrong, and (b) if it can't, how many photos must the clinic label itself before the promised 95% sensitivity is true again?
- Known work, so this is not a new discovery: uncertainty-based referral failing on APTOS (arXiv 2311.16766), leave-one-dataset-out grading (GDRNet, arXiv 2307.04378), and refitting cut-points on 200 local images (CalibCause, arXiv 2610.40699). What this phase adds is small: an equal-workload test of "unsure" for referral, and the cost in local labels, on open data from Morocco, Paraguay and China.
- **Clinics** (each source counts as one "clinic", even where it pools several sites):

  | Data | Country | Photos | Licence | Role |
  |---|---|---:|---|---|
  | APTOS 2019 | India | 3,662 | competition rules, non-commercial | training |
  | IDRiD | India | 516 | CC BY 4.0 | development (already read), then training |
  | FDR26 (Zenodo 23101200) | Morocco | 2,999, about 2,777 after dropping repeats | CC BY 4.0 (record also lists MIT) | fresh, held out in turn |
  | Paraguay (Zenodo 4891308) | Paraguay | 1,437 | CC BY 4.0 | fresh, held out in turn |
  | DeepDRiD regular fundus | China | 2,000 (500 patients) | CC BY-SA 4.0 | fresh, evaluation only |

  Left out: DDR (CC BY-NC-SA), Messidor-2 (request form, no redistribution, no official DR grades), BRSET (credentialed access).
- **What still counts as unseen:** Morocco, Paraguay and DeepDRiD. APTOS test and IDRiD have been read several times, so they are for development only and carry no headline claim.
- **Label rules:** the task is referable DR (grade >= 2), the boundary the scales share. FDR26 uses ALFEDIAM, whose stage 1 is microaneurysms only, as in ICDR. Paraguay's seven stages map to 0, 1, 2, 3, 3, 4, 4. FDR26 has 160 repeated photos, 62 of them with two different grades: drop all 62 pairs and one copy of the others, and split by patient. Report how often the copies disagree on referable DR, as an estimate of label noise.
- **"Unsure" must beat a plain lower threshold.** Unsure photos go to a doctor, and so do positive ones, so any unsure rule catches more disease just by sending more photos. Every comparison is therefore at the same number of photos sent (`dr_grade.referral.compare_extra_referrals`).
- Phase 9 has three gates. Each can end it.
  1. **Gate A, no GPU:** `scripts/local_calibration.py` on the saved v2 IDRiD predictions. Exploratory. Go on if 200 or fewer labelled photos bring mean sensitivity to at least 94% while the model still clears at least 20% of photos. Otherwise the scores are too weak for a useful safety promise.
  2. **Gate B, development fold:** train the v2 recipe (CORN, Ben Graham off, seeds 42/43/44) on APTOS + Morocco + Paraguay, hold out IDRiD. Compare three unsure signals at 10% extra photos: disagreement between the three seeds, distance to the 10 nearest training photos in feature space, and entropy of the predicted grade distribution. (Closeness to the threshold was dropped before any run: among cleared photos it ranks exactly like the score, so it can't beat a lower threshold.) The score is the mean of the three seeds in every comparison, so both rules use the same models. The threshold is set for 95% sensitivity on the training clinics' val photos. Keep the one with the highest sensitivity gain over the lower threshold. If none has a gain above 0, question (a) is answered "no" for this model; carry the best one forward anyway so the answer is confirmed on fresh clinics.
  3. **Gate C, fresh clinics, read once:** commit the chosen signal, threshold rule and code first. Then hold out Morocco, Paraguay and DeepDRiD, one at a time (DeepDRiD is held out of everything). The baseline is the three existing APTOS-only CORN runs from Phase 7.
- Report per clinic, never only pooled: referable sensitivity, specificity and share sent, with 95% bootstrap CIs (by patient where ids exist); the unsure gain at equal workload; sensitivity against the number of local labels (25, 50, 100, 200).
- Success is a clear answer, not a high score. "It can't tell, but N local photos fix it" is a good result.
- Known limits, to be stated with the results: Paraguay has only 6 mild photos and no patient ids, so it is an easy set; FDR26 is roughly balanced by grade, so shares sent are not real screening rates; country, camera and grading team change together, so the cause of a drop can't be separated.
- Compute: 4 training sets x 3 seeds = 12 runs on free Kaggle GPUs, roughly 4.5-6 h in total (scaled by image count from the 548 s per run of the Phase 7 grid). Time one run before starting the rest.
- Done when: gate results are in docs/progress.md, the per-clinic table and one chart are in docs/results.md, CI is green.
### Phase 10: demo rebuilt around the question
- Tasks: three outcomes instead of a bare grade ("no referral", "send to a doctor", "not sure, send to a doctor", the last with its reason); refuse photos that are not a retina or are too poor, checked against DeepDRiD's quality labels; a "new clinic" page with a slider for the number of locally labelled photos that shows how sensitivity and doctor workload change. Example photos only from CC BY sources, with attribution.
- If Phase 9 finds no useful unsure signal, the demo shows that failure and the local-label slider, not a fake "not sure".
- Weights trained with APTOS stay non-commercial. DeepDRiD is not trained on, which avoids the question of whether its share-alike licence reaches the weights.
- Done when: the live demo shows all outcomes on example photos, and someone outside the project can say what it does after 30 seconds without help.
### Phase 11: presentation
- Tasks: README and a 5-minute talk that open with the question, one chart and the demo. Method and testing details move below.
- Done when: the talk has been given once to someone who doesn't know the project.
## Constraints
- Dev branch + PR to main, CI green before merge
- Tests use small synthetic images only, no real data in CI
- Never commit images, checkpoints or credentials
- No AI co-author lines in commits
- Test split touched only in Phase 4 and once more in Phase 7, for the one pre-selected v2 checkpoint (Phase 6 reuses the Phase 4 numbers; Phase 8 reuses the saved Phase 7 v2 predictions, with no new inference)
- External data in Phases 6 to 8 is for evaluation only. Phase 9 trains on IDRiD, FDR26 and Paraguay as its table says; DeepDRiD stays evaluation only
- Morocco, Paraguay and DeepDRiD are each read once as held-out clinics, after the rule is committed. Log every read, including failed or uncommitted runs
- Log progress in docs/progress.md; out-of-scope ideas go under "Ideas" there
## Out of scope
Extra training datasets beyond the Phase 9 table (EyePACS, Messidor-2, DDR), ensembles as a way to raise the score (Phase 9 uses seed disagreement only as an unsure signal), clinical claims, a mobile app, hyperparameter sweeps beyond the Phase 7 2x2. IDRiD as an external test set moved into scope in Phase 6 (2026-12-11), and training on it in Phase 9.
