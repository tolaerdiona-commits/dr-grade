# Results (Phase 4: held-out test split; Phase 6: external validation; Phase 7: v2)

> **Not for clinical use.** These numbers describe a portfolio model trained on one public dataset. They are not evidence that it is safe for screening or diagnosis.

**Test QWK 0.872 (95% CI 0.842-0.895). Referable DR (grade >= 2): sensitivity 91.0% (87.1-94.6%) at specificity 92.0% (89.1-95.0%).**

**On an external dataset (IDRiD, 516 images, same model and thresholds): QWK 0.733 (0.691-0.769), referable-DR sensitivity 65.9% (60.8-71.0%) at specificity 96.9% (94.3-99.0%). The model under-grades photos from a new clinic and camera.** See [External validation (IDRiD)](#external-validation-idrid).

**v2 (Phase 7, CORN ordinal head; the demo and the published weights since 2026-12-18): APTOS test QWK 0.892 (0.863-0.916), IDRiD QWK 0.726 (0.677-0.768). The paired v2 − v1 QWK difference includes 0 on both sets.** See [Phase 7: v2 vs v1](#phase-7-v2-vs-v1-aptos-test-and-idrid).

**Phase 8 (referable operating point for v2, chosen on val): refer if the expected grade is >= 1.2838. APTOS test sensitivity 95.5% (92.7-98.0%) at specificity 91.7% (88.7-94.6%); IDRiD 81.7% (77.3-85.6%) at 92.7% (89.1-96.2%), short of the 95% target.** See [Phase 8](#phase-8-referable-dr-operating-point-v2).

APTOS numbers come from [metrics_test.json](metrics_test.json), IDRiD numbers from [metrics_idrid.json](metrics_idrid.json) (aggregates only).

## Setup

- **Model:** EfficientNet-B0 (timm, ImageNet-pretrained), 1-output regression head, 512 px, trained on the train split (2,562 images). Details: [progress.md](progress.md), Phase 3.
- **Checkpoint:** best epoch by val QWK (epoch 12, val QWK 0.878 at default thresholds).
- **Rounding thresholds:** 0.772 / 1.482 / 2.302 / 3.352, tuned on val in Phase 3 and used unchanged here. No re-tuning on test.
- **Test split:** 550 images (271 / 56 / 150 / 29 / 44 for grades 0-4), held out since Phase 2 and read **once** for v1 (the v2 reads are under Phase 7), by `scripts/evaluate.py` in [notebooks/evaluate_kaggle.ipynb](../notebooks/evaluate_kaggle.ipynb).
- **Pipeline check (passed):** before the test split was read, the val split was re-scored. Val QWK was 0.8764 vs 0.8780 in the checkpoint (difference 0.0016, tolerance 0.01). With tuned thresholds it was 0.8894 vs 0.8901. The small gap is expected: training scored val with fp16 autocast on GPU, and evaluation ran in fp32 on CPU.
- **Confidence intervals:** 95% percentile bootstrap, 2,000 resamples of test images, seed 42.
- **Run:** Kaggle notebook, commit `dabe061` (merge of PR #5), 2026-12-09, CPU, 546 s.

## Headline metrics

| Metric | Test | 95% CI |
|---|---:|---:|
| Quadratic weighted kappa (QWK) | **0.872** | 0.842-0.895 |
| Accuracy (5-class) | 70.2% | 66.4-74.0% |
| Referable DR sensitivity (grade >= 2) | **91.0%** | 87.1-94.6% |
| Referable DR specificity (grade >= 2) | **92.0%** | 89.1-95.0% |

Accuracy is shown for completeness, but always predicting grade 0 already scores 49%. QWK is the headline: it uses the grade order and penalises far-off grades more. 531 of 550 predictions (96.5%) are within one grade of the label.

**Val vs test.** Test QWK (0.872) is close to val QWK at default thresholds (0.878) and well inside its CI, so model selection on val did not overfit much.

**Tuned thresholds gave no gain on test.** QWK was 0.8716 with the val-tuned thresholds and 0.8723 with the defaults (0.5 / 1.5 / 2.5 / 3.5). The +0.012 they added on val (0.878 -> 0.890) came from fitting val noise, as suspected in Phase 3. The tuned thresholds are the pre-registered choice, so they stay the reported number.

## Referable DR (grade >= 2)

Derived from the 5-class prediction (predicted grade >= 2), not from a separate operating point chosen for screening.

| | Predicted referable | Predicted non-referable |
|---|---:|---:|
| **Truly referable** (n = 223) | TP 203 | FN 20 |
| **Truly non-referable** (n = 327) | FP 26 | TN 301 |

- **Misses (20):** 17 are moderate (grade 2) called mild (13) or no DR (4). The other 3 are more severe: one severe called mild, one proliferative called mild and one proliferative called no DR.
- **False alarms (26):** 25 are mild (grade 1) called moderate or severe; only 1 of 271 no-DR images was flagged.
- 36 of the 46 referable errors are mild/moderate mix-ups at the grade 1/2 boundary.

## Per-class recall

| Grade | n (test) | Recall | 95% CI |
|---|---:|---:|---:|
| 0 No DR | 271 | 95.2% | 92.4-97.7% |
| 1 Mild | 56 | 35.7% | 24.0-49.0% |
| 2 Moderate | 150 | 52.7% | 44.7-60.7% |
| 3 Severe | 29 | 48.3% | 29.6-66.7% |
| 4 Proliferative DR | 44 | 34.1% | 20.0-48.8% |

## Confusion matrix

![Confusion matrix on the test split](assets/confusion_matrix.png)

- **Severe is over-predicted and proliferative under-predicted.** The model predicts grade 3 for 88 images (29 truly are) and grade 4 for only 22 (44 truly are). 54 of 150 moderate images (36%) are called severe, and 27 of 44 proliferative images (61%) are called severe or moderate.
- This is the usual pull towards the middle of an MSE regression head: scores for the rarest, top grade tend to stay below the grade-4 threshold (3.35). The tuned grade 2/3 threshold (2.30 vs the default 2.5) likely adds to the moderate -> severe shift.
- QWK stays high despite low recall for grades 1-4 because almost all errors are one grade off, which QWK penalises lightly.

## Grad-CAM

- **Method:** Grad-CAM on the last conv block (`bn2`, 16x16 at 512 px input). The target is the regression score, so a map shows regions that push the prediction towards a *higher* grade.
- **Cases:** one randomly drawn correct test image per grade (random, not the most confident, to avoid cherry-picking) and the 5 test images with the largest |score - true grade|.
- **Where:** the gallery is in the public [Kaggle evaluation notebook](https://www.kaggle.com/code/erdiona/dr-grade-test-evaluation-grad-cam). It is not committed here: the images show the competition photos themselves, and rule 7.B forbids publishing the data outside the competition.
- **Observations:**
  - The maps are faint and diffuse, not sharp spots on individual lesions. At 16x16 resolution, small lesions (microaneurysms, small haemorrhages) cannot show up as distinct spots.
  - All 5 worst errors are proliferative (grade 4) images that were under-called. This matches the confusion matrix: the model's main failure is not reaching grade 4.

## External validation (IDRiD)

Added after the project was finished (scope change on 2026-12-11, see [plan.md](plan.md), Phase 6). Same v1 model, same thresholds: nothing was retrained or re-tuned, and the APTOS test split was not read again (its numbers below are the Phase 4 ones).

### Setup

- **Data:** IDRiD disease grading, all 516 images. The images come from one eye clinic in Nanded, Maharashtra, India, taken 2009-2017 on one camera (Kowa VX-10α, 50° field, dilated pupils), as 4288×2848 JPEGs. They are graded 0-4 on the international clinical DR scale, the same scale as APTOS. The macular-edema grade is not used. IDRiD's own train (413) / test (103) folders only matter for models trained on IDRiD, so both are scored; the test folder alone is reported below as a secondary number.
- **Source:** Porwal P, Pachade S, Kamble R, Kokare M, Deshmukh G, Sahasrabuddhe V, Meriaudeau F. *Indian Diabetic Retinopathy Image Dataset (IDRiD).* IEEE Dataport, 2018. [doi:10.21227/H25W98](https://doi.org/10.21227/H25W98). CC BY 4.0. Data descriptor: *Data* 2018, 3(3):25, [doi:10.3390/data3030025](https://doi.org/10.3390/data3030025).
- **Copy used:** the Hugging Face mirror [amin-nejad/idrid-disease-grading](https://huggingface.co/datasets/amin-nejad/idrid-disease-grading) at commit `6dc04fe` (the original JPEGs in parquet). Its grade counts match the official split: train 134 / 20 / 136 / 74 / 49 and test 34 / 5 / 32 / 19 / 13 for grades 0-4. No IDRiD image is in git or CI.
- **Model:** the published v1 weights, [erdionatola/dr-grade-efficientnet-b0](https://huggingface.co/erdionatola/dr-grade-efficientnet-b0) at commit `1d9c396`. These are the weights the demo uses, byte-identical to the Phase 5 export of the Phase 3 `best.pt`. Thresholds 0.772 / 1.482 / 2.302 / 3.352, as in Phase 4.
- **Pipeline check (passed):** the APTOS val images are not on the machine that ran this, so the Phase 4 val check could not be repeated. Instead, the pinned weights were run on the three demo example photos and reproduced the Phase 5 PyTorch scores exactly (0.0365 / 0.3633 / 1.1028). Preprocessing is the same code (crop, pad to square, resize to 512). A visual check of 4 preprocessed IDRiD images showed a centred, complete fundus.
- **Metrics:** `dr_grade.evaluate.summarize`, as in Phase 4: same definitions, 95% percentile bootstrap, 2,000 resamples, seed 42.
- **Run:** `scripts/evaluate_idrid.py`, commit `96af0b5`, 2026-12-11, CPU, 98 s.

### APTOS test vs IDRiD

| Metric | APTOS test (n = 550) | IDRiD (n = 516) |
|---|---:|---:|
| Quadratic weighted kappa (QWK) | **0.872** (0.842-0.895) | **0.733** (0.691-0.769) |
| Accuracy (5-class) | 70.2% (66.4-74.0%) | 51.6% (47.3-55.6%) |
| Within one grade | 96.5% | 86.6% |
| Referable DR sensitivity (grade >= 2) | **91.0%** (87.1-94.6%) | **65.9%** (60.8-71.0%) |
| Referable DR specificity (grade >= 2) | **92.0%** (89.1-95.0%) | **96.9%** (94.3-99.0%) |
| Referable TP / FN / FP / TN | 203 / 20 / 26 / 301 | 213 / 110 / 6 / 187 |
| QWK at default thresholds (0.5 / 1.5 / 2.5 / 3.5) | 0.872 | 0.713 |

| Recall by grade | APTOS test | IDRiD |
|---|---:|---:|
| 0 No DR | 95.2% (92.4-97.7%), n = 271 | 87.5% (82.4-92.4%), n = 168 |
| 1 Mild | 35.7% (24.0-49.0%), n = 56 | 32.0% (13.6-52.0%), n = 25 |
| 2 Moderate | 52.7% (44.7-60.7%), n = 150 | 36.9% (30.1-44.2%), n = 168 |
| 3 Severe | 48.3% (29.6-66.7%), n = 29 | 40.9% (30.5-51.3%), n = 93 |
| 4 Proliferative DR | 34.1% (20.0-48.8%), n = 44 | 17.7% (8.2-27.9%), n = 62 |

The two sets have different grade mixes. Referable DR is 62.6% of IDRiD and 40.5% of APTOS test, and IDRiD has relatively more severe and proliferative images (18% and 12% vs 5% and 8%). Accuracy, sensitivity, specificity and QWK all depend on that mix, so the columns are not a pure model-to-model comparison. Per-class recall does not depend on the mix, and it is lower on IDRiD for every grade (for grade 1 the CIs overlap widely).

![Confusion matrix on IDRiD](assets/confusion_matrix_idrid.png)

### What changed

- **Systematic under-grading.** 206 of the 250 IDRiD errors (82%) are below the true grade. On APTOS test the errors leaned slightly the other way (99 above, 65 below). The mean score by true grade is 0.30 / 0.53 / 1.42 / 2.28 / 2.65. For every grade from 1 up, the average image scores below that grade's lower threshold (0.77 / 1.48 / 2.30 / 3.35).
- **The sensitivity loss is mostly moderate DR.** 91 of the 110 misses are moderate (grade 2) images, called mild (62) or no DR (29). Another 12 are severe images called mild or no DR, and 7 are proliferative images called mild. On APTOS test only 4 moderate images were called no DR; on IDRiD it is 29.
- **Specificity goes up for the same reason.** A model that scores low flags fewer images: only 6 of 193 non-referable images are flagged (5 no DR, 1 mild).
- **Grade 4 gets worse.** 11 of 62 proliferative images (18%) are graded 4, and 45% are called severe. The Phase 4 weakness at the top grade carries over and grows.
- **Rounding is not the cause.** With the default thresholds QWK is lower still (0.713). The val-tuned thresholds sit below the defaults from grade 2 up, which helps a model that scores low. The gap is in the scores themselves.
- **IDRiD's official test folder is harder.** On its 103 images QWK is 0.604 (0.474-0.716), against 0.763 (0.721-0.800) on the 413 train-folder images. The grade mix of the two folders is similar, and neither folder was used for anything but scoring. Why the test folder scores lower is not known. Work that trains on IDRiD reports on these 103 images, and the v1 model scores 0.604 there.

### Possible causes (not tested)

- **Camera and image appearance.** IDRiD comes from one camera at one clinic; APTOS mixes cameras and clinics. Some IDRiD photos are dark and low in contrast (seen in the 4-image check), which can hide small lesions.
- **Grading protocol.** Different clinics and graders. The errors pile up at the mild/moderate boundary, where graders disagree most. If IDRiD's graders call "moderate" at a lower lesion load than APTOS's, a model trained on APTOS labels under-grades. Checking this would need a second grading of the same images.
- **The demo showed the same pattern.** The Phase 5 example photos from other cameras were also under-graded (the proliferative example scores 1.10, mild).

### What it means

- The APTOS test numbers do not carry over to a new clinic and camera. At 65.9% sensitivity, about one in three referable IDRiD eyes would not be flagged.
- Closing the gap needs data from the new setting: for example, recalibrate the score or pick an operating point on part of IDRiD and report on the rest, or train on several datasets. Both would tune on IDRiD, which this check rules out; they are listed under Ideas in [progress.md](progress.md).
- **Limits of this check:** one grade per image (the data paper does not say how many experts graded); 25 mild images, so grade-1 recall has a CI of 13.6-52.0%; and the pipeline check rests on 3 photos rather than the 550-image val check of Phase 4.

## Phase 7: v2 candidates (validation only)

The 2x2 from [plan.md](plan.md) (Phase 7) tested two candidate fixes for v1's weak grade 4 and its under-grading on IDRiD: loss {MSE, CORN ordinal} × Ben Graham {off, on}, 3 seeds each, everything else as v1. All numbers below are on the **val** split (550 images), which also chose each run's best epoch, so they are optimistic. Summaries: [phase7/](phase7/).

| Recipe | Val QWK, mean ± SD over 3 seeds | Val recall, grade 4 | Val recall, grade 3 |
|---|---:|---:|---:|
| MSE, Ben Graham off (v1 recipe) | 0.877 ± 0.008 | 22% | 64% |
| MSE, Ben Graham on | 0.860 ± 0.006 | 17% | 41% |
| **CORN, Ben Graham off (selected)** | **0.913 ± 0.006** | **48%** | 51% |
| CORN, Ben Graham on | 0.910 ± 0.007 | 31% | 66% |

- **CORN beats MSE** on val by 0.035 QWK, about 5 seed SDs, and roughly doubles grade-4 recall. **Ben Graham** hurts MSE and makes no real difference for CORN.
- **The selection rule picked CORN with Ben Graham off.** The rule was fixed before any run: highest mean val QWK; recipes within 0.01 count as tied and grade-4 recall decides. Both CORN recipes tied on QWK, and grade-4 recall chose Ben Graham off. The checkpoint that gets the reads is its median-QWK seed, `corn_bgoff_s44` (epoch 8, val QWK 0.915).
- **Reproducibility check:** the MSE / Ben Graham off / seed 42 run reproduced v1's val numbers exactly (epoch 12, val QWK 0.878).
- **Then:** `corn_bgoff_s44` was scored on the APTOS test split and on IDRiD, with nothing tuned. It was scored twice on each, with identical results; see the correction below. See [Phase 7: v2 vs v1](#phase-7-v2-vs-v1-aptos-test-and-idrid).

## Phase 7: v2 vs v1 (APTOS test and IDRiD)

**Correction (2026-12-19):** APTOS test was scored 3 times, not 2: v1 on 2026-12-09, v2 on 2026-12-11 at `d91aadb` (found later from downloaded outputs) and v2 on 2026-12-18 at `9f7a2c1` (the committed run below). IDRiD was scored twice, both times with v2. Both v2 runs used the same checkpoint (sha256 `7c5916ec…a551`) and fixed decoding and gave identical results, and no model or decoding choice was made between them. Details: [progress.md](progress.md), Phase 7, read attempt 1.

Since 2026-12-18 the demo and the published HF weights are v2. v1 stays available under the model repo's `v1` tag. v2 numbers come from [metrics_test_v2.json](metrics_test_v2.json) and [metrics_idrid_v2.json](metrics_idrid_v2.json) (aggregates only).

### How v2 was picked

- **Grid:** the 2x2 above, loss {MSE, CORN} × Ben Graham {off, on}, 3 seeds each, scored on the APTOS **val** split only. The test split and IDRiD were not used for any choice.
- **Rule fixed in advance:** the rule was written into [plan.md](plan.md) (Phase 7) and committed before any run. It takes the highest mean val QWK, and recipes within 0.01 of it count as tied. Among tied recipes, mean val grade-4 recall decides. The recipe's median-QWK seed becomes the checkpoint, so the luckiest seed is not the one tested. The rule is applied by code (`dr_grade.grid.select_recipe`).
- **Result:** the two CORN recipes tied on val QWK (0.913 and 0.910). Grade-4 recall (48% vs 31%) chose **CORN, Ben Graham off**. Its median seed is **`corn_bgoff_s44`** (epoch 8, val QWK 0.915).
- **Decoding:** v2 uses CORN's count rule (grade = number of k with P(grade > k) > 0.5), fixed before the grid. Nothing was tuned on val, test or IDRiD. v1 keeps its pre-registered val-tuned thresholds. Its default-threshold QWK is listed as well.

### Run

- **Where:** one Kaggle notebook run ([notebooks/evaluate_v2_kaggle.ipynb](../notebooks/evaluate_v2_kaggle.ipynb)) from commit `9f7a2c1` (merge of PR #16), 2026-12-18, **on CPU** (418 s for APTOS test, 205 s for IDRiD). This was the project's third and last APTOS test read: v1 in Phase 4, v2 on 2026-12-11 at `d91aadb` (see the correction above), then this run, whose metrics are the committed ones.
- **Guards (passed):**
  - Guard 1: no v2 test metrics in the repo yet.
  - Guard 2: exactly one `corn_bgoff_s44/best.pt` was attached, with sha256 `7c5916ec10e25ca03b9c43ffc0c16fdcdd7ffe359fe766537da90320dfe3a551`. That is the hash recorded from the grid output, and both metrics files record it.
  - The grid's `selection.json` named the same run.
- **Pipeline check (passed):** val QWK re-scored at 0.9173 vs 0.9150 in the checkpoint (difference 0.0023, tolerance 0.01). Training scored val with fp16 autocast on GPU, and this run used fp32 on CPU.
- **IDRiD:** all 516 images, same mirror and commit as Phase 6 (`6dc04fe`).
- **Confidence intervals:** 95% percentile bootstrap, 2,000 resamples, seed 42, as before.

### Results

| Metric | APTOS test v1 | APTOS test v2 | IDRiD v1 | IDRiD v2 |
|---|---:|---:|---:|---:|
| QWK | 0.872 (0.842-0.895) | **0.892** (0.863-0.916) | 0.733 (0.691-0.769) | **0.726** (0.677-0.768) |
| Accuracy (5-class) | 70.2% (66.4-74.0%) | **82.0%** (78.7-85.1%) | 51.6% (47.3-55.6%) | **50.4%** (45.9-54.7%) |
| Within one grade | 96.5% | **95.8%** | 86.6% | **89.5%** |
| Referable DR sensitivity (grade >= 2) | 91.0% (87.1-94.6%) | **90.1%** (85.6-93.7%) | 65.9% (60.8-71.0%) | **74.3%** (69.4-79.0%) |
| Referable DR specificity (grade >= 2) | 92.0% (89.1-95.0%) | **93.6%** (90.7-96.2%) | 96.9% (94.3-99.0%) | **96.9%** (94.4-99.0%) |
| Referable TP / FN / FP / TN | 203 / 20 / 26 / 301 | 201 / 22 / 21 / 306 | 213 / 110 / 6 / 187 | 240 / 83 / 6 / 187 |
| QWK, v1 at default thresholds | 0.872 | | 0.713 | |

| Recall by grade | APTOS test v1 | APTOS test v2 | IDRiD v1 | IDRiD v2 |
|---|---:|---:|---:|---:|
| 0 No DR | 95.2% (92.4-97.7%) | 97.8% (95.9-99.3%) | 87.5% (82.4-92.4%) | 70.2% (63.4-77.1%) |
| 1 Mild | 35.7% (24.0-49.0%) | 53.6% (40.0-66.7%) | 32.0% (13.6-52.0%) | 48.0% (27.3-68.4%) |
| 2 Moderate | 52.7% (44.7-60.7%) | 82.7% (76.3-88.3%) | 36.9% (30.1-44.2%) | 55.4% (47.9-63.4%) |
| 3 Severe | 48.3% (29.6-66.7%) | 31.0% (14.7-48.1%) | 40.9% (30.5-51.3%) | 22.6% (14.0-31.2%) |
| 4 Proliferative DR | 34.1% (20.0-48.8%) | 52.3% (37.3-66.7%) | 17.7% (8.2-27.9%) | 25.8% (15.4-37.0%) |

Grade counts: APTOS test 271 / 56 / 150 / 29 / 44, IDRiD 168 / 25 / 168 / 93 / 62.

| IDRiD QWK by source folder | v1 | v2 |
|---|---:|---:|
| IDRiD train folder (n = 413) | 0.763 (0.721-0.800) | 0.742 (0.689-0.791) |
| IDRiD test folder (n = 103) | 0.604 (0.474-0.716) | 0.662 (0.549-0.753) |

### Paired comparison

Both models scored the same images. So instead of comparing two separate CIs, the v2 − v1 difference is bootstrapped directly.
- **Method:** 10,000 resamples of image ids, seed 0. Each resample is applied to both models, and the CI is the 2.5th-97.5th percentile of the differences.
- **Inputs:** the saved per-image predictions of the four reads above. Nothing was re-run, and the test split and IDRiD were not read again.
- **Script:** [scripts/paired_bootstrap.py](../scripts/paired_bootstrap.py). The prediction files stay off the repo (rule 7.B for APTOS).
- **Check:** both predictions files reproduce the committed point metrics, and the ids and labels match one-to-one (550 and 516 images).

| v2 − v1 (95% paired CI) | APTOS test | IDRiD |
|---|---:|---:|
| QWK | +0.020 (−0.008 to +0.051) | −0.006 (−0.052 to +0.037) |
| Accuracy | **+11.8 pts (+7.8 to +15.6)** | −1.2 pts (−5.8 to +3.5) |
| Referable sensitivity | −0.9 pts (−5.6 to +3.9) | **+8.4 pts (+3.6 to +13.2)** |
| Referable specificity | +1.5 pts (−1.2 to +4.1) | 0.0 pts (−2.6 to +2.6) |
| Recall, grade 0 | **+2.6 pts (+0.4 to +5.1)** | **−17.3 pts (−23.5 to −11.1)** |
| Recall, grade 4 | **+18.2 pts (+5.1 to +31.7)** | +8.1 pts (−4.1 to +20.3) |

Bold: the 95% CI excludes 0.
- **QWK:** the difference includes 0 on both sets.
- **APTOS test:** v2 is better on accuracy, grade-0 recall and grade-4 recall.
- **IDRiD:** v2 is better on referable sensitivity and worse on grade-0 recall.
- **Paired vs separate CIs:** three of these differences exclude 0 although the two separate CIs overlap: APTOS grade-0 and grade-4 recall, and IDRiD sensitivity.
- **Caveats:**
  - This analysis was added after the reads.
  - It reports 12 intervals with no correction for multiple comparisons.
  - None of these comparisons was pre-registered. APTOS grade-4 recall comes closest to a stated aim: the grid was meant to fix it, and it was the tie-breaker. Read the rest as descriptive.

### What it shows

- **Headline QWK: no clear difference.** v1's and v2's separate CIs overlap for QWK, referable sensitivity and referable specificity, on both APTOS test and IDRiD. The paired CI of the QWK difference includes 0 on both sets (APTOS +0.020, IDRiD −0.006). The separate CIs don't overlap only for APTOS accuracy, moderate (grade 2) recall on both sets, and IDRiD no-DR (grade 0) recall, which got worse.
- **APTOS test: v2 fixes v1's severe over-call.** v1 predicted grade 3 for 88 images, and v2 predicts it for 18 (29 are truly severe). This moves moderate recall from 52.7% to 82.7% and accuracy from 70.2% to 82.0%. Severe recall drops from 48.3% to 31.0%. Grade-4 recall rises from 34.1% to 52.3%, the gain the grid was looking for. The separate CIs overlap, but the paired difference (+18.2 pts, +5.1 to +31.7) excludes 0. Referable sensitivity and specificity barely change.
- **IDRiD: same QWK, more referable eyes flagged.** Sensitivity rises from 65.9% to 74.3% (83 misses instead of 110). The paired difference is +8.4 pts (+3.6 to +13.2). Specificity is unchanged at 96.9%. The QWK CIs overlap almost completely (0.733 vs 0.726).
- **IDRiD: the under-grading remains.** 195 of v2's 256 errors (76%) are below the true grade; for v1 it was 82%. The pattern has moved, though. v2 calls 44 of 168 no-DR images mild, so grade-0 recall falls from 87.5% to 70.2%. These are still not referable, so specificity does not change. Severe recall falls from 40.9% to 22.6%.
- **IDRiD source folders:** v2 scores 0.742 on IDRiD's train folder and 0.662 on its test folder, against 0.763 and 0.604 for v1. The test-folder gap is smaller, but on 103 images the CIs are wide and overlap.
- **Bottom line:** the CORN head helps on APTOS in ways that show up in grade-level metrics (accuracy, moderate and proliferative recall). It does not close the gap to a new clinic and camera. IDRiD QWK is unchanged. Referable sensitivity there is higher (paired CI excludes 0), but grade-0 recall is clearly lower.

## Phase 8: referable-DR operating point (v2)

Until now, v2's referable decision has been a by-product of its 5-class count rule: refer if the predicted grade is >= 2. Phase 8 instead picks a cutoff on the continuous score for a target sensitivity, as a screening tool would. The rule was committed to [plan.md](plan.md) (Phase 8, commit `e63983e`) before any Phase 8 number was computed. Aggregates: [phase8/](phase8/).

### Rule and run

- **Score:** the CORN expected grade, sum over k of P(grade > k), rounded to 4 decimals as in the saved predictions. An image is referred if score >= t.
- **Threshold:** the highest t that gives at least 95% referable sensitivity on APTOS **val**. With 223 referable val images, t is the score of the ceil(0.95 × 223) = 212th highest, so **t = 1.2838**. On every set it refers more images than the count rule.
- **Val:** the 550 val images, scored with `corn_bgoff_s44` (sha256 `7c5916ec…a551`) on CPU at commit `9ef2673`. The val check passed: QWK 0.9173 vs 0.9150 in the checkpoint, the same value as in the Phase 7 reads.
- **Test and IDRiD:** t was applied once to the saved v2 predictions of the 2026-12-18 run (sha256 `47b68b17…` and `9feda17b…`, checked by the script). There was no new inference, and nothing was tuned on either set.
- **Confidence intervals:** 95% percentile bootstrap, 2,000 resamples of images, seed 0. Both rules are scored on the same resamples. The Phase 7 tables used seed 42, so the count-rule CIs here differ from them slightly; the point numbers are the same.

### Results

| Set | Rule | Sensitivity | Specificity | Referral rate | TP / FN / FP / TN |
|---|---|---:|---:|---:|---:|
| APTOS val (n = 550) | **score >= 1.2838** | 95.1% (91.8-97.7%) | 93.9% (91.2-96.4%) | 42.2% (38.0-46.4%) | 212 / 11 / 20 / 307 |
| | count rule (grade >= 2) | 90.1% (86.0-93.9%) | 95.1% (92.7-97.3%) | 39.5% (35.3-43.5%) | 201 / 22 / 16 / 311 |
| APTOS test (n = 550) | **score >= 1.2838** | **95.5%** (92.7-98.0%) | 91.7% (88.7-94.6%) | 43.6% (39.6-48.0%) | 213 / 10 / 27 / 300 |
| | count rule (grade >= 2) | 90.1% (86.0-93.7%) | 93.6% (90.7-96.1%) | 40.4% (36.4-44.7%) | 201 / 22 / 21 / 306 |
| IDRiD (n = 516) | **score >= 1.2838** | **81.7%** (77.3-85.6%) | 92.7% (89.1-96.2%) | 53.9% (49.6-57.9%) | 264 / 59 / 14 / 179 |
| | count rule (grade >= 2) | 74.3% (69.6-78.9%) | 96.9% (94.3-99.0%) | 47.7% (43.2-51.7%) | 240 / 83 / 6 / 187 |

**Val caveat:** val also chose v2's recipe, seed and best epoch, and now t. The val rows are therefore optimistic, and val sensitivity is >= 95% by construction. Test and IDRiD are the honest numbers.

### What it shows

- **APTOS test: the 95% target holds.** Sensitivity is 95.5%. Misses fall from 22 to 10 referable images, at the cost of 6 more false referrals (27 vs 21). Specificity drops from 93.6% to 91.7%, and the referral rate rises by 3.3 points.
- **IDRiD: the target does not carry over.** Sensitivity rises from 74.3% to 81.7% (59 misses instead of 83), well short of 95%. Specificity falls from 96.9% to 92.7% (14 false referrals instead of 6). An operating point chosen on APTOS does not fix the under-grading on a new clinic and camera. Getting 95% there would need a cutoff chosen on IDRiD data, which this project rules out.
- **No significance claim.** For every metric on every set, the two rules' separate CIs overlap. No paired comparison was pre-registered for Phase 8, so none is reported.
- **The demo and the HF model card are unchanged.** They still use the count rule.

## Limitations

- **No patient ids.** APTOS has one row per image and no patient id, so the two eyes of one patient (and repeat photos) can sit in different splits. The model may have seen the fellow eye of a test image during training, so test scores are likely somewhat optimistic.
- **Noisy validation.** Val has 550 images. Val QWK swung by up to 0.04 between neighbouring late epochs, and both the best epoch and the thresholds were chosen on that set. The test run confirmed it: the thresholds tuned on val added nothing on test.
- **Small rare classes.** Test has 29 severe (grade 3) and 44 proliferative (grade 4) images, so their recall CIs are wide (grade 3: 29.6-66.7%). One image moves grade-3 recall by 3.4 points.
- **Weak on the top grade.** Only 34% of proliferative images are graded 4. For a referral decision this matters less (all but 2 are still flagged referable), but the grade itself is unreliable at the top of the scale.
- **Trained on a single dataset.** All training images come from APTOS 2019: rural screening clinics in India, several cameras, one grade per image from one clinician. The one external check so far (IDRiD, one clinic and camera in India) shows a clear drop: QWK 0.733 and referable sensitivity 65.9%, with systematic under-grading (see above). Other populations, cameras and grading protocols (e.g. Messidor-2, EyePACS) are untested.
- **Label and image noise.** The data page warns of noisy labels and of blurred, under- or over-exposed images. No image-quality filter is applied, and there is no second grader to measure label agreement against.
- **Referable DR is a by-product.** Sensitivity and specificity in the main tables come from the 5-class decoding. Phase 8 adds an operating point chosen on val for 95% sensitivity. It holds on APTOS test (95.5%) but not on IDRiD (81.7%).
- **Grad-CAM is coarse and correlational.** A diffuse 16x16 map shows where the score is sensitive, not why. It does not prove the model uses lesions rather than camera or exposure artefacts.
- **Not a medical device.** No prospective or clinical validation and no regulatory review. Not for clinical use.

## Reproduce

1. Kaggle notebook with the APTOS competition data and the Phase 3 `best.pt` attached, internet on: [notebooks/evaluate_kaggle.ipynb](../notebooks/evaluate_kaggle.ipynb), Run All.
2. Or locally: `uv run python scripts/evaluate.py --checkpoint best.pt --data-dir data/raw --out-dir outputs/eval` (needs all train images).
3. Redraw the confusion matrix from the metrics: `uv run python scripts/plot_results.py --metrics docs/metrics_test.json --out-dir docs/assets`.
4. IDRiD external validation (CPU, ~2 min, downloads ~200 MB of IDRiD plus the pinned v1 weights): `uv sync --group data && uv run python scripts/evaluate_idrid.py --out-dir outputs/eval_idrid`. Writes `metrics.json` (copied to `docs/metrics_idrid.json`), `confusion_matrix.png` (copied to `docs/assets/confusion_matrix_idrid.png`) and per-image `predictions.csv` (kept in `outputs/`).
5. Paired v2 − v1 comparison from saved predictions (no model, no images): `uv run python scripts/paired_bootstrap.py --pair aptos_test <v1 predictions.csv> <v2 predictions.csv> --pair idrid <v1 IDRiD predictions.csv> <v2 IDRiD predictions.csv>`. The v1 APTOS and both v2 prediction files are Kaggle notebook outputs and are not in the repo.
