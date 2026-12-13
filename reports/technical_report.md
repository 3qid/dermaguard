# DermaGuard AI technical report

Status: documentation compiled from saved result files. All experimental numbers below are labeled MEASURED and were copied from the saved files named in each section. No model was run while writing this report.

## 1. Objective

The project evaluated a frozen EfficientNet-B0 classifier for seven dermoscopic lesion classes using HAM10000. Model selection was performed on validation data only. The test split remained closed until the authorized final evaluation, and no post-test tuning was performed.

## 2. Data and split

MEASURED from `reports/dataset_analysis.md`: metadata rows `10015`; valid JPEG images `10015`; unique `lesion_id` values `7470`; missing or unmapped labels `0`; images failing JPEG verification `0`.

MEASURED class counts from `reports/dataset_analysis.md`:

| class | images | percent |
| --- | ---: | ---: |
| MEL | 1113 | 11.11 |
| NV | 6705 | 66.95 |
| BCC | 514 | 5.13 |
| AKIEC | 327 | 3.27 |
| BKL | 1099 | 10.97 |
| DF | 115 | 1.15 |
| VASC | 142 | 1.42 |

MEASURED split sizes from `reports/stage2_splits.md`:

| split | images | proportion | lesions |
| --- | ---: | ---: | ---: |
| train | 6852 | 68.42% | 5120 |
| validation | 1710 | 17.07% | 1282 |
| test | 1453 | 14.51% | 1068 |

MEASURED from `reports/stage2_splits.md`: lesion IDs in more than one split `0`; seed `42`; group column `lesion_id`.

## 3. Methodology

The final model was EfficientNet-B0 initialized from ImageNet, with the classifier head replaced for the seven configured classes. Training used the saved Stage 4 configuration: image size `224`, AdamW, CosineAnnealingLR, balanced inverse-frequency class weighting, and selection by validation macro-F1. The checkpoint was selected at the best validation epoch recorded in `reports/stage4_results.json`.

MEASURED training summary from `reports/stage4_results.json` and `reports/stage4_transfer_learning.md`: epochs completed `10`; training seconds `1356.3871811`; peak GPU memory GB `0.27300024032592773`; parameters `4016515`; model size MB `15.321788787841797` (`15.32 MB` in the saved report).

Inference used the imported training/evaluation transform, single original view, argmax over seven softmax probabilities, no TTA, no threshold, and no temperature scaling. The app imports `build_transforms`, `load_checkpoint`, and `autocast_context` from project modules rather than copying preprocessing.

## 4. Leakage prevention

- Splits were grouped by `lesion_id`; MEASURED lesion overlap across splits is `0` in `reports/stage2_splits.md`.
- Baseline C and model selection used validation results only.
- Stage 5 TTA and threshold trade-offs used validation only; `reports/stage5_tta_results.json` records `test_manifest_loaded: false`.
- Stage 6 saved raw predictions before computing metrics and reports, then read from `outputs/stage6/test_predictions.npz`.
- The Streamlit app reads `reports/stage6_results.json` and saved figures; it does not load `data/splits/test.csv` or run the model on test images.
- A Stage 8 guard test statically and dynamically enforces that app and inference code never reads `data/splits/test.csv`.

## 5. Experiments

All values in this section are MEASURED and copied from saved reports.

### Baseline 0, SIFT, EfficientNet-B0, and TTA

| experiment | split | accuracy | balanced accuracy | macro F1 | MEL recall | source |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Baseline 0 majority class | validation | 0.6713 | 0.1429 | 0.1148 | 0.0000 | `reports/stage3_baselines.md` |
| Baseline 0 majority class | test | 0.6765 | 0.1429 | 0.1153 | 0.0000 | `reports/stage6_results.json` |
| SIFT BoVW + LinearSVC C=1.0 | validation | 0.5819 | 0.3367 | 0.2732 | 0.2406 | `reports/stage3_baselines.md` |
| SIFT BoVW + LinearSVC C=1.0 | test | 0.5602 | 0.3007 | 0.2436 | 0.1859 | `reports/stage6_results.json` |
| EfficientNet-B0 frozen | validation | 0.7409 | 0.6931 | 0.6089 | 0.5455 | `reports/stage4_results.json` |
| EfficientNet-B0 frozen | test | 0.7426 | 0.7006 | 0.6159 | 0.6090 | `reports/stage6_results.json` |
| EfficientNet-B0 with TTA | validation | 0.7591 | 0.7040 | 0.6184 | 0.4866 | `reports/stage5_tta_results.json` |

MEASURED TTA decision from `reports/stage5_tta_results.json`: `keep_tta: false`; macro-F1 gain `0.009460537056376728`; melanoma recall gain `-0.05882352941176466`; selected model `single-view EfficientNet-B0`.

MEASURED final-model ROC-AUC from `reports/stage6_results.json`: OvR macro ROC-AUC `0.9366596846108243`.

### Bootstrap confidence intervals

MEASURED from `reports/stage6_results.json`; bootstrap resamples `2000`; seed `42`.

| metric | estimate | 95% CI |
| --- | ---: | --- |
| macro F1 | 0.6159 | [0.5675, 0.6567] |
| balanced accuracy | 0.7006 | [0.6518, 0.7495] |
| MEL recall | 0.6090 | [0.5315, 0.6855] |
| recall NV | 0.7731 | [0.7469, 0.8002] |
| recall BCC | 0.8333 | [0.7407, 0.9206] |
| recall AKIEC | 0.6818 | [0.5385, 0.8158] |
| recall BKL | 0.6810 | [0.6096, 0.7516] |
| recall DF | 0.5000 | [0.2632, 0.7333] |
| recall VASC | 0.8261 | [0.6522, 0.9615] |

### Validation-to-test comparison

MEASURED from `reports/stage6_results.json`:

| split | accuracy | balanced accuracy | macro F1 | MEL recall | MEL support |
| --- | ---: | ---: | ---: | ---: | ---: |
| validation (Stage 4 best checkpoint) | 0.7409 | 0.6931 | 0.6089 | 0.5455 | 187 |
| test (frozen model, corrected rerun) | 0.7426 | 0.7006 | 0.6159 | 0.6090 | 156 |

MEASURED deltas from `reports/stage6_results.json`: macro-F1 `0.0070017913333140225`; balanced accuracy `0.0074884892866070585`; accuracy `0.0016658415941206428`; MEL recall `0.0635198135198135`. The saved explanation is that validation and test are disjoint lesion groups and the differences are finite-sample variation rather than tuning gains.

## 6. Error analysis

MEASURED from `reports/stage6_results.json`: MEL predicted as NV `23`; NV predicted as MEL `119`; MEL precision `0.38934426229508196`.

The largest saved confusions were NV to MEL `119`, NV to BKL `54`, NV to BCC `27`, BKL to MEL `23`, MEL to NV `23`, MEL to BKL `18`, BKL to AKIEC `14`, MEL to AKIEC `14`, NV to VASC `10`, and BKL to BCC `8`.

Interpretation copied from the saved report: MEL and NV share overlapping dermoscopic patterns such as pigment network and irregular streaks, and NV dominates the dataset, so benign nevi are the most common confused class in both directions; small DF and VASC support makes their rates noisy. MEL precision is low, meaning the model produces many false melanoma alarms.

## 7. Grad-CAM

MEASURED from `reports/stage6_results.json`: target layer `model.features[-1]`; selected cases `6`; montage `reports/figures/stage6_gradcam.png`.

| case | image id | true | predicted | confidence | border high fraction | center high fraction |
| --- | --- | --- | --- | ---: | ---: | ---: |
| correct_MEL | ISIC_0024482 | MEL | MEL | 0.9171 | 0.000 | 0.971 |
| MEL_miss | ISIC_0024554 | MEL | AKIEC | 0.8453 | 0.000 | 0.785 |
| correct_NV | ISIC_0024314 | NV | NV | 0.5870 | 0.000 | 1.000 |
| NV_to_MEL | ISIC_0024439 | NV | MEL | 0.4151 | 0.000 | 1.000 |
| correct_VASC | ISIC_0024662 | VASC | VASC | 0.9925 | 0.000 | 0.748 |
| correct_DF | ISIC_0024318 | DF | DF | 0.9998 | 0.000 | 1.000 |

The automated diagnostic defines `border_high_fraction` as the share of above-threshold saliency pixels in the outer image border and `center_high_fraction` as the share in the central half. No automated ruler or ink-mark detector was used.

Visual review: performed by the author. Observations: the Grad-CAM montage highlights the lesion region for most correctly classified samples, with less consistent focus on low-confidence cases.

## 8. Calibration, latency, and size

MEASURED from `reports/stage6_results.json`: expected calibration error with equal-width bins `0.042129301873060736`; reliability diagram `reports/figures/stage6_reliability.png`; non-empty reliability bins `12`.

MEASURED CPU latency from `reports/stage6_results.json`: images `200`; batch size `1`; mean ms `17.955872500010628`; median ms `17.367750000175874`; p95 ms `23.90133999952013`; processor `Intel64 Family 6 Model 186 Stepping 2, GenuineIntel`; logical CPUs `12`.

MEASURED model size from `reports/stage4_results.json` and `reports/stage4_transfer_learning.md`: parameters `4016515`; size MB `15.321788787841797` (`15.32 MB` in saved report).

## 9. Integrity disclosure

MEASURED disclosure copied from `reports/stage6_results.json`: "The test model pass was executed twice because the first attempt failed during JSON serialization after all test predictions and metrics were computed in memory; no test number was printed and no usable report/results file was written. The corrected rerun was explicitly authorized. The model, preprocessing, and argmax/no-TTA/no-threshold decision rule were unchanged, and nothing was tuned."

The saved integrity flags are `model_unchanged: true`, `preprocessing_unchanged: true`, `decision_rule_unchanged: true`, and `tuned_after_test: false`.

## 10. Limitations

- Dataset scope: two source institutions.
- Population: mostly lighter skin tones.
- Validation: no external validation on a separate clinical dataset or institution.
- Acquisition: dermoscopy only.
- Dataset balance: class imbalance, with NV dominating.
- Small classes: DF and VASC support is small, so their metrics are noisy.
- App rule: the documented low-confidence value `0.50` was a simple default chosen before app use; it was not validated or optimized. This value is DOCUMENTED, not MEASURED.
- Test integrity: the double test pass occurred because of the serialization bug described in the saved disclosure; no tuning followed.
- Grad-CAM is qualitative and cannot prove absence of shortcut learning.
- A single split provides a finite-sample estimate, not external robustness.

## 11. Future work

All items below are NOT done and NOT test-evaluated.

- Threshold tuning for MEL on validation data.
- EfficientNet-B3 or an ensemble on the GPU.
- External validation on an independent clinical dataset.

## 12. Review questions

1. What problem does this project address, and why is accuracy alone insufficient?
2. How was HAM10000 inspected and validated before modeling?
3. Why were splits grouped by lesion ID?
4. How was leakage prevention enforced across stages?
5. What preprocessing was used for EfficientNet-B0?
6. Why was the classifier head replaced?
7. What selection metric was used on validation data?
8. What did Baseline 0 show about class imbalance?
9. Why was SIFT BoVW used as a classical comparison?
10. Why was TTA not kept in the final model?
11. Why was no MEL threshold adopted for the final decision rule?
12. What do the bootstrap confidence intervals add to the point estimates?
13. Why is melanoma precision low in the final test results?
14. What did Grad-CAM and calibration contribute to the analysis?
15. What are the main limitations and what future work is NOT done?
