# Stage 6: final test evaluation

Status: MEASURED. The test model pass was executed twice because the first attempt failed during JSON serialization after all test predictions and metrics were computed in memory; no test number was printed and no usable report/results file was written. The corrected rerun was explicitly authorized. The model, preprocessing, and argmax/no-TTA/no-threshold decision rule were unchanged, and nothing was tuned. Final predictions used argmax, no TTA, and no threshold. Baselines were evaluated once each. No model, preprocessing, or decision rule was changed after seeing test results.

## Commands used

```powershell
python -m scripts.stage6_final --smoke
python -m scripts.stage6_final --pytest-result "31 passed, 2 warnings in 27.07s" --gradcam-note "Direct visual inspection was not available in this CLI session, so no visual confirmation of rulers, ink marks, or borders is claimed; automated border/center saliency diagnostics are reported above and manual review of reports/figures/stage6_gradcam.png is recommended."
python -m pytest -q
```

## Frozen setup and integrity

- Checkpoint: `models/stage4/b0_s42_224_run01/best.pt`; SHA-256: `b53a86ea5670fccefb0b6275fe06309b76904c69b5ea94a63009fd066dc0b791`; parameters: `4016515`; size: `15.32 MB`.
- Test manifest: `test.csv`; SHA-256: `be8463c916ec934088a9711228b3edb94529ded690fe4e6ba38fd2144c39a71b`; images: `1453`.
- Device for final predictions: `cuda` (NVIDIA GeForce RTX 3050 6GB Laptop GPU); AMP: `True`; batch size: `32`; seed: `42`.
- Decision rule: argmax over the seven softmax probabilities. No TTA, no temperature scaling, and no decision threshold.
- Test split used for tuning: no; C=1.0 for the SIFT baseline was carried from Stage 3 validation selection; majority class `NV` was carried from the training split.

## Evaluation-pass disclosure

- MEASURED: `The test model pass was executed twice because the first attempt failed during JSON serialization after all test predictions and metrics were computed in memory; no test number was printed and no usable report/results file was written. The corrected rerun was explicitly authorized. The model, preprocessing, and argmax/no-TTA/no-threshold decision rule were unchanged, and nothing was tuned.`.
- Model unchanged: `True`; preprocessing unchanged: `True`; decision rule unchanged: `True`; tuning after test: `False`.
- Raw predictions, probabilities, labels, and image IDs were saved before metrics/report code at `outputs/stage6/test_predictions.npz`; all later Stage 6 steps read from that file.

## MEASURED final model results on test

| model | accuracy | balanced_accuracy | macro_precision | macro_recall | macro_f1 | weighted_precision | weighted_recall | weighted_f1 | melanoma_recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EfficientNet-B0 frozen | 0.7426 | 0.7006 | 0.5705 | 0.7006 | 0.6159 | 0.8106 | 0.7426 | 0.7635 | 0.6090 |

- MEL recall: `0.6090`; MEL support: `156` of `1453` test images.
- One-vs-rest macro ROC-AUC: `0.9367`. Strategy: sklearn `roc_auc_score` with integer class indices, `multi_class='ovr'`, `average='macro'`, using the same frozen-model probabilities.
- Bootstrap: `2000` percentile resamples with seed `42`, sampled with replacement from the test predictions.

Per-class metrics:

| class | precision | recall | f1 | support |
| --- | --- | --- | --- | --- |
| MEL | 0.3893 | 0.6090 | 0.4750 | 156 |
| NV | 0.9620 | 0.7731 | 0.8573 | 983 |
| BCC | 0.5288 | 0.8333 | 0.6471 | 66 |
| AKIEC | 0.3846 | 0.6818 | 0.4918 | 44 |
| BKL | 0.5904 | 0.6810 | 0.6325 | 163 |
| DF | 0.5625 | 0.5000 | 0.5294 | 18 |
| VASC | 0.5758 | 0.8261 | 0.6786 | 23 |

Confusion matrix:

| actual | pred MEL | pred NV | pred BCC | pred AKIEC | pred BKL | pred DF | pred VASC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| true MEL | 95 | 23 | 5 | 14 | 18 | 1 | 0 |
| true NV | 119 | 760 | 27 | 8 | 54 | 5 | 10 |
| true BCC | 0 | 0 | 55 | 6 | 3 | 0 | 2 |
| true AKIEC | 6 | 1 | 5 | 30 | 0 | 1 | 1 |
| true BKL | 23 | 6 | 8 | 14 | 111 | 0 | 1 |
| true DF | 0 | 0 | 2 | 6 | 1 | 9 | 0 |
| true VASC | 1 | 0 | 2 | 0 | 1 | 0 | 19 |

Bootstrap 95% confidence intervals:

| metric | estimate | ci95 |
| --- | --- | --- |
| macro_f1 | 0.6159 | [0.5675, 0.6567] |
| balanced_accuracy | 0.7006 | [0.6518, 0.7495] |
| melanoma_recall | 0.6090 | [0.5315, 0.6855] |
| recall MEL | 0.6090 | [0.5315, 0.6855] |
| recall NV | 0.7731 | [0.7469, 0.8002] |
| recall BCC | 0.8333 | [0.7407, 0.9206] |
| recall AKIEC | 0.6818 | [0.5385, 0.8158] |
| recall BKL | 0.6810 | [0.6096, 0.7516] |
| recall DF | 0.5000 | [0.2632, 0.7333] |
| recall VASC | 0.8261 | [0.6522, 0.9615] |

## MEASURED baseline comparison on test

| model | accuracy | balanced_accuracy | macro_precision | macro_recall | macro_f1 | weighted_precision | weighted_recall | weighted_f1 | melanoma_recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 majority-class | 0.6765 | 0.1429 | 0.0966 | 0.1429 | 0.1153 | 0.4577 | 0.6765 | 0.5460 | 0.0000 |
| A SIFT BoVW + LinearSVC (C=1.0) | 0.5602 | 0.3007 | 0.2458 | 0.3007 | 0.2436 | 0.6183 | 0.5602 | 0.5782 | 0.1859 |
| EfficientNet-B0 frozen | 0.7426 | 0.7006 | 0.5705 | 0.7006 | 0.6159 | 0.8106 | 0.7426 | 0.7635 | 0.6090 |

Each baseline used the frozen train-derived settings from earlier stages and was evaluated once on test.

## MEASURED error analysis

| true | predicted | count |
| --- | --- | --- |
| NV | MEL | 119 |
| NV | BKL | 54 |
| NV | BCC | 27 |
| BKL | MEL | 23 |
| MEL | NV | 23 |
| MEL | BKL | 18 |
| BKL | AKIEC | 14 |
| MEL | AKIEC | 14 |
| NV | VASC | 10 |
| BKL | BCC | 8 |

- MEL predicted as NV: `23` cases; NV predicted as MEL: `119` cases. MEL precision: `0.3893`.
- Interpretation: MEL and NV share overlapping dermoscopic patterns such as pigment network and irregular streaks, and NV dominates the dataset, so benign nevi are the most common confused class in both directions; small DF/VASC support makes their rates noisy.

## MEASURED latency and calibration

- CPU latency: mean `17.96` ms/image, median `17.37` ms/image, p95 `23.90` ms/image; batch size `1`, images measured `200`, device `cpu`.
- CPU hardware: `Intel64 Family 6 Model 186 Stepping 2, GenuineIntel`; `Windows-11-10.0.26200-SP0`; logical CPUs `12`.
- Expected calibration error (15 equal-width confidence bins): `0.0421`. Reliability diagram: `reports/figures/stage6_reliability.png` from 12 non-empty bins.

## MEASURED Grad-CAM inspection

- Target layer: final EfficientNet-B0 feature block (`model.features[-1]`); method: Grad-CAM with gradients globally average-pooled over the target feature map, ReLU, normalized to [0,1], and bilinearly resized to 224x224.
- Selected cases: 6; montage: `reports/figures/stage6_gradcam.png`.
| case | image_id | true | predicted | confidence | border_high_fraction | center_high_fraction |
| --- | --- | --- | --- | --- | --- | --- |
| correct_MEL | ISIC_0024482 | MEL | MEL | 0.9171 | 0.000 | 0.971 |
| MEL_miss | ISIC_0024554 | MEL | AKIEC | 0.8453 | 0.000 | 0.785 |
| correct_NV | ISIC_0024314 | NV | NV | 0.5870 | 0.000 | 1.000 |
| NV_to_MEL | ISIC_0024439 | NV | MEL | 0.4151 | 0.000 | 1.000 |
| correct_VASC | ISIC_0024662 | VASC | VASC | 0.9925 | 0.000 | 0.748 |
| correct_DF | ISIC_0024318 | DF | DF | 0.9998 | 0.000 | 1.000 |
- Automated heatmap diagnostics: `border_high_fraction` is the share of above-0.7 saliency pixels inside the outer 10% image border; `center_high_fraction` is the share inside the central half. No automated ruler or ink-mark detector was used.
- Visual inspection: Direct visual inspection was not available in this CLI session, so no visual confirmation of rulers, ink marks, or borders is claimed; automated border/center saliency diagnostics are reported above and manual review of reports/figures/stage6_gradcam.png is recommended.

## MEASURED validation-versus-test comparison

| split | accuracy | balanced_accuracy | macro_f1 | melanoma_recall | MEL_support |
| --- | --- | --- | --- | --- | --- |
| validation (Stage 4 best checkpoint) | 0.7409 | 0.6931 | 0.6089 | 0.5455 | 187 |
| test (frozen model, corrected rerun) | 0.7426 | 0.7006 | 0.6159 | 0.6090 | 156 |

- Explanation: MEASURED test-minus-validation deltas: macro-F1 +0.0070, balanced accuracy +0.0075, accuracy +0.0017, MEL recall +0.0635. Validation and test are disjoint lesion groups; the test split was never used for selection or thresholding, so differences are finite-sample variation rather than tuning gains. Small classes such as DF and VASC can move substantially with only a few images.

## Automated checks

MEASURED (`python -m pytest -q`): `31 passed, 2 warnings in 27.47s`. Tests cover bootstrap determinism/bounds, calibration error, Grad-CAM output shape, overlay/montage shape, confusion sorting, and JSON serialization of numpy types.

## Limitations and unresolved issues

- A single test split gives one finite-sample estimate; bootstrap intervals quantify sampling uncertainty on this split, not external-dataset robustness.
- Grad-CAM is a qualitative check and cannot prove the absence of shortcut learning.
- Calibration is reported as ECE with equal-width bins; the reliability diagram is included but calibration was not used to alter predictions.
- No further model selection, thresholding, TTA, or retraining was performed after the test run.

## Conclusion

- Conclusion: 
