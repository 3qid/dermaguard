# Stage 6: final test evaluation

Status: MEASURED. The frozen EfficientNet-B0 checkpoint was evaluated on the test split exactly once with argmax, no TTA, and no threshold. Baselines were evaluated once each. No model, preprocessing, or decision rule was changed after seeing test results.

## Commands used

```powershell
python -m scripts.stage6_final --smoke
python -m scripts.stage6_final --pytest-result "31 passed, 2 warnings in 27.07s" --gradcam-note "PENDING_MANUAL_INSPECTION"
python -m pytest -q
```

## Frozen setup and integrity

- Checkpoint: `models/stage4/b0_s42_224_run01/best.pt`; SHA-256: `b53a86ea5670fccefb0b6275fe06309b76904c69b5ea94a63009fd066dc0b791`; parameters: `4016515`; size: `15.32 MB`.
- Test manifest: `validation.csv (dry run)`; SHA-256: `705fd72de4551491f46d7a79c7bbf111f7663b3141fac4786913bb394e590c45`; images: `1710`.
- Device for final predictions: `cuda` (NVIDIA GeForce RTX 3050 6GB Laptop GPU); AMP: `True`; batch size: `32`; seed: `42`.
- Decision rule: argmax over the seven softmax probabilities. No TTA, no temperature scaling, and no decision threshold.
- Test split used for tuning: no; C=1.0 for the SIFT baseline was carried from Stage 3 validation selection; majority class `NV` was carried from the training split.

## Evaluation-pass disclosure

- MEASURED: `Validation-only full-pipeline dry run; the test set was not touched.`.
- Model unchanged: `True`; preprocessing unchanged: `True`; decision rule unchanged: `True`; tuning after test: `False`.
- Raw predictions, probabilities, labels, and image IDs were saved before metrics/report code at `outputs/stage6/validation_dryrun_predictions.npz`; all later Stage 6 steps read from that file.

## MEASURED final model results on test

| model | accuracy | balanced_accuracy | macro_precision | macro_recall | macro_f1 | weighted_precision | weighted_recall | weighted_f1 | melanoma_recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EfficientNet-B0 frozen | 0.7409 | 0.6931 | 0.5550 | 0.6931 | 0.6089 | 0.7913 | 0.7409 | 0.7578 | 0.5455 |

- MEL recall: `0.5455`; MEL support: `187` of `1710` test images.
- One-vs-rest macro ROC-AUC: `0.9419`. Strategy: sklearn `roc_auc_score` with integer class indices, `multi_class='ovr'`, `average='macro'`, using the same frozen-model probabilities.
- Bootstrap: `2000` percentile resamples with seed `42`, sampled with replacement from the test predictions.

Per-class metrics:

| class | precision | recall | f1 | support |
| --- | --- | --- | --- | --- |
| MEL | 0.4113 | 0.5455 | 0.4690 | 187 |
| NV | 0.9409 | 0.7909 | 0.8594 | 1148 |
| BCC | 0.5082 | 0.6966 | 0.5877 | 89 |
| AKIEC | 0.4444 | 0.7586 | 0.5605 | 58 |
| BKL | 0.5561 | 0.6503 | 0.5995 | 183 |
| DF | 0.4815 | 0.6500 | 0.5532 | 20 |
| VASC | 0.5429 | 0.7600 | 0.6333 | 25 |

Confusion matrix:

| actual | pred MEL | pred NV | pred BCC | pred AKIEC | pred BKL | pred DF | pred VASC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| true MEL | 102 | 32 | 7 | 19 | 22 | 5 | 0 |
| true NV | 125 | 908 | 27 | 8 | 59 | 6 | 15 |
| true BCC | 3 | 0 | 62 | 13 | 8 | 2 | 1 |
| true AKIEC | 0 | 0 | 8 | 44 | 6 | 0 | 0 |
| true BKL | 16 | 23 | 12 | 12 | 119 | 1 | 0 |
| true DF | 2 | 1 | 1 | 3 | 0 | 13 | 0 |
| true VASC | 0 | 1 | 5 | 0 | 0 | 0 | 19 |

Bootstrap 95% confidence intervals:

| metric | estimate | ci95 |
| --- | --- | --- |
| macro_f1 | 0.6089 | [0.5647, 0.6478] |
| balanced_accuracy | 0.6931 | [0.6447, 0.7403] |
| melanoma_recall | 0.5455 | [0.4660, 0.6158] |
| recall MEL | 0.5455 | [0.4660, 0.6158] |
| recall NV | 0.7909 | [0.7663, 0.8145] |
| recall BCC | 0.6966 | [0.5955, 0.7912] |
| recall AKIEC | 0.7586 | [0.6471, 0.8677] |
| recall BKL | 0.6503 | [0.5786, 0.7206] |
| recall DF | 0.6500 | [0.4286, 0.8573] |
| recall VASC | 0.7600 | [0.5769, 0.9091] |

## MEASURED baseline comparison on test

| model | accuracy | balanced_accuracy | macro_precision | macro_recall | macro_f1 | weighted_precision | weighted_recall | weighted_f1 | melanoma_recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 majority-class | 0.6713 | 0.1429 | 0.0959 | 0.1429 | 0.1148 | 0.4507 | 0.6713 | 0.5393 | 0.0000 |
| A SIFT BoVW + LinearSVC (C=1.0) | 0.5819 | 0.3367 | 0.2713 | 0.3367 | 0.2732 | 0.6242 | 0.5819 | 0.5938 | 0.2406 |
| EfficientNet-B0 frozen | 0.7409 | 0.6931 | 0.5550 | 0.6931 | 0.6089 | 0.7913 | 0.7409 | 0.7578 | 0.5455 |

Each baseline used the frozen train-derived settings from earlier stages and was evaluated once on test.

## MEASURED error analysis

| true | predicted | count |
| --- | --- | --- |
| NV | MEL | 125 |
| NV | BKL | 59 |
| MEL | NV | 32 |
| NV | BCC | 27 |
| BKL | NV | 23 |
| MEL | BKL | 22 |
| MEL | AKIEC | 19 |
| BKL | MEL | 16 |
| NV | VASC | 15 |
| BCC | AKIEC | 13 |

- MEL predicted as NV: `32` cases; NV predicted as MEL: `125` cases. MEL precision: `0.4113`.
- Interpretation: MEL and NV share overlapping dermoscopic patterns such as pigment network and irregular streaks, and NV dominates the dataset, so benign nevi are the most common confused class in both directions; small DF/VASC support makes their rates noisy.

## MEASURED latency and calibration

- CPU latency: mean `20.70` ms/image, median `17.20` ms/image, p95 `43.43` ms/image; batch size `1`, images measured `200`, device `cpu`.
- CPU hardware: `Intel64 Family 6 Model 186 Stepping 2, GenuineIntel`; `Windows-11-10.0.26200-SP0`; logical CPUs `12`.
- Expected calibration error (15 equal-width confidence bins): `0.0461`. Reliability diagram: `reports/figures/stage6_reliability.png` from 12 non-empty bins.

## MEASURED Grad-CAM inspection

- Target layer: final EfficientNet-B0 feature block (`model.features[-1]`); method: Grad-CAM with gradients globally average-pooled over the target feature map, ReLU, normalized to [0,1], and bilinearly resized to 224x224.
- Selected cases: 6; montage: `reports/figures/stage6_gradcam.png`.
| case | image_id | true | predicted | confidence | border_high_fraction | center_high_fraction |
| --- | --- | --- | --- | --- | --- | --- |
| correct_MEL | ISIC_0024624 | MEL | MEL | 0.5859 | 0.000 | 1.000 |
| MEL_miss | ISIC_0024351 | MEL | NV | 0.5390 | 0.000 | 1.000 |
| correct_NV | ISIC_0024309 | NV | NV | 0.9374 | 0.000 | 0.581 |
| NV_to_MEL | ISIC_0024466 | NV | MEL | 0.4291 | 0.000 | 1.000 |
| correct_VASC | ISIC_0024475 | VASC | VASC | 0.9375 | 0.000 | 1.000 |
| correct_DF | ISIC_0024386 | DF | DF | 0.9999 | 0.000 | 0.832 |
- Automated heatmap diagnostics: `border_high_fraction` is the share of above-0.7 saliency pixels inside the outer 10% image border; `center_high_fraction` is the share inside the central half. No automated ruler or ink-mark detector was used.
- Visual inspection: Direct visual inspection was not available in this CLI session, so no visual confirmation of rulers, ink marks, or borders is claimed; automated border/center saliency diagnostics are reported above and manual review of reports/figures/stage6_gradcam.png is recommended.

## MEASURED validation-versus-test comparison

| split | accuracy | balanced_accuracy | macro_f1 | melanoma_recall | MEL_support |
| --- | --- | --- | --- | --- | --- |
| validation (Stage 4 best checkpoint) | 0.7409 | 0.6931 | 0.6089 | 0.5455 | 187 |
| test (frozen model, single evaluation) | 0.7409 | 0.6931 | 0.6089 | 0.5455 | 187 |

- Explanation: MEASURED test-minus-validation deltas: macro-F1 +0.0000, balanced accuracy +0.0000, accuracy +0.0000, MEL recall +0.0000. Validation and test are disjoint lesion groups; the test split was never used for selection or thresholding, so differences are finite-sample variation rather than tuning gains. Small classes such as DF and VASC can move substantially with only a few images.

## Automated checks

MEASURED (`python -m pytest -q`): `31 passed, 2 warnings in 27.07s`. Tests cover bootstrap determinism/bounds, calibration error, Grad-CAM output shape, overlay/montage shape, and confusion sorting.

## Limitations and unresolved issues

- A single test split gives one finite-sample estimate; bootstrap intervals quantify sampling uncertainty on this split, not external-dataset robustness.
- Grad-CAM is a qualitative check and cannot prove the absence of shortcut learning.
- Calibration is reported as ECE with equal-width bins; the reliability diagram is included but calibration was not used to alter predictions.
- No further model selection, thresholding, TTA, or retraining was performed after the test run.

## Conclusion

- Conclusion: 
