# Stage 3: baseline models

Status: MEASURED. Only `data/splits/train.csv` and `data/splits/validation.csv` were loaded. The test manifest was not loaded by this stage.

## Commands used

```powershell
python -m scripts.stage3_baselines
python -m pytest -q
```

## Data used

- Training images: 6852; validation images: 1710.
- Majority training class: `NV`.
- No augmentation was applied in this stage.

## Baseline 0: majority-class predictor

It always predicts `NV`. Accuracy is high only because `NV` dominates; balanced accuracy, macro-F1 and melanoma recall expose the failure.

| model | accuracy | balanced_accuracy | macro_precision | macro_recall | macro_f1 | weighted_precision | weighted_recall | weighted_f1 | melanoma_recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 majority-class | 0.6713 | 0.1429 | 0.0959 | 0.1429 | 0.1148 | 0.4507 | 0.6713 | 0.5393 | 0.0000 |

## Baseline A: SIFT bag-of-visual-words

- Feature extractor: OpenCV `cv2.SIFT_create` (available: True); grayscale images resized so the longest side is `256` px.
- Measured resized dimensions: 256x192.
- SIFT keypoint cap per image: `150`.
- SIFT extraction time: train 189.96s, validation 45.76s.
- Zero-keypoint images: train 107, validation 25; these produce an all-zero histogram.
- Training descriptors available: 207516; sampled for k-means: 110319 (limit 200000).
- Vocabulary size k: `200`. K-means fit on TRAINING descriptors only; fit time 17.20s from saved cache metadata.
- K-means settings: batch size 4096, max iterations 100, n_init 3, seed 42.
- Histograms are L1-normalized word counts with fixed length k.
- Cached artifacts (descriptors, codebook, histograms) live under `data/cache`; they are reused on rerun instead of being recomputed.
- Classifier: `LinearSVC` with `class_weight='balanced'`; C values tried on VALIDATION only: [0.01, 0.1, 1.0, 10.0].
- Selection rule: highest validation macro-F1, with melanoma recall then balanced accuracy as tie-breakers.

Hyperparameter search (all MEASURED on validation):

| C | accuracy | balanced_accuracy | macro_precision | macro_recall | macro_f1 | weighted_precision | weighted_recall | weighted_f1 | melanoma_recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.01 | 0.6608 | 0.1421 | 0.1033 | 0.1421 | 0.1165 | 0.4528 | 0.6608 | 0.5362 | 0.0000 |
| 0.1 | 0.6234 | 0.3015 | 0.3016 | 0.3015 | 0.2654 | 0.6220 | 0.6234 | 0.6033 | 0.1497 |
| 1.0 | 0.5819 | 0.3367 | 0.2713 | 0.3367 | 0.2732 | 0.6242 | 0.5819 | 0.5938 | 0.2406 |
| 10.0 | 0.5655 | 0.3292 | 0.2583 | 0.3292 | 0.2660 | 0.6187 | 0.5655 | 0.5840 | 0.2513 |

Selected C: `1.0`.

## Measured comparison on validation

| model | accuracy | balanced_accuracy | macro_precision | macro_recall | macro_f1 | weighted_precision | weighted_recall | weighted_f1 | melanoma_recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 majority-class | 0.6713 | 0.1429 | 0.0959 | 0.1429 | 0.1148 | 0.4507 | 0.6713 | 0.5393 | 0.0000 |
| A SIFT BoVW + LinearSVC (C=1.0) | 0.5819 | 0.3367 | 0.2713 | 0.3367 | 0.2732 | 0.6242 | 0.5819 | 0.5938 | 0.2406 |

Per-class metrics for the selected model:

| class | precision | recall | f1 | support |
| --- | --- | --- | --- | --- |
| MEL | 0.3879 | 0.2406 | 0.2970 | 187 |
| NV | 0.8121 | 0.7570 | 0.7836 | 1148 |
| BCC | 0.1838 | 0.2809 | 0.2222 | 89 |
| AKIEC | 0.1788 | 0.5517 | 0.2700 | 58 |
| BKL | 0.1750 | 0.0765 | 0.1065 | 183 |
| DF | 0.0649 | 0.2500 | 0.1031 | 20 |
| VASC | 0.0962 | 0.2000 | 0.1299 | 25 |

Confusion matrix for the selected model:

| actual | pred MEL | pred NV | pred BCC | pred AKIEC | pred BKL | pred DF | pred VASC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| true MEL | 45 | 75 | 13 | 27 | 20 | 2 | 5 |
| true NV | 50 | 869 | 59 | 49 | 35 | 52 | 34 |
| true BCC | 4 | 29 | 25 | 20 | 2 | 5 | 4 |
| true AKIEC | 0 | 7 | 9 | 32 | 9 | 1 | 0 |
| true BKL | 14 | 66 | 28 | 46 | 14 | 12 | 3 |
| true DF | 3 | 8 | 1 | 2 | 0 | 5 | 1 |
| true VASC | 0 | 16 | 1 | 3 | 0 | 0 | 5 |

## Automated checks

MEASURED (`python -m pytest -q`): `15 passed, 1 warning in 87.04s (0:01:27)`. The warning comes from the anyio pytest plugin (`CallSpec2` deprecation) and did not affect any test result.

## Limitations and unresolved issues

- SIFT BoVW discards spatial layout, so it may miss dermoscopic patterns that depend on lesion structure.
- Validation support is small for DF and VASC, so their per-class metrics are noisy.
- ROC-AUC and test-set metrics are not computed in this stage; they are PLANNED for Stage 6.
- No deep model has been trained yet; the best baseline here is not the final model.

## Next stage

Stage 4 will fine-tune EfficientNet-B0 using the same train/validation manifests and will continue to leave the test set untouched.
