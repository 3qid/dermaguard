# Stage 5: Deterministic test-time augmentation on EfficientNet-B0

Status: MEASURED. Stage 5 performed validation-only evaluation of the saved Stage 4 checkpoint. No retraining was done and no test images were loaded by this stage.

## Commands used

```powershell
python -m scripts.stage5_tta --pytest-result "25 passed, 1 warning in 106.07s (0:01:46)"
python -m pytest -q
```

## Experiment setup

- Checkpoint: `models/stage4/b0_s42_224_run01/best.pt`; SHA-256: `b53a86ea5670fccefb0b6275fe06309b76904c69b5ea94a63009fd066dc0b791`.
- Validation manifest: `data/splits/validation.csv`; SHA-256: `705fd72de4551491f46d7a79c7bbf111f7663b3141fac4786913bb394e590c45`; images: `1710`; MEL support: `187`.
- Device: `cuda` (NVIDIA GeForce RTX 3050 6GB Laptop GPU); AMP: `True`; batch size: `32`; workers: `0`; seed: `42`.
- Total inference time for single-view plus five-view passes: `67.89s`. No optimizer or training loop was run.
- TTA views, applied after resizing to 224x224 and before tensor conversion/ImageNet normalization:
  1. `original`: unchanged resized image.
  2. `horizontal_flip`: horizontal mirror.
  3. `vertical_flip`: vertical mirror.
  4. `rotate_plus_10`: bilinear rotation by +10 degrees, `expand=False`, gray fill `[127, 127, 127]`.
  5. `rotate_minus_10`: bilinear rotation by -10 degrees, `expand=False`, gray fill `[127, 127, 127]`.
- Averaging rule: softmax probabilities from the five views are averaged with equal weight `1/5`, then the final label is the argmax of the averaged probability vector. No color jitter, random sampling, temperature scaling, or test-time threshold was applied by default.
- Decision rule fixed in code before evaluation: keep TTA only if macro-F1 improves by at least `0.01` OR melanoma recall improves by at least `0.02`, while neither metric falls by more than `0.01`. Threshold adoption requires melanoma recall to improve by at least `0.05` over TTA argmax, MEL precision to drop no more than `0.02`, and macro-F1 to drop no more than `0.01`.
- Single-view sanity check: the reloaded checkpoint reproduced Stage 4 macro-F1 and melanoma recall with maximum absolute difference `0.00e+00` on the four checked metrics.

## MEASURED validation comparison

| model | accuracy | balanced_accuracy | macro_f1 | melanoma_recall |
| --- | --- | --- | --- | --- |
| single-view EfficientNet-B0 | 0.7409 | 0.6931 | 0.6089 | 0.5455 |
| 5-view TTA with argmax | 0.7591 | 0.7040 | 0.6184 | 0.4866 |
| single-view EfficientNet-B0 (selected) | 0.7409 | 0.6931 | 0.6089 | 0.5455 |

- TTA macro-F1 change: `+0.0095`; TTA melanoma recall change: `-0.0588`.
- TTA kept: `False`. Selected model: `single-view EfficientNet-B0`.

## MEASURED per-class recall on validation

| class | support | single_view_recall | tta_recall | delta |
| --- | --- | --- | --- | --- |
| MEL | 187 | 0.5455 | 0.4866 | -0.0588 |
| NV | 1148 | 0.7909 | 0.8284 | +0.0375 |
| BCC | 89 | 0.6966 | 0.6966 | +0.0000 |
| AKIEC | 58 | 0.7586 | 0.7931 | +0.0345 |
| BKL | 183 | 0.6503 | 0.6230 | -0.0273 |
| DF | 20 | 0.6500 | 0.7000 | +0.0500 |
| VASC | 25 | 0.7600 | 0.8000 | +0.0400 |

## MEASURED MEL threshold trade-off on validation

These thresholds were evaluated only on validation, using TTA probabilities. Rule: predict MEL when `P(MEL) >= threshold`; otherwise predict argmax among the other six classes. This table is diagnostic unless a row satisfies the adoption rule above.

| threshold | accuracy | macro_f1 | melanoma_precision | melanoma_recall |
| --- | --- | --- | --- | --- |
| 0.05 | 0.5819 | 0.5859 | 0.2261 | 0.9358 |
| 0.10 | 0.6404 | 0.6045 | 0.2640 | 0.8556 |
| 0.15 | 0.6807 | 0.6186 | 0.3028 | 0.7968 |
| 0.20 | 0.7035 | 0.6208 | 0.3317 | 0.7380 |
| 0.25 | 0.7228 | 0.6215 | 0.3678 | 0.6845 |
| 0.30 | 0.7374 | 0.6147 | 0.4154 | 0.6043 |
| 0.40 | 0.7544 | 0.6113 | 0.5082 | 0.4973 |
| 0.50 | 0.7620 | 0.6052 | 0.6000 | 0.3690 |

- Chosen threshold: none; the experiment did not justify changing the default argmax rule.

## Automated checks

MEASURED (`python -m pytest -q`): `25 passed, 1 warning in 106.07s (0:01:46)`. Tests cover TTA output shape, probability normalization, deterministic predictions, and the MEL threshold rule.

## Limitations and unresolved issues

- TTA multiplies inference cost by about five; it does not retrain or change model weights.
- DF and VASC validation support is small, so their recall changes are noisy.
- Validation-only threshold search can overfit; no threshold was adopted unless the stated rule was met.
- The test split remains untouched and will be evaluated exactly once only after the final model is chosen.
- Bootstrap confidence intervals, Grad-CAM, latency, and optional calibration are PLANNED for Stage 6.

## Next stage

Stage 6 will perform the single final test evaluation only after the final model and decision rule are frozen.
