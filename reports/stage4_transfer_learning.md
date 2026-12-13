# Stage 4: EfficientNet-B0 transfer learning

Status: MEASURED. Only train and validation manifests were loaded. The test set was not loaded, evaluated, or used for model selection.

## Commands used

```powershell
python -m scripts.stage4_train
python -m scripts.stage4_report
python -m pytest -q
```

## Run setup

- Run directory: `models/stage4/b0_s42_224_run01`; config: `models/stage4/b0_s42_224_run01/config.json`; history: `models/stage4/b0_s42_224_run01/history.json`; per-epoch log: `models/stage4/b0_s42_224_run01/train_log.jsonl`.
- Device: `cuda` (NVIDIA GeForce RTX 3050 6GB Laptop GPU); AMP: `True`; batch size: `32`; workers: `0`; seed: `42`.
- Image size: `224x224`; architecture: EfficientNet-B0 with a 7-class head.
- ImageNet weights: `https://download.pytorch.org/models/efficientnet_b0_rwightman-7f5810bc.pth`; cached before run: `False`; available after run: `True`. This was a pretrained model download, not a dataset download.
- Training time: `1356.39s`; completed epochs: `10`; peak GPU memory (`torch.cuda.max_memory_allocated`): `0.273 GB`; model size: `15.32 MB`; parameters: `4016515`.
- Preprocessing: resize to 224x224, tensor conversion, ImageNet mean/std normalization, identically for train and validation.
- Training-only augmentation: horizontal flip p=0.5, vertical flip p=0.5, rotation ±10 degrees with gray fill, mild color jitter (brightness/contrast/saturation 0.1, hue 0.02). No test-time augmentation.
- Class imbalance: CrossEntropyLoss with inverse-frequency weights from the training split only (`balanced_inverse_frequency`).
- Phase 1: frozen ImageNet feature extractor, classifier head trained with AdamW lr=0.001.
- Phase 2: unfrozen last `3` feature blocks with lower lr=0.0001; CosineAnnealingLR scheduler; early stopping patience `3`.
- Best checkpoint selected on validation macro-F1, with melanoma recall then balanced accuracy as tie-breakers (`validation_macro_f1`).
- Best epoch: `10` in phase `last_blocks_finetune`; checkpoint: `models/stage4/b0_s42_224_run01/best.pt`.

Class weights computed from training counts:

| class | train_images | weight |
| --- | --- | --- |
| MEL | 770 | 1.2712 |
| NV | 4574 | 0.2140 |
| BCC | 359 | 2.7266 |
| AKIEC | 225 | 4.3505 |
| BKL | 753 | 1.2999 |
| DF | 77 | 12.7124 |
| VASC | 94 | 10.4134 |

## MEASURED validation metrics for the best checkpoint

| model | accuracy | balanced_accuracy | macro_precision | macro_recall | macro_f1 | weighted_precision | weighted_recall | weighted_f1 | melanoma_recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EfficientNet-B0 best | 0.7409 | 0.6931 | 0.5550 | 0.6931 | 0.6089 | 0.7913 | 0.7409 | 0.7578 | 0.5455 |

Reloaded checkpoint check: macro-F1 `0.6089`; agrees with saved best metrics: `True`.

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

## MEASURED comparison on the same validation split

| model | accuracy | balanced_accuracy | macro_f1 | melanoma_recall |
| --- | --- | --- | --- | --- |
| 0 majority-class | 0.6713 | 0.1429 | 0.1148 | 0.0000 |
| 0 majority-class | 0.6713 | 0.1429 | 0.1148 | 0.0000 |
| A SIFT BoVW + LinearSVC (C=1.0) | 0.5819 | 0.3367 | 0.2732 | 0.2406 |
| EfficientNet-B0 best checkpoint | 0.7409 | 0.6931 | 0.6089 | 0.5455 |

Baseline rows are read from `reports/stage3_baselines.md`; the EfficientNet-B0 row is this run's best checkpoint. No test metrics are shown.

## Automated checks

MEASURED (`python -m pytest -q`): `21 passed, 1 warning in 25.59s`. The warning comes from the anyio pytest plugin (`CallSpec2` deprecation) and did not affect any test result.

## Limitations and unresolved issues

- This run completed 10 epochs as configured; it is a measured experiment, not a promise of a final test score.
- The test split remains untouched and will be evaluated exactly once only after the final model is chosen.
- One-vs-rest macro ROC-AUC, bootstrap confidence intervals, Grad-CAM, calibration, and latency are PLANNED for Stage 6.
- EfficientNet-B3, ensembles, and TTA are PLANNED for Stage 5 and will only be kept if validation improves.
- DF and VASC validation support is small, so their per-class metrics are noisy.

## Next stage

Stage 5 will try one justified improvement and compare it on validation only.
