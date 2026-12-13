# Stage 2: leakage-safe dataset extraction and splits

Status: MEASURED. No model was trained and the test set was not used for any decision.

## Commands used

```powershell
python -m scripts.stage2_extract
python -m scripts.stage2_splits
python -m pytest -q
```

## Extraction and preservation

- Source archive: `dataverse_files.zip` (kept unchanged; SHA-256 `57ba7419299dbcd3e60cb08edeb5a83b7e150ad61a7df682eba3ff31c1167d30`).
- Images extracted to `data/raw/images`: 10,015 written, 0 reused, 10,015 verified as readable 600x450 JPEGs.
- Metadata copied to `data/raw/HAM10000_metadata.csv` (SHA-256 `de17ec44cb25ea9c3f6378ba18d69224c740afd62e86ec2edc6a894d6aa663d3`); source inside the archive was preserved.
- Any pre-existing file with different content would cause a hard error instead of being overwritten.
- Manifest with SHA-256 per image: `data/raw/images/../image_manifest.csv` (SHA-256 `b506d8b9211b147f418e3756336b188dda594f560e864e7360883762f781658b`).
- No extra JPG files were found in the image directory.

## Split strategy

- Seed: `42` (also saved in `data/splits/seed.txt` and `data/splits/split_config.yaml`).
- Two-stage `StratifiedGroupKFold`: outer `7` folds provide the test lesion group; inner `5` folds on the remaining lesions provide validation; the rest is train.
- Fold indices: test `0`, validation `0`.
- Grouping is by `lesion_id`, and stratification uses the lesion's mapped label. Every lesion had one consistent label.
- Augmentation is not applied at this stage; it will be applied to training images only in later stages.
- Same-seed reproducibility: PASS (identical image-to-split assignments on rerun).

## Measured split sizes

| split | images | proportion | lesions |
| --- | --- | --- | --- |
| train | 6852 | 68.42% | 5120 |
| validation | 1710 | 17.07% | 1282 |
| test | 1453 | 14.51% | 1068 |

Target was about 70%/15%/15% by image count. Exact targets are not possible because whole lesion groups must stay together.

## Class counts by split

| class | train | validation | test |
| --- | --- | --- | --- |
| MEL | 770 | 187 | 156 |
| NV | 4574 | 1148 | 983 |
| BCC | 359 | 89 | 66 |
| AKIEC | 225 | 58 | 44 |
| BKL | 753 | 183 | 163 |
| DF | 77 | 20 | 18 |
| VASC | 94 | 25 | 23 |

Overall class distribution:

| class | all_images | overall_share |
| --- | --- | --- |
| MEL | 1113 | 11.11% |
| NV | 6705 | 66.95% |
| BCC | 514 | 5.13% |
| AKIEC | 327 | 3.27% |
| BKL | 1099 | 10.97% |
| DF | 115 | 1.15% |
| VASC | 142 | 1.42% |

Within-split class percentages:

| class | train | validation | test |
| --- | --- | --- | --- |
| MEL | 11.24% | 10.94% | 10.74% |
| NV | 66.75% | 67.13% | 67.65% |
| BCC | 5.24% | 5.20% | 4.54% |
| AKIEC | 3.28% | 3.39% | 3.03% |
| BKL | 10.99% | 10.70% | 11.22% |
| DF | 1.12% | 1.17% | 1.24% |
| VASC | 1.37% | 1.46% | 1.58% |

## Integrity checks

- Lesion IDs assigned to more than one split: 0 (expected 0).
- Class/split combinations with zero images: none.
- Every image appears exactly once in `data/splits/all_splits.csv`.
- Label mapping checked against `configs/config.yaml`; no unmapped `dx` values.
- Exact byte-identical image pairs: 2; pairs spanning different lesion_ids: 0. The identical pairs share a lesion_id and therefore stay in one split.

## Class-distribution limitations

- DF and VASC are very small classes; their validation/test support is limited, so per-class metrics will have wide uncertainty.
- NV remains roughly two thirds of every split; accuracy will continue to be a poor headline metric.
- Lesion groups vary from 1 to 6 images, so exact 70/15/15 proportions cannot be achieved without splitting a lesion.
- The two source institutions have different class mixes; this split mixes them rather than testing generalization across institutions.

## Files saved

- `data/splits/train.csv`, `data/splits/validation.csv`, `data/splits/test.csv`, `data/splits/all_splits.csv`
- `data/splits/seed.txt`, `data/splits/split_config.yaml`
- `reports/stage2_splits.md`, `docs/experiment_log.md`

## Automated checks

MEASURED (`python -m pytest -q`): `11 passed, 1 warning in 89.83s (0:01:29)`. The warning comes from the anyio pytest plugin (`CallSpec2` deprecation) and did not affect any test result.

## Unresolved issues

- No model has been trained; validation and test performance are PLANNED, not measured.
- The test manifest exists but must remain unused until the final model is frozen.
- The anyio plugin warning remains until that third-party package is updated.

## Next stage

Stage 3 will train only baselines on `train.csv`, tune using `validation.csv`, and keep `test.csv` untouched.
