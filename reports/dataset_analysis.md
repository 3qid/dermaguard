# HAM10000 dataset analysis

Status: MEASURED. Every number below was computed from the local archive; no metric is estimated or copied from a paper.

## Scope and inputs

- Archive: `dataverse_files.zip` (`HAM10000_metadata`, `HAM10000_images_part_1.zip`, `HAM10000_images_part_2.zip`).
- The archive also contains ISIC2018 files; they are not used in this project.
- No dataset was downloaded. Images were read from the local ZIPs inside a temporary directory; nothing in the workspace was overwritten.
- Configured seed: `42` (no randomness was used in this inspection).

## Integrity checks

| check | value | expected |
| --- | --- | --- |
| Metadata rows | 10015 | 10015 |
| Images inside HAM10000 ZIP parts | 10015 | 10015 |
| Metadata image_ids missing from ZIPs | 0 | 0 |
| ZIP images not listed in metadata | 0 | 0 |
| Duplicate image_id rows in metadata | 0 | 0 |
| Duplicate filenames across image ZIP parts | 0 | 0 |
| Rows with missing or unmapped label | 0 | 0 |
| Unmapped dx values | none | none |
| Images failing JPEG verification | 0 | 0 |
| Images with readable dimensions | 10015 | 10015 |

## Class counts

| class | images | percent |
| --- | --- | --- |
| MEL | 1113 | 11.11 |
| NV | 6705 | 66.95 |
| BCC | 514 | 5.13 |
| AKIEC | 327 | 3.27 |
| BKL | 1099 | 10.97 |
| DF | 115 | 1.15 |
| VASC | 142 | 1.42 |

The majority class NV is 66.95% of the metadata. Accuracy alone can therefore look high even if MEL is missed; macro-F1, balanced accuracy and melanoma recall are the headline metrics.

## Lesion-level structure

- Unique `lesion_id` values: 7470.
- Lesion_ids with more than one image: 1956.
- Images belonging to repeated lesion_ids: 4501.
- Maximum images for one lesion_id: 6.
- Lesion_ids with conflicting mapped labels: 0.

| images_per_lesion | lesion_ids |
| --- | --- |
| 1 | 5514 |
| 2 | 1423 |
| 3 | 490 |
| 4 | 34 |
| 5 | 5 |
| 6 | 4 |

Repeated lesion_ids are why Stage 2 will split by lesion_id instead of by image_id.

## Image dimensions

- Minimum: 600x450; maximum: 600x450.
- Median width x height: 600x450.
- Distinct dimensions: 1.

| width_x_height | images |
| --- | --- |
| 600x450 | 10015 |

## Metadata summaries

- Age: 9958 non-missing, 57 missing (0.57%); mean 51.86, median 50.00, range 0.0-85.0.

| label | count | median | mean |
| --- | --- | --- | --- |
| MEL | 1111 | 60.0 | 60.68 |
| NV | 6660 | 45.0 | 46.48 |
| BCC | 514 | 70.0 | 66.83 |
| AKIEC | 327 | 70.0 | 66.53 |
| BKL | 1089 | 65.0 | 64.28 |
| DF | 115 | 50.0 | 53.04 |
| VASC | 142 | 55.0 | 51.37 |

Sex:

| sex | images |
| --- | --- |
| male | 5406 |
| female | 4552 |
| unknown | 57 |

dx_type:

| dx_type | images |
| --- | --- |
| histo | 5340 |
| follow_up | 3704 |
| consensus | 902 |
| confocal | 69 |

Localization:

| localization | images |
| --- | --- |
| back | 2192 |
| lower extremity | 2077 |
| trunk | 1404 |
| upper extremity | 1118 |
| abdomen | 1022 |
| face | 745 |
| chest | 407 |
| foot | 319 |
| unknown | 234 |
| neck | 168 |
| scalp | 128 |
| hand | 90 |
| ear | 56 |
| genital | 48 |
| acral | 7 |

Diagnosis by source subset:

| label | rosendahl | vidir_modern | vidir_molemax | vienna_dias |
| --- | --- | --- | --- | --- |
| MEL | 342 | 680 | 24 | 67 |
| NV | 803 | 1832 | 3720 | 350 |
| BCC | 296 | 211 | 2 | 5 |
| AKIEC | 295 | 32 | 0 | 0 |
| BKL | 490 | 475 | 124 | 10 |
| DF | 30 | 51 | 30 | 4 |
| VASC | 3 | 82 | 54 | 3 |

## Figures (MEASURED)

![Class distribution](reports/figures/class_distribution.png)

![Image dimensions](reports/figures/image_dimensions.png)

![Metadata summary](reports/figures/metadata_summary.png)

![Images per lesion](reports/figures/lesion_repetition.png)

![Diagnosis by source](reports/figures/class_by_source.png)

![Class montage](reports/figures/class_montage.png)

## Methodological note on LesionNet

Reference: Alzakari et al. (2024), *LesionNet: an automated approach for skin lesion classification using SIFT features with customized convolutional neural network*, Frontiers in Medicine 11, doi:10.3389/fmed.2024.1487270.

Checked against the full article: it reports augmentation of HAM10000 images with SIFT features and a custom CNN, and claims k-fold cross-validation, but it does not state the train/validation/test ratio, the fold procedure, a random seed, or any grouping by `lesion_id`/patient. No lesion-level leakage handling is reported. Its 99.28% accuracy is therefore not comparable to our leakage-safe pipeline and is not used as a target.

## Reproduction

```powershell
python -m scripts.stage1_inspect
```

This report was generated from the local archive with no model training and no test-set evaluation.
