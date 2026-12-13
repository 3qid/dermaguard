# DermaGuard AI

Seven-class dermoscopic skin-lesion classification built with PyTorch and served through an interactive Streamlit app. The pipeline uses a lesion-grouped, leakage-safe train/validation/test split and a frozen EfficientNet-B0 decision rule for reproducible evaluation.

> Research prototype only — not a diagnostic device and not a substitute for a clinician.

## Highlights

- **7-class** classification on the HAM10000 dermoscopy dataset (10,015 images).
- **Leakage-safe splits** grouped by `lesion_id`, so no lesion appears in more than one split.
- **EfficientNet-B0** transfer learning with class-weighted loss, benchmarked against majority-class and SIFT bag-of-visual-words baselines.
- **Frozen test evaluation:** 74.3% accuracy, 0.616 macro-F1, 0.937 macro ROC-AUC, ECE 0.042.
- **Interactive Streamlit app** with upload validation, per-class probabilities, a low-confidence review warning, and Grad-CAM explainability.
- **Reproducible pipeline** (inspect → extract → split → baseline → train → TTA → final eval) covered by 43 automated tests.

**Tech stack:** Python · PyTorch · torchvision · scikit-learn · Streamlit · pandas · NumPy

## Install

Run commands from the project root in PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install PyTorch first using the build appropriate for your machine:

```powershell
python -m pip install torch==2.12.0 torchvision==0.27.0 --index-url https://download.pytorch.org/whl/cpu
```

For CUDA, use the matching wheel index instead:

```powershell
python -m pip install torch==2.12.0 torchvision==0.27.0 --index-url https://download.pytorch.org/whl/cu130
```

Then install the remaining pinned packages:

```powershell
python -m pip install -r requirements.txt
```

`requirements.txt` contains portable pins and no local wheel URLs or local file paths.

## Dataset setup

Obtain the HAM10000 dataset archive from the dataset provider (for example Kaggle or the Harvard Dataverse) and save it in the project root as:

```text
dataverse_files.zip
```

The expected archive members are `HAM10000_metadata`, `HAM10000_images_part_1.zip`, and `HAM10000_images_part_2.zip`.

Place the trained checkpoint here before running Stage 5, Stage 6, or the Streamlit Predict page:

```text
models/stage4/b0_s42_224_run01/best.pt
```

Saved reports, figures, split manifests, test predictions, and the final result JSON are already included in this repository. The test set is closed; do not rerun the final test evaluation.

> **Safety warning:** Stage 6 test results are already saved in `reports/stage6_results.json` and `reports/stage6_final.md`. Do NOT regenerate them. Do not run any Stage 6 final test command on this folder.
>
> **Training warning:** `python -m scripts.stage4_train` creates a new model and can overwrite the frozen checkpoint at `models/stage4/b0_s42_224_run01/best.pt`. Use a new run name or work in a copy of the folder if you need to retrain. The reference checkpoint must remain unchanged.

## Run extraction and splits

```powershell
python -m scripts.stage1_inspect
python -m scripts.stage2_extract
python -m scripts.stage2_splits
python -m pytest -q
```

`stage1_inspect` reads the source archive and writes dataset inspection outputs. `stage2_extract` writes images and metadata under `data/raw/`. `stage2_splits` writes lesion-grouped split manifests under `data/splits/`.

## Run experiments

Recommended command order for the saved-checkpoint workflow:

```powershell
python -m scripts.stage4_report
python -m scripts.stage5_tta --pytest-result "REPLACE_WITH_ACTUAL_PYTEST_OUTPUT"
python -m scripts.stage6_final --smoke
python -m scripts.stage6_final --dry-run-validation --pytest-result "REPLACE_WITH_ACTUAL_PYTEST_OUTPUT" --gradcam-note "REPLACE_WITH_MANUAL_OBSERVATION_NOTE"
python -m pytest -q
```

Baseline 0 and SIFT BoVW use training and validation data only:

```powershell
python -m scripts.stage3_baselines
python -m pytest -q
```

EfficientNet-B0 training and saved-report recovery:

```powershell
python -m scripts.stage4_train
python -m scripts.stage4_report
python -m pytest -q
```

Stage 5 TTA validation experiment:

```powershell
python -m scripts.stage5_tta --pytest-result "REPLACE_WITH_ACTUAL_PYTEST_OUTPUT"
python -m pytest -q
```

Stage 6 validation smoke and validation dry run:

```powershell
python -m scripts.stage6_final --smoke
python -m scripts.stage6_final --dry-run-validation --pytest-result "REPLACE_WITH_ACTUAL_PYTEST_OUTPUT" --gradcam-note "REPLACE_WITH_MANUAL_OBSERVATION_NOTE"
python -m pytest -q
```

Stage 6 final test evaluation is **closed** and is shown only for reproducibility of the original run. Do not rerun it in this repository:

```powershell
python -m scripts.stage6_final --pytest-result "REPLACE_WITH_ACTUAL_PYTEST_OUTPUT" --gradcam-note "REPLACE_WITH_MANUAL_OBSERVATION_NOTE"
```

Several scripts refuse to overwrite existing reports or result files. This is intentional.

## Run tests

```powershell
python -m pytest -q
```

## Launch the app

```powershell
python -m streamlit run streamlit_app.py
```

Headless launch:

```powershell
python -m streamlit run streamlit_app.py --server.headless=true --server.port=8601 --browser.gatherUsageStats=false
```

The app reads saved evaluation numbers from `reports/stage6_results.json` and never reruns the model on the test set.
