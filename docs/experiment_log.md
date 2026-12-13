# Experiment log

Each run records the hypothesis, command, measured result, automated checks, and a short conclusion.

## Run 002 - Stage 2 leakage-safe split (MEASURED)

- Hypothesis: grouping by lesion_id with two-stage stratified grouping yields about 70/15/15 with no lesion leakage and similar class proportions.
- Commands: `python -m scripts.stage2_extract`, `python -m scripts.stage2_splits`, `python -m pytest -q`.
- Result: train 6852 (68.42%), validation 1710 (17.07%), test 1453 (14.51%); overlapping lesions 0; reproducible True.
- Test set used: no. Model accuracy: not measured.
- Automated checks: MEASURED `11 passed, 1 warning in 89.83s (0:01:29)` from `python -m pytest -q`.
- Conclusion: 

## Run 001 - Stage 1 dataset inspection (MEASURED)

- Hypothesis: the local HAM10000 archive is complete and internally consistent enough for modeling.
- Command: `python -m scripts.stage1_inspect`.
- Result: 10,015 metadata rows and 10,015 readable images, 0 missing/corrupt/duplicate image IDs, 7,470 lesion IDs with 1,956 repeated lesions.
- Conclusion: 

## Run 003 - Stage 3 baselines (MEASURED)

- Hypothesis: a class-weighted SIFT bag-of-visual-words model will beat the majority-class predictor on validation macro-F1 and melanoma recall.
- Commands: `python -m scripts.stage3_baselines`, `python -m pytest -q`.
- Result: majority accuracy 0.6713, macro-F1 0.1148, melanoma recall 0.0000; SIFT BoVW C=1.0 accuracy 0.5819, macro-F1 0.2732, melanoma recall 0.2406.
- Setup: k=200, longest side 256 px, zero-keypoint images train 107 / validation 25.
- Test set used: no.
- Automated checks: MEASURED `15 passed, 1 warning in 87.04s (0:01:27)` from `python -m pytest -q`.
- Conclusion: 

## Run 004 - Stage 4 EfficientNet-B0 (MEASURED)

- Hypothesis: ImageNet-pretrained EfficientNet-B0 with class-weighted loss will improve validation macro-F1 and melanoma recall over the Stage 3 baselines.
- Command: `python -m scripts.stage4_train`.
- Result: best epoch 10 (last_blocks_finetune); validation accuracy 0.7409, balanced accuracy 0.6931, macro-F1 0.6089, melanoma recall 0.5455.
- Setup: cuda, AMP True, batch 32, 10 epochs, 1356.39s, peak GPU memory 0.273 GB.
- Test set used: no.
- Automated checks: `python -m pytest -q` -> `21 passed, 1 warning in 25.59s` (anyio `CallSpec2` deprecation warning only).
- Conclusion: 

## Run 005 - Stage 5 TTA on EfficientNet-B0 (MEASURED)

- Hypothesis: five deterministic TTA views will improve validation macro-F1 or melanoma recall over the saved single-view EfficientNet-B0 checkpoint, without retraining.
- Result: single-view macro-F1 0.6089, melanoma recall 0.5455; TTA macro-F1 0.6184, melanoma recall 0.4866.
- Decision: TTA kept `False`; selected model `single-view EfficientNet-B0`; no MEL threshold adopted.
- Test set used: no.
- Automated checks: `python -m pytest -q` -> `25 passed, 1 warning in 106.07s (0:01:46)`.
- Conclusion: 

## Run 006 - Stage 6 final test evaluation (MEASURED)

- Hypothesis: the frozen Stage 4 EfficientNet-B0 model will outperform both frozen baselines on the untouched test split using argmax and no TTA or threshold.
- Result: test accuracy 0.7426, balanced accuracy 0.7006, macro-F1 0.6159, MEL recall 0.6090, OvR macro ROC-AUC 0.9367, ECE 0.0421.
- Baselines: majority macro-F1 0.1153; SIFT C=1.0 macro-F1 0.2436.
- Decision rule: argmax only; TTA false; threshold false; bootstrap 2000 resamples seed 42.
- Test passes: 2. The first attempt failed during JSON serialization after in-memory evaluation; no test number was printed and no usable report/results file was written. The corrected rerun was explicitly authorized.
- Model, preprocessing, and decision rule unchanged between passes; nothing was tuned after seeing test results.
- Raw predictions saved before metrics/report code at `outputs/stage6/test_predictions.npz`; later steps read from that file.
- Latency: CPU mean 17.96 ms/image, batch 1, Intel64 Family 6 Model 186 Stepping 2, GenuineIntel.
- Test set used: yes, twice for final evaluation because of the serialization bug; no tuning or model changes.
- Automated checks: `python -m pytest -q` -> `31 passed, 2 warnings in 27.47s`. Tests cover bootstrap, calibration, Grad-CAM, confusion sorting, and numpy JSON serialization.
- Conclusion: 

## Run 007 - Stage 7 Streamlit app (MEASURED)

- Hypothesis: a five-page Streamlit app can present the frozen model, methodology, saved evaluation, and limitations without touching test data or changing Stage 1-6 code.
- Pages: Home, Predict, Methodology, Evaluation, and Data and Limitations. A prominent not-for-diagnosis disclaimer is rendered on every page by the entrypoint.
- Predict: JPG/PNG upload, type/size/readability/minimum-resolution validation, image preview, full class name, seven-class probability bar chart, confidence explanation, and low-confidence human-review warning.
- Low-confidence rule: confidence below `0.50`; this is a simple documented value selected before app use and was not chosen from test data.
- Frozen inference: imports `build_transforms`, `load_checkpoint`, and `autocast_context` from project modules; single original view, argmax, no TTA, no threshold, and no temperature scaling.
- Privacy: uploaded images are held in memory only; the app does not store or log them, and the Predict page says so.
- Missing checkpoint: Predict shows a setup message and stops; no predictions are fabricated.
- Evaluation: reads all displayed numbers from `reports/stage6_results.json` and displays saved figures from `reports/figures`; no test metrics are hard-coded or recomputed by the app.
- Limitations page: two source institutions, mostly lighter skin tones, no external validation, dermoscopy only, class imbalance, small DF/VASC support, and the frozen decision rule.
- Automated checks: `python -m pytest -q` -> `37 passed, 2 warnings in 42.36s`. New tests cover inference output shape, probability normalization, full-name mapping, valid and invalid uploads, low-resolution rejection, missing-checkpoint behavior, and AppTest page startup.
- Startup check: `python -m streamlit run streamlit_app.py --server.headless=true --server.port=8599 --browser.gatherUsageStats=false` started successfully; Uvicorn logged `server started on :::8599`; `http://localhost:8599/_stcore/health` returned HTTP 200; the process was then stopped. Browser-rendered UI was not visually inspected in this CLI session.
- Stage 1-6 code was not modified; Stage 7 added app files, a new inference module, and tests.
- Conclusion: 

## Run 008 - Tests and quality (MEASURED)

- Hypothesis: the existing suite could be audited against the required coverage list, with only genuinely missing tests added and no changes to Stage 1-7 code.
- Coverage review: label mapping, split integrity/no lesion overlap, preprocessing, output shape, inference behavior, JSON serialization, and inference missing-checkpoint behavior were already covered.
- Gaps found: negative-path dataset validation, app-level missing-checkpoint rendering, and an enforcing test that app/inference code does not load `data/splits/test.csv`.
- Tests added: `tests/test_splits.py` for duplicate image IDs, missing lesion IDs, unmapped `dx`, and conflicting lesion labels; `tests/test_streamlit_app.py` for the Predict setup error when the checkpoint is absent; `tests/test_no_test_leakage.py` for static source scanning plus guarded runtime reads of app pages and synthetic inference.
- No bug was found in Stage 1-7 code, so no Stage 1-7 code was modified.
- `requirements.txt` was created from `pip freeze` output restricted to distributions imported by the project; torch and torchvision lines preserve the actual local wheel URLs reported by pip.
- `.gitignore` was created without deleting files; it excludes caches, raw/cache data, the source archive, logs, saved NPZ outputs, and large model files.
- Automated checks: `python -m pytest -q` -> `43 passed, 2 warnings in 68.03s (0:01:08)` from a fresh PowerShell session.
- Clean startup check: `python -m streamlit run streamlit_app.py --server.headless=true --server.port=8601 --browser.gatherUsageStats=false` started successfully; Uvicorn logged `server started on :::8601`; `http://localhost:8601/_stcore/health` returned HTTP 200; the process was then stopped. Browser-rendered UI was not visually inspected in this CLI session.
- Test set remained closed; no model was run on test during Stage 8.
- Conclusion: 

## Run 009 - Documentation (MEASURED)

- Hypothesis: one README, one technical report, one presentation outline, and one AI usage note could document the project using only saved result files and without rerunning the test set.
- `requirements.txt` was corrected to portable pins `torch==2.12.0` and `torchvision==0.27.0`; local wheel URLs and local file paths were removed. CPU and CUDA installation options were documented in `README.md`.
- `.gitignore` was corrected so `data/raw/`, `data/cache/`, and Python caches are excluded while `models/stage4/b0_s42_224_run01/best.pt`, `data/splits/*.csv`, `reports/`, `docs/`, and `outputs/stage6/test_predictions.npz` remain included.
- Created `README.md` with install, dataset setup, extraction, splits, experiment, test, and app commands.
- Created `reports/technical_report.md` with methodology, leakage prevention, experiments, bootstrap intervals, validation-to-test comparison, error analysis, Grad-CAM review placeholder, calibration, latency, size, limitations, future work marked NOT done and NOT test-evaluated, and 15 review questions with no answers.
- Created `docs/presentation_outline.md` and `docs/AI_USAGE.md`; AI_USAGE documents how AI assistance was used and reviewed.
- Verified that only one README exists and no extra summary or Q&A markdown files were created.
- Automated checks: `python -m pytest -q` -> `43 passed, 1 warning in 88.70s (0:01:28)` from a fresh PowerShell session.
- Test set remained closed; no model was run on test during Stage 9.
- Conclusion: 
