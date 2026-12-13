# Presentation outline

1. Title and research question
   - Research prototype, not a diagnostic device.
   - Seven-class dermoscopic lesion classification.

2. Dataset and split design
   - HAM10000 inspection, lesion-level grouping, leakage checks.

3. Methodology
   - EfficientNet-B0, validation-only selection, frozen argmax decision rule.

4. Baselines
   - Majority-class Baseline 0.
   - SIFT BoVW + LinearSVC.

5. Deep model and TTA
   - Stage 4 training and checkpoint selection.
   - Validation-only TTA comparison and why TTA was not kept.

6. Final evaluation
   - Saved test metrics and bootstrap intervals.
   - Validation-to-test comparison.

7. Error analysis
   - MEL versus NV confusion.
   - Low MEL precision and false melanoma alarms.

8. Explainability and reliability
   - Grad-CAM montage and visual observations.
   - ECE and reliability diagram.

9. App demonstration
   - Five Streamlit pages.
   - Upload validation, probabilities, and low-confidence review warning.

10. Limitations, integrity, and future work
   - Dataset and deployment limitations.
   - Double test pass disclosure.
   - Future work explicitly not done.
