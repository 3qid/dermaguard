import json
from pathlib import Path

import pandas as pd
import streamlit as st

from dermaguard.config import ROOT, load_config, resolve_path

project = load_config()
results_path = ROOT / "reports" / "stage6_results.json"
figures_dir = resolve_path(project, "figures")


@st.cache_data(show_spinner=False)
def read_results(path):
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


st.header("Evaluation")

if not results_path.is_file():
    st.error(
        f"Missing saved results file: {results_path}. Evaluation numbers are read only from saved "
        "Stage 6 outputs and are never recomputed in the app.",
        title="Setup required",
    )
    st.stop()

data = read_results(results_path)
metrics = data["final_metrics"]

st.subheader("Final model test metrics")
metric_columns = st.columns(4)
metric_columns[0].metric("Accuracy", f"{float(metrics['accuracy']):.4f}")
metric_columns[1].metric("Balanced accuracy", f"{float(metrics['balanced_accuracy']):.4f}")
metric_columns[2].metric("Macro F1", f"{float(metrics['macro_f1']):.4f}")
metric_columns[3].metric("MEL recall", f"{float(metrics['melanoma_recall']):.4f}")

with st.container(border=True):
    st.write(
        f"Test images: `{data['test_images']}`; MEL support: `{data['melanoma_support']}`; "
        f"OvR macro ROC-AUC: `{float(data['roc_auc_ovr_macro']):.4f}`; "
        f"ECE: `{float(data['ece']):.4f}`."
    )
    st.caption(data["evaluation_pass_description"])

st.subheader("Bootstrap confidence intervals")
st.dataframe(
    pd.DataFrame(data["ci_rows"]),
    hide_index=True,
    alt=f"Bootstrap 95% confidence intervals from {data['bootstrap_resamples']} resamples",
)

st.subheader("Validation-to-test comparison")
st.dataframe(
    pd.DataFrame(data["split_rows"]),
    hide_index=True,
    alt="Validation and frozen-model test metrics",
)
st.caption(data["split_explanation"])

st.subheader("Baseline comparison")
st.dataframe(
    pd.DataFrame(data["comparison_rows"]),
    hide_index=True,
    alt="Final model compared with majority-class and SIFT baselines",
)

st.subheader("Confusion matrix")
confusion = pd.DataFrame(data["confusion_rows"]).set_index("actual")
st.dataframe(confusion, alt="Seven-class test confusion matrix")

mel_row = next(row for row in data["per_class_rows"] if row["class"] == "MEL")
st.warning(
    f"Melanoma precision is {mel_row['precision']}, so the model produces many false melanoma "
    f"alarms: NV was predicted as MEL in {data['nv_to_mel']} cases. Reason from the saved report: "
    f"{data['error_explanation']}",
    icon=":material/warning:",
    title="Low melanoma precision",
)

st.subheader("Saved figures")
figure_specs = [
    ("stage6_gradcam.png", "Grad-CAM montage", "Grad-CAM montage for six selected test cases"),
    ("stage6_reliability.png", "Reliability diagram", "Reliability diagram comparing confidence and accuracy"),
]
for filename, caption, alt in figure_specs:
    figure_path = figures_dir / filename
    if figure_path.is_file():
        st.image(str(figure_path), caption=caption, alt=alt)
    else:
        st.warning(f"Missing figure: {figure_path}")
