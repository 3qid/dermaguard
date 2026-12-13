import pandas as pd
import streamlit as st

from dermaguard.app_inference import CHECKPOINT_RELATIVE_PATH, FULL_CLASS_NAMES
from dermaguard.config import load_config
from dermaguard.deep import load_stage4_config

project = load_config()
stage4 = load_stage4_config()
class_order = list(project["project"]["class_order"])

st.header("Methodology")

with st.container(border=True):
    st.subheader("Frozen pipeline")
    st.markdown(
        "The project used a lesion-grouped, stratified split with seed "
        f"`{project['project']['seed']}`. Model selection used validation data only. The test "
        "split was reserved for the saved final evaluation and is not used by this app."
    )
    st.table({
        "Item": [
            "Architecture",
            "Input size",
            "Checkpoint",
            "Selection metric",
            "Decision rule",
            "Inference views",
            "Preprocessing mean",
            "Preprocessing std",
        ],
        "Value": [
            stage4["model"]["architecture"],
            stage4["model"]["image_size"],
            str(CHECKPOINT_RELATIVE_PATH),
            stage4["training"]["selection_metric"],
            "argmax over seven softmax probabilities",
            "single original view; no TTA, threshold, or temperature scaling",
            ", ".join(str(value) for value in stage4["preprocessing"]["mean"]),
            ", ".join(str(value) for value in stage4["preprocessing"]["std"]),
        ],
    }, alt="Frozen model and preprocessing configuration")

st.subheader("Classes")
class_rows = [
    {"code": name, "full name": FULL_CLASS_NAMES[name]}
    for name in class_order
]
st.dataframe(pd.DataFrame(class_rows), hide_index=True, alt="Seven lesion classes and their full names")

st.subheader("Preprocessing source")
st.write(
    "Predict imports the evaluation transform and checkpoint loader from the project modules. "
    "It does not copy or reimplement the training preprocessing."
)

st.caption("This page describes the method; it does not claim clinical accuracy.")
