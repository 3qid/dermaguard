import streamlit as st

from dermaguard.config import load_config, resolve_path

project = load_config()
figures_dir = resolve_path(project, "figures")

st.header("Data and limitations")

with st.container(border=True):
    st.subheader("Dataset scope")
    st.markdown(
        "- The dataset comes from **two source institutions** with different class mixes.\n"
        "- The image set is **mostly lighter skin tones**, so performance on darker skin tones is "
        "not established here.\n"
        "- Images are **dermoscopy only**; photographs from other contexts are outside this scope.\n"
        "- The dataset is **class imbalanced**, with NV dominating the labels.\n"
        "- DF and VASC have **small support**, so their metrics are noisy.\n"
        "- There was **no external validation** on a separate clinical dataset or institution.\n"
        "- The decision rule is **frozen**: single-view argmax, no TTA, threshold, temperature "
        "scaling, or post-test tuning."
    )

st.subheader("Dataset figures")
figure_specs = [
    ("class_distribution.png", "Class distribution", "Class distribution across the dataset"),
    ("class_by_source.png", "Diagnosis by source", "Diagnosis counts by source subset"),
    ("image_dimensions.png", "Image dimensions", "Image dimension summary"),
]
for filename, caption, alt in figure_specs:
    figure_path = figures_dir / filename
    if figure_path.is_file():
        st.image(str(figure_path), caption=caption, alt=alt)
    else:
        st.warning(f"Missing figure: {figure_path}")

st.caption("These limitations mean the app is suitable for research demonstration, not clinical use.")
