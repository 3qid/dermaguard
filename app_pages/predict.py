import pandas as pd
import streamlit as st

from dermaguard.app_inference import (
    FULL_CLASS_NAMES,
    LOW_CONFIDENCE_THRESHOLD_SOURCE,
    UploadValidationError,
    checkpoint_exists,
    load_inference_bundle,
    predict_image,
    setup_message,
    validate_upload,
)

st.header("Predict")

st.info(
    "Uploaded images are processed in memory only. This app does not store, save, or log uploaded "
    "images.",
    icon=":material/privacy:",
)

if not checkpoint_exists():
    st.error(setup_message(), icon=":material/error:", title="Model setup required")
    st.stop()


@st.cache_resource(show_spinner="Loading frozen model...")
def cached_bundle():
    return load_inference_bundle()


uploaded = st.file_uploader(
    "Choose a JPG or PNG skin lesion image",
    type=["jpg", "jpeg", "png"],
    key="lesion_upload",
)

if uploaded is None:
    st.caption("After uploading an image, the app checks file type, size, readability, and resolution.")
    st.stop()

try:
    image = validate_upload(uploaded.name, uploaded.type, uploaded.getvalue())
except UploadValidationError as error:
    st.error(str(error), icon=":material/error:", title="Invalid upload")
    st.stop()

st.image(
    image,
    caption="Uploaded image preview",
    alt="Preview of the uploaded skin lesion image",
    width=320,
)

with st.spinner("Running frozen single-view inference..."):
    try:
        bundle = cached_bundle()
        result = predict_image(image, bundle=bundle)
    except FileNotFoundError as error:
        st.error(str(error), icon=":material/error:", title="Model setup required")
        st.stop()

with st.container(border=True):
    st.subheader("Model output")
    st.markdown(f"**Predicted class:** {result['full_name']} (`{result['predicted_class']}`)")
    st.write(f"Confidence: `{result['confidence']:.3f}`")
    st.caption(
        f"Decision rule: {result['decision_rule']} on one view; TTA={result['tta']}; "
        f"device={result['device']}."
    )

    probability_rows = pd.DataFrame({
        "Class": [FULL_CLASS_NAMES[name] for name in result["class_order"]],
        "Probability": result["probabilities"],
    })
    st.bar_chart(
        probability_rows,
        x="Class",
        y="Probability",
        horizontal=True,
        alt="Seven-class probability distribution for the uploaded image",
    )

    if result["low_confidence"]:
        st.warning(
            f"Confidence is below `{result['low_confidence_threshold']:.2f}`, so human review is "
            "recommended. This is a research prototype output, not a diagnosis.",
            icon=":material/visibility:",
            title="Recommend human review",
        )
    else:
        st.info(
            f"Confidence is at or above `{result['low_confidence_threshold']:.2f}`. This threshold "
            "only triggers a review recommendation; it does not establish correctness.",
            icon=":material/info:",
        )

with st.container(border=True):
    st.subheader("What confidence means")
    st.write(
        "Confidence is the model's softmax probability for its highest-scoring class. It is a "
        "relative model score, not the probability that the diagnosis is correct. The model can be "
        "confident and wrong, especially for classes with limited examples or unusual images."
    )
    st.caption(f"Low-confidence rule: {result['threshold_source']}.")
