import streamlit as st

st.header("DermaGuard AI")

st.write(
    "This Streamlit app demonstrates a frozen research model for classifying seven dermoscopic "
    "skin lesion categories. It is intended for education and method demonstration only."
)

with st.container(border=True):
    st.subheader("What this app contains")
    st.markdown(
        "- **Predict** accepts one JPG or PNG image and shows the frozen model's seven-class output.\n"
        "- **Methodology** explains the data split, model, preprocessing, and decision rule.\n"
        "- **Evaluation** reads the saved Stage 6 results and figures without recomputing test metrics.\n"
        "- **Data and Limitations** summarizes dataset scope and known limitations."
    )

st.info(
    "Use Predict to explore one image at a time. Uploaded images are processed in memory and are "
    "not stored or logged.",
    icon=":material/upload_file:",
)

st.caption("The model and decision rule are frozen; no test data is used for selection or tuning.")
