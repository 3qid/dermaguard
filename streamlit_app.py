import sys
from pathlib import Path

import streamlit as st

SRC = Path(__file__).resolve().parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

st.set_page_config(
    page_title="DermaGuard AI",
    page_icon=":material/health_and_safety:",
    layout="wide",
)

st.warning(
    "Educational research prototype only. This app is not a diagnostic device and is not a "
    "substitute for a clinician. Do not use it to make medical decisions or rely on its output "
    "as clinical accuracy.",
    icon=":material/medical_information:",
    title="Not for diagnosis",
)

pages = [
    st.Page("app_pages/home.py", title="Home", icon=":material/home:"),
    st.Page("app_pages/predict.py", title="Predict", icon=":material/upload_file:"),
    st.Page("app_pages/methodology.py", title="Methodology", icon=":material/science:"),
    st.Page("app_pages/evaluation.py", title="Evaluation", icon=":material/bar_chart:"),
    st.Page("app_pages/data_limitations.py", title="Data and Limitations", icon=":material/dataset:"),
]

page = st.navigation(pages, position="top")
page.run()
