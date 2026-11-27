"""GastroVision AI — Streamlit entry point."""
import streamlit as st

from gastrovision.ui import footer, inject_css

st.set_page_config(
    page_title="GastroVision AI — Endoscopy Image Classification",
    page_icon=":material/biotech:",
    layout="wide",
    initial_sidebar_state="collapsed",
)
inject_css()

pages = [
    st.Page("app_pages/home.py", title="Home", icon=":material/home:", default=True),
    st.Page("app_pages/analyze.py", title="Analyze", icon=":material/image_search:"),
    st.Page("app_pages/comparison.py", title="Model Comparison", icon=":material/compare_arrows:"),
    st.Page("app_pages/results.py", title="Results", icon=":material/table_chart:"),
    st.Page("app_pages/about.py", title="About", icon=":material/info:"),
]
st.navigation(pages, position="top").run()
footer()
