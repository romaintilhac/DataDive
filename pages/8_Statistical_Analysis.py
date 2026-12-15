import streamlit as st
from utils.navigation import render_page_intro, render_sidebar_navigation

render_sidebar_navigation()

from utils.dataset_registry import ensure_dataset_registry, activate_main_dataset
from utils.statistical_analysis_ui import render_statistical_analysis

st.title("8. Statistical analysis")
render_page_intro("Choose a dataset from the library to explore summary statistics, correlations, group comparisons, and multivariate patterns.")

library = ensure_dataset_registry()
names = list(library)
if not names:
    st.info("Import or create a dataset first. It will be available here in the shared dataset library.")
    st.stop()

if st.session_state.get("statistics_dataset_selector") not in names:
    st.session_state["statistics_dataset_selector"] = names[0]
selected = st.selectbox(
    "Dataset to analyze", names,
    index=names.index(st.session_state["statistics_dataset_selector"]),
    key="statistics_dataset_selector",
)
if selected != st.session_state.get("main_dataset_name"):
    activate_main_dataset(selected)

render_statistical_analysis()
