import streamlit as st
from utils.navigation import render_page_intro, render_sidebar_navigation, render_workflow_continue

render_sidebar_navigation()

from utils.dataset_registry import ensure_dataset_registry, activate_main_dataset
from utils.statistical_analysis_ui import render_statistical_analysis

st.title("9. Statistical analysis")
render_page_intro("Choose a library dataset to summarize compositions, compare groups, inspect correlations, and explore multivariate patterns.")
st.warning("Under development: Statistical analysis features are still evolving, and available methods and outputs may change.")

library = ensure_dataset_registry()
names = list(library)
if not names:
    st.info("Import or create a dataset first. It will be available here in the shared dataset library.")
    render_workflow_continue(9, completed=False)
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
analysis_outputs = (
    "summary_stats", "corr_matrix", "pair_stats", "ttest_result", "pca_result",
    "cluster_result", "outlier_info", "quality_report",
)
render_workflow_continue(
    9,
    completed=any(st.session_state.get(key) is not None for key in analysis_outputs),
)
