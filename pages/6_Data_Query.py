import streamlit as st
from utils.navigation import render_page_intro, render_sidebar_navigation, render_workflow_continue

render_sidebar_navigation()

from utils.dataset_query_ui import render_dataset_query
from utils.dataset_library_ui import render_dataset_library

st.title("6. Data query")
render_page_intro("Filter one dataset or search the whole library with iterative criteria, then save the selected records as a named subset for processing or plotting.")
render_dataset_query()
render_dataset_library()
render_workflow_continue(6, completed=6 in st.session_state.get("workflow_completed_steps", []))
