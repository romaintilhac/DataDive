import streamlit as st
from utils.navigation import render_page_intro, render_sidebar_navigation, render_workflow_continue

render_sidebar_navigation()

from utils.dataset_import_ui import render_dataset_import_mapping
from utils.dataset_library_ui import render_dataset_library

st.title("4. Data mapping")
render_page_intro("Identify data and metadata, edit if needed and save a copy or replace the source dataset.")
render_dataset_import_mapping()
render_dataset_library()
render_workflow_continue(4, completed=4 in st.session_state.get("workflow_completed_steps", []))
