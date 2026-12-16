import streamlit as st
from utils.navigation import render_page_intro, render_sidebar_navigation, render_workflow_continue
from utils.online_search_ui import render_online_search
from utils.dataset_library_ui import render_dataset_library

render_sidebar_navigation()
st.title("Online search")
render_page_intro("Search linked geochemistry databases or retrieve GEOROC measurements directly.")
render_online_search()
render_dataset_library()
render_workflow_continue(2, completed=2 in st.session_state.get("workflow_completed_steps", []))
