import streamlit as st
from utils.navigation import render_sidebar_navigation

render_sidebar_navigation()

from utils.dataset_query_ui import render_dataset_query
from utils.dataset_library_ui import render_dataset_library

st.title("6. Data query")
render_dataset_query()
render_dataset_library()
