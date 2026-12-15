import streamlit as st
from utils.navigation import render_sidebar_navigation

render_sidebar_navigation()

from utils.dataset_import_ui import render_dataset_import_mapping
from utils.dataset_library_ui import render_dataset_library

st.title("4. Data mapping")
st.caption("Choose any dataset in the shared library, classify its columns, edit values, and save a separately named mapped dataset.")
render_dataset_import_mapping()
render_dataset_library()
