import streamlit as st
from utils.navigation import render_page_intro, render_sidebar_navigation

render_sidebar_navigation()

from utils.dataset_import_ui import render_dataset_import_mapping
from utils.dataset_library_ui import render_dataset_library

st.title("4. Data mapping")
render_page_intro("Choose a dataset from the library, identify sample metadata, map measurements to geochemical variables, edit values if needed, and save a mapped copy or replace the source.")
render_dataset_import_mapping()
render_dataset_library()
