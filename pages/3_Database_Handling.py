import streamlit as st
from utils.navigation import render_sidebar_navigation

render_sidebar_navigation()

from utils.composition_library_ui import render_composition_library
from utils.dataset_library_ui import render_dataset_library, render_library_persistence_controls


st.title("3. Manage library")
st.caption(
    "Save or reset the DataDive dataset library, inspect M3G references, and safely update an M3G copy "
    "using datasets already in the library. Import datasets in Module 1."
)

render_dataset_library()
st.divider()
render_library_persistence_controls()
st.divider()
render_composition_library()

st.caption("Next: map a dataset or continue to processing.")
if st.button("Continue to Module 4: Data mapping", type="primary"):
    st.switch_page("pages/4_Data_Mapping.py")
