import streamlit as st

from utils.composition_library_ui import render_composition_library
from utils.dataset_library_ui import render_dataset_library

st.set_page_config(page_title="2. M3G database handling", page_icon="🧪", layout="wide")

st.title("2. M3G database handling")
st.caption(
    "Inspect the shipped M3G reference compositions, create and manage editable libraries, "
    "and safely append validated reference records. Dataset imports from online sources belong on Step 1."
)

render_composition_library()
render_dataset_library()

st.caption("Next: query one dataset or search the whole dataset library together.")
if st.button("Continue to Step 3: Dataset query"):
    st.switch_page("pages/3_Dataset_Query.py")
