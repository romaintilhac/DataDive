import streamlit as st
from utils.navigation import render_page_intro, render_sidebar_navigation, render_workflow_continue

render_sidebar_navigation()

from utils.composition_library_ui import render_composition_library
from utils.dataset_library_ui import (
    render_dataset_editor_and_combiner,
    render_dataset_library,
    render_library_persistence_controls,
)
from m3g import DatabaseManager
from utils.dataset_registry import (
    PYROLITE_REFERENCE_DATASET_NAME,
    SHIPPED_M3G_DATASET_NAME,
    ensure_dataset_registry,
)
from utils.deployment import is_ephemeral_hosted_mode


st.title("3. Manage library")
render_page_intro("Edit rows and columns, combine datasets and save or export the library for later sessions.")

render_dataset_editor_and_combiner()
st.divider()
render_composition_library()

st.divider()
render_library_persistence_controls()
st.divider()
render_dataset_library()

library = ensure_dataset_registry()
has_library_work = any(
    name not in {SHIPPED_M3G_DATASET_NAME, PYROLITE_REFERENCE_DATASET_NAME}
    for name in library
) or (not is_ephemeral_hosted_mode() and bool(DatabaseManager().list_databases()))
render_workflow_continue(3, completed=has_library_work)
