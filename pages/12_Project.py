import streamlit as st

from utils.deployment import is_ephemeral_hosted_mode
from utils.navigation import render_page_intro, render_sidebar_navigation
from utils.workspace import (
    create_new_project,
    project_archive_filename,
    restore_workspace_archive,
    save_workspace_locally,
    serialize_workspace,
)


render_sidebar_navigation()
st.title("📁 Project workspace")
render_page_intro(
    "A project contains your dataset library and saved plots. Save it on this computer or download a backup to move it elsewhere."
)
st.page_link("pages/3_Database_Handling.py", label="Open dataset library →")

hosted = is_ephemeral_hosted_mode()
if st.session_state.get("workspace_load_error"):
    st.warning(f"Saved project could not be loaded: {st.session_state.pop('workspace_load_error')}")

pending_name = st.session_state.pop("_pending_project_name", None)
if pending_name:
    st.session_state["project_name"] = pending_name
    st.session_state["new_project_name"] = pending_name
st.text_input(
    "Project name",
    key="project_name",
    placeholder="e.g. Iceland geochemistry",
    help="Used for the project ZIP filename and the local saved project name.",
)

st.subheader("Save project")
st.markdown(
    "Save the current library and plot gallery together. On the hosted app, download a backup to keep it between sessions."
)
if st.button("Save project", type="primary", key="project_page_save"):
    try:
        backup_data = serialize_workspace()
        st.session_state["_workspace_backup_download"] = backup_data
        if hosted:
            st.success("Project backup is ready to download.")
        else:
            saved_path = save_workspace_locally(backup_data)
            st.success(f"Project saved to {saved_path}. A downloadable backup is ready too.")
    except Exception as exc:
        st.error(f"Could not save project: {exc}")

backup_data = st.session_state.get("_workspace_backup_download")
if backup_data:
    st.download_button(
        "Download project backup",
        data=backup_data,
        file_name=project_archive_filename(st.session_state.get("project_name")),
        mime="application/zip",
        key="project_page_download_backup",
    )

st.divider()
st.subheader("Load project")
st.markdown("Load a ZIP backup to restore its dataset library and saved plots into this session.")
uploaded_workspace = st.file_uploader(
    "Project backup (.zip)",
    type=["zip"],
    key="project_page_workspace_upload",
)
replace_workspace = st.checkbox(
    "Replace the current project",
    key="project_page_confirm_restore",
    help="The backup replaces this session’s dataset library and saved plots.",
)
if st.button(
    "Load project",
    type="primary",
    disabled=uploaded_workspace is None or not replace_workspace,
    key="project_page_restore",
):
    try:
        restored_plots = restore_workspace_archive(uploaded_workspace.getvalue())
        st.success(f"Loaded the dataset library and {restored_plots} saved plots.")
        st.session_state.pop("_workspace_backup_download", None)
        st.rerun()
    except Exception as exc:
        st.error(f"Could not load project: {exc}")

st.divider()
st.subheader("Create new project")
st.markdown("Clear this session’s custom datasets and saved plots to start a new project.")
st.text_input(
    "Name the new project",
    key="new_project_name",
    value=st.session_state.get("project_name", "DataDive project"),
    help="This becomes the active project name for subsequent saves and downloads.",
)
if st.button("＋ Create new project", key="project_page_create"):
    st.session_state["_confirm_create_new_project"] = True

if st.session_state.get("_confirm_create_new_project"):
    st.warning(
        "This clears the current session’s custom datasets and saved plots. A project already saved on this computer remains in place until you save the new project."
    )
    confirm_col, cancel_col = st.columns(2)
    with confirm_col:
        if st.button("Create new project and clear current work", type="primary", key="project_page_confirm_create"):
            create_new_project()
            st.session_state["_pending_project_name"] = (
                st.session_state.get("new_project_name", "").strip() or "DataDive project"
            )
            st.session_state.pop("_confirm_create_new_project", None)
            st.rerun()
    with cancel_col:
        if st.button("Cancel", key="project_page_cancel_create"):
            st.session_state.pop("_confirm_create_new_project", None)
            st.rerun()
