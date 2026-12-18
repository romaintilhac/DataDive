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
from utils.dataset_library_ui import render_dataset_library
from utils.project_database_ui import render_project_database_navigation
from utils.dataset_registry import include_builtin_pyrolite_reference_dataset


@st.dialog("New project", width="large")
def _render_new_project_dialog():
    project_name = st.text_input(
        "Project name", key="new_project_name_input",
    )
    include_pyrolite = st.checkbox(
        "Include built-in Pyrolite reference dataset",
        value=False,
        key="new_project_include_pyrolite",
    )
    backup_acknowledged = _render_project_backup_safeguard("new_project")
    st.caption("Creating a new project clears the current session’s datasets and saved plots.")
    create_col, cancel_col = st.columns(2, gap="small")
    with create_col:
        create_clicked = st.button(
            "Create project", type="primary", key="new_project_confirm",
            width="stretch", disabled=not backup_acknowledged,
        )
    with cancel_col:
        cancel_clicked = st.button("Cancel", key="new_project_cancel", width="stretch")
    if cancel_clicked:
        st.session_state.pop("_show_new_project_dialog", None)
        st.rerun()
    if create_clicked:
        if not project_name.strip():
            st.error("Enter a project name.")
            return
        create_new_project()
        st.session_state["project_name"] = project_name.strip()
        if include_pyrolite:
            include_builtin_pyrolite_reference_dataset()
        st.session_state["_project_workspace_tab_default"] = "Dataset overview"
        st.session_state["_project_workspace_tabs_generation"] = int(
            st.session_state.get("_project_workspace_tabs_generation", 0)
        ) + 1
        st.session_state.pop("_show_new_project_dialog", None)
        st.rerun()


def _open_new_project_dialog():
    st.session_state["new_project_name_input"] = "DataDive project"
    st.session_state["new_project_include_pyrolite"] = False
    st.session_state["new_project_backup_ack"] = False
    st.session_state.pop("new_project_saved_notice", None)
    st.session_state["_show_new_project_dialog"] = True


def _render_project_backup_safeguard(key_prefix: str) -> bool:
    st.markdown("**Protect the current project before continuing**")
    st.caption("Save it on this computer or download a ZIP backup before replacing the current session.")
    current_name = str(st.session_state.get("project_name", "DataDive project") or "DataDive project").strip()
    current_backup = serialize_workspace(project_name=current_name)
    save_col, download_col = st.columns(2, gap="small")
    with save_col:
        if hosted:
            st.button("💾 Save current project", key=f"{key_prefix}_save_current", disabled=True, width="stretch")
            st.caption("Local saving is unavailable in hosted sessions.")
        elif st.button("💾 Save current project", key=f"{key_prefix}_save_current", width="stretch"):
            try:
                path = save_workspace_locally(current_backup, current_name)
                st.session_state[f"{key_prefix}_saved_notice"] = f"Current project saved to {path}."
            except Exception as exc:
                st.error(f"Could not save current project: {exc}")
    with download_col:
        st.download_button(
            "⬇️ Download current project",
            data=current_backup,
            file_name=project_archive_filename(current_name),
            mime="application/zip",
            key=f"{key_prefix}_download_current",
            width="stretch",
        )
    saved_notice = st.session_state.get(f"{key_prefix}_saved_notice")
    if saved_notice:
        st.success(saved_notice)
    return st.checkbox(
        "I have saved or downloaded a backup, or I don’t need one",
        key=f"{key_prefix}_backup_ack",
    )


def _open_project_load():
    st.session_state["project_load_backup_ack"] = False
    st.session_state["project_page_confirm_restore"] = False
    st.session_state.pop("project_load_saved_notice", None)
    st.session_state["_show_project_load"] = True


@st.dialog("Save project", width="small")
def _render_project_save_dialog():
    project_name = st.text_input(
        "Project name",
        key="project_save_dialog_name",
    ).strip()
    backup_data = serialize_workspace(project_name=project_name) if project_name else None
    save_col, download_col, close_col = st.columns(3, gap="small")
    with save_col:
        save_clicked = st.button(
            "💾 Save project", type="primary", key="project_save_dialog_save",
            width="stretch", disabled=not project_name,
        )
    with download_col:
        st.download_button(
            "⬇️ Download backup",
            data=backup_data or b"",
            file_name=project_archive_filename(project_name or "DataDive project"),
            mime="application/zip",
            key="project_save_dialog_download",
            width="stretch",
            disabled=not project_name,
        )
    with close_col:
        close_clicked = st.button("Close", key="project_save_dialog_close", width="stretch")
    if close_clicked:
        st.session_state.pop("_show_project_save_dialog", None)
        st.rerun()
    if save_clicked:
        try:
            st.session_state["project_name"] = project_name
            st.session_state["_workspace_backup_download"] = backup_data
            if hosted:
                notice = "Project backup is ready to download."
            else:
                saved_path = save_workspace_locally(backup_data, project_name)
                notice = f"Project saved to {saved_path}."
            st.session_state["_project_save_dialog_notice"] = notice
        except Exception as exc:
            st.error(f"Could not save project: {exc}")
    notice = st.session_state.get("_project_save_dialog_notice")
    if notice:
        st.success(notice)


render_sidebar_navigation()
st.title("📁 Project workspace")
render_page_intro(
    "A project contains your datasets and saved plots. Save it on this computer or download a backup to move it elsewhere."
)

hosted = is_ephemeral_hosted_mode()
if st.session_state.get("workspace_load_error"):
    st.warning(f"Saved project could not be loaded: {st.session_state.pop('workspace_load_error')}")

pending_name = st.session_state.pop("_pending_project_name", None)
if pending_name:
    st.session_state["project_name"] = pending_name

sidebar_action = st.session_state.pop("_project_sidebar_action", None)
if sidebar_action == "new":
    _open_new_project_dialog()
elif sidebar_action == "save":
    st.session_state["project_save_dialog_name"] = st.session_state.get("project_name", "DataDive project")
    st.session_state.pop("_project_save_dialog_notice", None)
    st.session_state["_show_project_save_dialog"] = True
elif sidebar_action == "load":
    _open_project_load()
elif sidebar_action == "add_dataset":
    st.session_state["_show_project_add_choice"] = True

actions = st.columns(3, gap="small")
with actions[0]:
    if st.button("✨ New project", key="project_page_create", width="stretch"):
        _open_new_project_dialog()
with actions[1]:
    if st.button("💾 Save", type="primary", key="project_page_save", width="stretch"):
        st.session_state["project_save_dialog_name"] = st.session_state.get("project_name", "DataDive project")
        st.session_state.pop("_project_save_dialog_notice", None)
        st.session_state["_show_project_save_dialog"] = True
with actions[2]:
    if st.button("📥 Load", key="project_page_show_load", width="stretch"):
        if st.session_state.get("_show_project_load", False):
            st.session_state.pop("_show_project_load", None)
        else:
            _open_project_load()

st.session_state.library_persistence_mode = None
project_tab_generation = int(st.session_state.get("_project_workspace_tabs_generation", 0))
project_tab_default = st.session_state.pop("_project_workspace_tab_default", "Dataset overview")
dataset_tab, database_tab = st.tabs(
    ["Dataset overview", "Database navigation"],
    default=project_tab_default,
    key=f"project_workspace_tabs_{project_tab_generation}",
)
dataset_added_notice = st.session_state.pop("_project_dataset_added_notice", None)
if dataset_added_notice:
    st.success(dataset_added_notice)
with dataset_tab:
    render_dataset_library(show_management_links=True)
with database_tab:
    render_project_database_navigation()

if st.session_state.get("_show_project_load"):
    with st.container(border=True):
        backup_acknowledged = _render_project_backup_safeguard("project_load")
        st.caption("Choose a ZIP backup to restore its datasets and saved plots into this session.")
        uploaded_workspace = st.file_uploader(
            "Project backup (.zip)",
            type=["zip"],
            key="project_page_workspace_upload",
        )
        replace_workspace = st.checkbox(
            "Replace the current project",
            key="project_page_confirm_restore",
            help="The backup replaces this session’s datasets and saved plots.",
        )
        load_col, close_col = st.columns(2, gap="small")
        with load_col:
            if st.button(
                "Load project",
                type="primary",
                disabled=uploaded_workspace is None or not replace_workspace or not backup_acknowledged,
                key="project_page_restore",
                width="stretch",
            ):
                try:
                    restored_plots = restore_workspace_archive(uploaded_workspace.getvalue())
                    st.success(f"Loaded the datasets and {restored_plots} saved plots.")
                    st.session_state.pop("_workspace_backup_download", None)
                    st.session_state.pop("_show_project_load", None)
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not load project: {exc}")
        with close_col:
            if st.button("Close", key="project_page_close_load", width="stretch"):
                st.session_state.pop("_show_project_load", None)
                st.rerun()

if st.session_state.get("_show_new_project_dialog"):
    _render_new_project_dialog()
if st.session_state.get("_show_project_save_dialog"):
    _render_project_save_dialog()
