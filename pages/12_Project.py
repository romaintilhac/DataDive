import streamlit as st

from utils.deployment import is_ephemeral_hosted_mode
from utils.navigation import render_sidebar_navigation
from utils.workspace import (
    create_new_project,
    project_archive_filename,
    restore_workspace_archive,
    save_workspace_locally,
    serialize_workspace,
)
from utils.dataset_library_ui import render_dataset_library
from utils.project_database_ui import render_project_database_navigation
from utils.plot_formatting import render_plotly_chart
from utils.dataset_registry import include_builtin_pyrolite_reference_dataset
from utils.builtin_hfnd import include_builtin_hfnd_database


def _builtin_project_content_actions():
    return {
        "Dataset · Pyrolite reference compositions": include_builtin_pyrolite_reference_dataset,
        "Relational database · Global Hf–Nd isotope database — Tilhac et al. (2022)": include_builtin_hfnd_database,
    }


def _finish_new_project(project_name, included_content):
    create_new_project()
    st.session_state["project_name"] = project_name
    actions = _builtin_project_content_actions()
    for content_name in included_content:
        actions[content_name]()
    st.session_state["_project_workspace_tab_default"] = "Dataset overview"
    st.session_state["_project_workspace_tabs_generation"] = int(
        st.session_state.get("_project_workspace_tabs_generation", 0)
    ) + 1
    st.session_state.pop("_show_new_project_dialog", None)


@st.dialog("New project", width="large")
def _render_new_project_dialog():
    project_name = st.text_input(
        "Project name", key="new_project_name_input",
    )
    built_in_content = _builtin_project_content_actions()
    included_content = st.multiselect(
        "Optional built-in content",
        options=list(built_in_content),
        default=[],
        key="new_project_builtin_content",
        help="Choose any bundled datasets or databases to include. More options can be added here later.",
    )
    st.markdown("**Save the current project before proceeding?**")
    session_is_hosted = is_ephemeral_hosted_mode()
    save_col, proceed_col, cancel_col = st.columns(3, gap="small")
    with save_col:
        if session_is_hosted:
            current_name = st.session_state.get("project_name", "DataDive project")
            st.download_button(
                "⬇️ Download & create",
                data=serialize_workspace(project_name=current_name),
                file_name=project_archive_filename(current_name),
                mime="application/zip",
                key="new_project_download_and_create",
                width="stretch",
                disabled=not project_name.strip(),
                on_click=_finish_new_project,
                args=(project_name.strip(), included_content),
            )
            save_clicked = False
        else:
            save_clicked = st.button(
                "Save & create", type="primary", key="new_project_save_and_create",
                width="stretch", disabled=not project_name.strip(),
            )
    with proceed_col:
        create_clicked = st.button(
            "Create without saving", key="new_project_confirm", width="stretch",
            disabled=not project_name.strip(),
        )
    with cancel_col:
        cancel_clicked = st.button("Cancel", key="new_project_cancel", width="stretch")
    if cancel_clicked:
        st.session_state.pop("_show_new_project_dialog", None)
        st.rerun()
    if save_clicked:
        current_name = st.session_state.get("project_name", "DataDive project")
        try:
            save_workspace_locally(serialize_workspace(project_name=current_name), current_name)
        except Exception as exc:
            st.error(f"Could not save the current project: {exc}")
            return
    if save_clicked or create_clicked:
        _finish_new_project(project_name.strip(), included_content)
        st.rerun()


def _open_new_project_dialog():
    st.session_state["_show_project_save_dialog"] = False
    st.session_state["_show_project_load"] = False
    st.session_state["_show_project_add_choice"] = False
    st.session_state["new_project_name_input"] = "DataDive project"
    st.session_state["new_project_builtin_content"] = []
    st.session_state["_show_new_project_dialog"] = True


def _open_project_save_dialog():
    st.session_state["_show_new_project_dialog"] = False
    st.session_state["_show_project_load"] = False
    st.session_state["_show_project_add_choice"] = False
    st.session_state["project_save_dialog_name"] = st.session_state.get("project_name", "DataDive project")
    st.session_state.pop("_project_save_dialog_notice", None)
    st.session_state["_show_project_save_dialog"] = True


def _open_project_load():
    st.session_state["_show_new_project_dialog"] = False
    st.session_state["_show_project_save_dialog"] = False
    st.session_state["_show_project_add_choice"] = False
    st.session_state["_show_project_load"] = True


@st.dialog("Save project", width="medium")
def _render_project_save_dialog():
    hosted = is_ephemeral_hosted_mode()
    project_name = st.text_input(
        "Project name",
        key="project_save_dialog_name",
    ).strip()
    backup_data = serialize_workspace(project_name=project_name) if project_name else None
    if hosted:
        st.warning("Hosted sessions are temporary. Download this project ZIP to keep its datasets and plots.")
        download_col, close_col = st.columns(2, gap="small")
        with download_col:
            st.download_button(
                "⬇️ Download project", data=backup_data or b"",
                file_name=project_archive_filename(project_name or "DataDive project"),
                mime="application/zip", key="project_save_dialog_download",
                width="stretch", disabled=not project_name,
            )
        with close_col:
            close_clicked = st.button("Close", key="project_save_dialog_close", width="stretch")
        save_clicked = False
    else:
        st.info("Save stores this project on your computer and reloads it on your next local run. Download a backup to move or share it.")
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
            saved_path = save_workspace_locally(backup_data, project_name)
            notice = f"Project saved on this computer. DataDive will reload it on your next local run. ({saved_path})"
            st.session_state["_project_save_dialog_notice"] = notice
        except Exception as exc:
            st.error(f"Could not save project: {exc}")
    notice = st.session_state.get("_project_save_dialog_notice")
    if notice:
        st.success(notice)


render_sidebar_navigation()

hosted = is_ephemeral_hosted_mode()
if st.session_state.get("workspace_load_error"):
    st.warning(f"Saved project could not be loaded: {st.session_state.pop('workspace_load_error')}")

pending_name = st.session_state.pop("_pending_project_name", None)
if pending_name:
    st.session_state["project_name"] = pending_name
st.session_state.setdefault("project_name", "DataDive project")

sidebar_action = st.session_state.pop("_project_sidebar_action", None)
if sidebar_action == "new":
    _open_new_project_dialog()
elif sidebar_action == "save":
    _open_project_save_dialog()
elif sidebar_action == "load":
    _open_project_load()
elif sidebar_action == "add_dataset":
    st.session_state["_show_new_project_dialog"] = False
    st.session_state["_show_project_save_dialog"] = False
    st.session_state["_show_project_load"] = False
    st.session_state["_show_project_add_choice"] = True

title_col, actions_col = st.columns([3.2, 2.3], vertical_alignment="center")
with title_col:
    st.title("📁 Project workspace")
with actions_col:
    with st.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center", gap="small"):
        if st.button("✨ New project", key="project_page_create", width="content"):
            _open_new_project_dialog()
        if st.button("💾 Save", type="primary", key="project_page_save", width="content"):
            _open_project_save_dialog()
        if st.button("📥 Load", key="project_page_show_load", width="content"):
            if st.session_state.get("_show_project_load", False):
                st.session_state.pop("_show_project_load", None)
            else:
                _open_project_load()

st.session_state.library_persistence_mode = None
project_tab_generation = int(st.session_state.get("_project_workspace_tabs_generation", 0))
project_tab_default = st.session_state.pop("_project_workspace_tab_default", "Dataset overview")
dataset_tab, database_tab, plot_gallery_tab = st.tabs(
    ["Dataset overview", "Database navigation", "Plot gallery"],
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
with plot_gallery_tab:
    visual_plots = st.session_state.get("visual_plot_registry", {})
    batch_plots = st.session_state.get("batch_plot_registry", {})
    plot_entries = [
        ("visual", name, figure) for name, figure in visual_plots.items()
    ] + [
        ("batch", name, figure) for name, figure in batch_plots.items()
    ]
    if not plot_entries:
        st.info("No saved plots yet. Create plots in Visualize and they will appear here.")
        st.page_link("pages/7_Visualizations.py", label="Open Visualizations", icon="📊")
    else:
        st.caption(f"{len(plot_entries)} plot(s) in this project. Open one in its plotting workspace to edit it.")
        for index, (plot_kind, plot_name, figure) in enumerate(plot_entries):
            with st.container(border=True):
                title_col, edit_col = st.columns([4, 1.4], vertical_alignment="center")
                with title_col:
                    st.markdown(f"**{plot_name}**")
                    st.caption("Batch plot" if plot_kind == "batch" else "Plot")
                with edit_col:
                    if st.button(
                        "Edit plot ↗",
                        key=f"project_gallery_edit_{plot_kind}_{index}",
                        width="stretch",
                    ):
                        if plot_kind == "batch":
                            st.session_state["batch_plot_target"] = plot_name
                            st.session_state["latest_batch_plot_name"] = plot_name
                            st.switch_page("pages/8_Batch_Plotting.py")
                        else:
                            st.session_state["visual_plot_target"] = plot_name
                            st.session_state["latest_plot_name"] = plot_name
                            st.switch_page("pages/7_Visualizations.py")
                render_plotly_chart(
                    figure,
                    width="stretch",
                    key=f"project_gallery_preview_{plot_kind}_{index}",
                )

if st.session_state.get("_show_project_load"):
    with st.container(border=True):
        st.caption("Choose a ZIP backup to restore its datasets and saved plots into this session.")
        uploaded_workspace = st.file_uploader(
            "Project backup (.zip)",
            type=["zip"],
            key="project_page_workspace_upload",
        )
        if uploaded_workspace is not None:
            st.markdown("**Save the current project before proceeding?**")
            hosted_load = is_ephemeral_hosted_mode()
            if hosted_load:
                current_name = st.session_state.get("project_name", "DataDive project")
                st.download_button(
                    "⬇️ Download current project first",
                    data=serialize_workspace(project_name=current_name),
                    file_name=project_archive_filename(current_name),
                    mime="application/zip",
                    key="project_load_download_current",
                    width="stretch",
                )
            save_col, load_col, cancel_col = st.columns(3, gap="small")
            with save_col:
                save_and_load = st.button(
                    "Save & load", type="primary", key="project_page_save_and_restore",
                    width="stretch", disabled=hosted_load,
                )
            with load_col:
                load_without_save = st.button(
                    "Load without saving", key="project_page_restore", width="stretch",
                )
            with cancel_col:
                cancel_load = st.button("Cancel", key="project_page_close_load", width="stretch")
            if cancel_load:
                st.session_state.pop("_show_project_load", None)
                st.rerun()
            if save_and_load or load_without_save:
                try:
                    if save_and_load:
                        current_name = st.session_state.get("project_name", "DataDive project")
                        save_workspace_locally(serialize_workspace(project_name=current_name), current_name)
                    restored_plots = restore_workspace_archive(uploaded_workspace.getvalue())
                    st.success(f"Loaded the datasets and {restored_plots} saved plots.")
                    st.session_state.pop("_workspace_backup_download", None)
                    st.session_state.pop("_show_project_load", None)
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not load project: {exc}")

if st.session_state.get("_show_new_project_dialog"):
    _render_new_project_dialog()
if st.session_state.get("_show_project_save_dialog"):
    _render_project_save_dialog()
