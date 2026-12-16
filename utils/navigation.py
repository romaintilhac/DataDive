"""Explicit, grouped navigation for every DataDive page."""

from base64 import b64encode
from html import escape
import inspect
from pathlib import Path

import streamlit as st
from streamlit.components.v1 import html as components_html
from utils.dataset_registry import save_dataset_library_locally
from utils.workspace import (
    load_local_workspace_gallery,
    restore_workspace_archive,
    save_workspace_locally,
    serialize_workspace,
)
from utils.deployment import is_ephemeral_hosted_mode


IMPORT_COLOR = "#123B63"
PROCESS_COLOR = "#078579"
VISUALIZE_COLOR = "#D99219"

_WORKFLOW_NEXT_STEPS = {
    1: ("Continue to Module 2: Online search", "pages/2_Online_Search.py", IMPORT_COLOR),
    2: ("Continue to Module 3: Manage library", "pages/3_Database_Handling.py", IMPORT_COLOR),
    3: ("Continue to Module 4: Data mapping", "pages/4_Data_Mapping.py", PROCESS_COLOR),
    4: ("Continue to Module 5: Data processing", "pages/5_Data_Processing_and_Validation.py", PROCESS_COLOR),
    5: ("Continue to Module 6: Data query", "pages/6_Data_Query.py", PROCESS_COLOR),
    6: ("Continue to Module 7: Plots & diagrams", "pages/7_Visualizations.py", VISUALIZE_COLOR),
    7: ("Continue to Module 8: Plot gallery", "pages/8_Plot_Gallery.py", VISUALIZE_COLOR),
    8: ("Continue to Module 9: Statistical analysis", "pages/8_Statistical_Analysis.py", VISUALIZE_COLOR),
    9: ("Continue to Home", "pages/0_Home.py", VISUALIZE_COLOR),
}


def render_workflow_continue(step: int, *, completed: bool):
    """Show a color-coded Continue button, disabled until the step is complete."""
    label, destination, color = _WORKFLOW_NEXT_STEPS[step]
    st.divider()
    st.markdown(
        f"""<style>
        .st-key-workflow_continue button:not(:disabled) {{
            background-color: {color}; border-color: {color}; color: #fff;
        }}
        .st-key-workflow_continue button:not(:disabled):hover {{
            filter: brightness(.9); border-color: {color}; color: #fff;
        }}
        .st-key-workflow_continue button:disabled {{
            background-color: #e4e7eb; border-color: #c8cdd3; color: #7a828b; opacity: 1;
        }}
        </style>""",
        unsafe_allow_html=True,
    )
    if st.button(label, type="primary", disabled=not completed, key="workflow_continue", use_container_width=True):
        st.switch_page(destination)


def mark_workflow_step_complete(step: int):
    """Record completion of a step that has an explicit save or commit action."""
    completed = set(st.session_state.get("workflow_completed_steps", []))
    completed.add(step)
    st.session_state.workflow_completed_steps = sorted(completed)


def render_page_intro(text: str):
    """Render a clear page purpose below the page title."""
    st.markdown(
        '<div style="font-size:1.28rem;line-height:1.45;font-weight:450;'
        'max-width:1450px;margin:0 0 1.35rem;color:#35495b;">'
        f"{escape(text)}"
        "</div>",
        unsafe_allow_html=True,
    )


def render_section_description(text: str):
    """Render compact, consistent helper text beneath section headings."""
    st.markdown(
        '<div style="font-size:1rem;line-height:1.45;font-weight:400;'
        'max-width:1450px;margin:0 0 .75rem;color:#526477;">'
        f"{escape(text)}"
        "</div>",
        unsafe_allow_html=True,
    )


def render_sidebar_navigation():
    caller_file = inspect.currentframe().f_back.f_globals.get("__file__", "")
    current_page = Path(caller_file).stem
    st.markdown(
        """
        <style>
        [data-testid="stSidebar"] [data-testid="stPageLink-NavLink"] {
            font-size: 1.14rem !important;
            line-height: 1.4 !important;
        }
        [data-testid="stSidebar"] [data-testid="stPageLink-NavLink"] [data-testid="stMarkdownContainer"],
        [data-testid="stSidebar"] [data-testid="stPageLink-NavLink"] [data-testid="stMarkdownContainer"] p {
            font-size: 1.14rem !important;
            line-height: 1.4 !important;
        }
        [data-testid="stSidebar"] .st-key-sidebar_manage_library [data-testid="stExpander"] details > summary {
            background:#123B63 !important;
            color:#fff !important;
            border-radius:4px;
            padding:8px 10px;
        }
        [data-testid="stSidebar"] .st-key-sidebar_manage_library [data-testid="stExpander"] details > summary:hover {
            background:#0D2F50 !important;
        }
        [data-testid="stSidebar"] .st-key-sidebar_manage_library [data-testid="stExpander"] details > summary p,
        [data-testid="stSidebar"] .st-key-sidebar_manage_library [data-testid="stExpander"] details > summary span,
        [data-testid="stSidebar"] .st-key-sidebar_manage_library [data-testid="stExpander"] details > summary svg {
            color:#fff !important;
            fill:#fff !important;
        }
        [data-testid="stSidebar"] .st-key-sidebar_edit_actions [data-testid="stExpander"] details > summary {
            background:#078579 !important;
            color:#fff !important;
            border-radius:4px;
            padding:8px 10px;
        }
        [data-testid="stSidebar"] .st-key-sidebar_edit_actions [data-testid="stExpander"] details > summary:hover {
            background:#06675F !important;
        }
        [data-testid="stSidebar"] .st-key-sidebar_edit_actions [data-testid="stExpander"] details > summary p,
        [data-testid="stSidebar"] .st-key-sidebar_edit_actions [data-testid="stExpander"] details > summary span,
        [data-testid="stSidebar"] .st-key-sidebar_edit_actions [data-testid="stExpander"] details > summary svg {
            color:#fff !important;
            fill:#fff !important;
        }
        [data-testid="stSidebar"] .st-key-sidebar_edit_actions button {
            display:flex !important;
            justify-content:flex-start !important;
            text-align:left !important;
            width:100%;
            background:transparent !important;
            border:0 !important;
            color:#31333F !important;
            font-size:.96rem !important;
            font-weight:400 !important;
            padding:.08rem .4rem !important;
            min-height:1.8rem;
            line-height:1.2 !important;
        }
        [data-testid="stSidebar"] .st-key-sidebar_edit_actions button p {
            font-size:.96rem !important;
            line-height:1.2 !important;
            margin:0 !important;
        }
        [data-testid="stSidebar"] .st-key-sidebar_edit_actions button:hover {
            background:#e8f4f2 !important;
            color:#06675F !important;
        }
        [data-testid="stSidebar"] .st-key-sidebar_dataset_library button,
        [data-testid="stSidebar"] .st-key-sidebar_library_save button,
        [data-testid="stSidebar"] .st-key-sidebar_library_load button,
        [data-testid="stSidebar"] .st-key-sidebar_library_reset button {
            display:flex !important;
            justify-content:flex-start !important;
            text-align:left !important;
            width:100%;
            background:transparent !important;
            border:0 !important;
            color:#31333F !important;
            font-size:.96rem !important;
            font-weight:400 !important;
            padding:.08rem .4rem !important;
            min-height:1.8rem;
            line-height:1.2 !important;
        }
        [data-testid="stSidebar"] .st-key-sidebar_dataset_library button p,
        [data-testid="stSidebar"] .st-key-sidebar_library_save button p,
        [data-testid="stSidebar"] .st-key-sidebar_library_load button p,
        [data-testid="stSidebar"] .st-key-sidebar_library_reset button p {
            font-size:.96rem !important;
            line-height:1.2 !important;
            margin:0 !important;
        }
        [data-testid="stSidebar"] .st-key-sidebar_dataset_library button:hover,
        [data-testid="stSidebar"] .st-key-sidebar_library_save button:hover,
        [data-testid="stSidebar"] .st-key-sidebar_library_load button:hover,
        [data-testid="stSidebar"] .st-key-sidebar_library_reset button:hover {
            background:#f0f2f6 !important;
            color:#31333F !important;
        }
        @media (min-width: 1400px) {
            [data-testid="stMainBlockContainer"],
            section.main > div.block-container {
                width: 96vw !important;
                max-width: 2200px !important;
                padding-left: 2vw !important;
                padding-right: 2vw !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    load_local_workspace_gallery()
    with st.sidebar:
        logo_path = Path(__file__).resolve().parent.parent / "assets" / "datadive-logo.png"
        logo_data = b64encode(logo_path.read_bytes()).decode("ascii")
        st.markdown(
            f'<a href="/" target="_self" aria-label="DataDive home" style="display:block;margin:4px 0 16px;">'
            f'<img src="data:image/png;base64,{logo_data}" style="display:block;width:100%;height:auto;">'
            "</a>",
            unsafe_allow_html=True,
        )

        with st.container(key="sidebar_manage_library"):
            with st.expander("Manage library", expanded=True):
                if st.button("📚 Dataset library", key="sidebar_dataset_library", use_container_width=True):
                    st.session_state.manage_open_section = None
                    st.session_state.library_persistence_mode = None
                    st.switch_page("pages/3_Database_Handling.py")
                for label, mode in (("💾 Save library", "save"), ("📥 Load library", "load"), ("↻ Reset library", "reset")):
                    if st.button(label, key=f"sidebar_library_{mode}", use_container_width=True):
                        st.session_state.manage_open_section = None
                        st.session_state.library_persistence_mode = mode
                        st.switch_page("pages/3_Database_Handling.py")

        with st.container(key="sidebar_edit_actions"):
            with st.expander("Edit datasets", expanded=True):
                edit_actions = (
                    ("🧭 Map columns", "Map"),
                    ("✏️ Edit values", "Edit"),
                    ("🧹 Clean data", "Clean"),
                    ("📊 Calculate", "Calculate"),
                    ("🔎 Query rows", "Query"),
                )
                for label, mode in edit_actions:
                    if st.button(label, key=f"sidebar_edit_action_{mode.lower()}", use_container_width=True):
                        st.session_state.manage_edit_mode = mode
                        st.session_state.library_persistence_mode = None
                        st.switch_page("pages/4_Edit_Datasets.py")

        st.markdown(f'<div style="display:block;width:100%;box-sizing:border-box;background:{VISUALIZE_COLOR};color:#fff;padding:8px 10px;margin:22px 0 8px;border-radius:4px;font-weight:700;">Visualize</div>', unsafe_allow_html=True)
        st.page_link("pages/7_Visualizations.py", label="Plots & diagrams", icon="📊")
        st.page_link("pages/8_Plot_Gallery.py", label="Plot gallery", icon="🗂️")
        st.page_link("pages/8_Statistical_Analysis.py", label="Statistical analysis", icon="📈")

        st.markdown('<div style="display:block;width:100%;box-sizing:border-box;background:#64758A;color:#fff;padding:8px 10px;margin:24px 0 8px;border-radius:4px;font-weight:700;">Documentation</div>', unsafe_allow_html=True)
        st.page_link("pages/10_User_Guide.py", label="User guide", icon="📘")
        st.page_link("pages/9_Teaching_Example.py", label="Teaching example", icon="🎓")

        st.divider()
        with st.expander("Workspace", expanded=False):
            hosted = is_ephemeral_hosted_mode()
            st.caption(
                "This hosted session cannot write shared workspace files. Download a backup to keep your plots and datasets."
                if hosted else "Save the plot gallery and dataset library on this computer and prepare a backup."
            )
            if st.session_state.get("workspace_load_error"):
                st.warning(f"Saved workspace could not be restored: {st.session_state.pop('workspace_load_error')}")

            if st.button("Save workspace", use_container_width=True, key="sidebar_save_workspace"):
                try:
                    backup_data = serialize_workspace()
                    st.session_state["_workspace_backup_download"] = backup_data
                    if hosted:
                        st.success("Workspace backup is ready to download.")
                    else:
                        save_dataset_library_locally()
                        saved_path = save_workspace_locally(backup_data)
                        st.success(f"Workspace saved to {saved_path}; downloadable backup is ready.")
                except Exception as exc:
                    st.error(f"Could not save workspace: {exc}")

            backup_data = st.session_state.get("_workspace_backup_download")
            if backup_data:
                st.download_button(
                    "Download workspace backup",
                    data=backup_data,
                    file_name="datadive_workspace.zip",
                    mime="application/zip",
                    use_container_width=True,
                    key="sidebar_download_workspace_backup",
                )

            uploaded_workspace = st.file_uploader(
                "Restore from backup",
                type=["zip"],
                key="sidebar_workspace_backup_upload",
            )
            replace_workspace = st.checkbox(
                "Replace current plots and library",
                key="sidebar_confirm_workspace_restore",
            )
            if st.button(
                "Restore workspace",
                use_container_width=True,
                disabled=uploaded_workspace is None or not replace_workspace,
                key="sidebar_restore_workspace",
            ):
                try:
                    restored_plots = restore_workspace_archive(uploaded_workspace.getvalue())
                    st.success(f"Restored {restored_plots} plots and the dataset library.")
                    st.session_state.pop("_workspace_backup_download", None)
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not restore workspace: {exc}")

    sidebar_script = """<script>
        const parentWindow = window.parent;
        const doc = parentWindow.document;
        const currentPage = "%CURRENT_PAGE%";
        const collapseSidebar = () => {
          const currentSidebar = doc.querySelector('[data-testid="stSidebar"]');
          const close = doc.querySelector('[data-testid="stSidebar"] button[aria-label="Collapse sidebar"]');
          if (close && currentSidebar && currentSidebar.getBoundingClientRect().width > 100) close.click();
        };
        if (doc.body && !doc.body.dataset.datadiveSidebarLoadHandled) {
          doc.body.dataset.datadiveSidebarLoadHandled = "true";
          parentWindow.setTimeout(collapseSidebar, 0);
        }
        const sidebar = doc.querySelector('[data-testid="stSidebar"]');
        if (sidebar) sidebar.dataset.datadiveCurrentPage = currentPage;
        if (sidebar && !sidebar.dataset.autoHideOnAction) {
          sidebar.dataset.autoHideOnAction = "true";
          sidebar.addEventListener("click", (event) => {
            const action = event.target.closest("a, button");
            if (!action || action.getAttribute("aria-expanded") !== null) return;
            if (action.matches('[aria-label="Collapse sidebar"], [aria-label="Expand sidebar"]')) return;
            const page = sidebar.dataset.datadiveCurrentPage;
            const samePageButton = (
              (page === "3_Database_Handling" && action.closest(".st-key-sidebar_dataset_library")) ||
              (page === "4_Edit_Datasets" && action.closest(".st-key-sidebar_edit_datasets"))
            );
            if (samePageButton || action.matches('a[aria-current="page"]')) {
              event.preventDefault();
              event.stopImmediatePropagation();
              collapseSidebar();
              return;
            }
            parentWindow.setTimeout(collapseSidebar, 0);
          }, true);
        }
        </script>""".replace("%CURRENT_PAGE%", current_page)
    components_html(
        sidebar_script,
        height=0,
        scrolling=False,
    )
