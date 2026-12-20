"""Explicit, grouped navigation for every DataDive page."""

from base64 import b64encode
from html import escape
import inspect
from pathlib import Path

import streamlit as st
from utils.deployment import is_ephemeral_hosted_mode
from utils.workspace import load_local_workspace_gallery


IMPORT_COLOR = "#123B63"
PROCESS_COLOR = "#078579"
VISUALIZE_COLOR = "#D99219"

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


def render_powered_badge(label: str, url: str, kind: str):
    """Show a consistent one-line powered badge with only its help link clickable."""
    if kind not in {"geopackage", "pyrolite"}:
        raise ValueError(f"Unsupported powered badge style: {kind}")
    st.markdown(
        f'<div class="datadive-powered-badge datadive-powered-{kind}">'
        f'<span>{escape(label)}</span>'
        f'<a href="{escape(url, quote=True)}" target="_blank" rel="noopener">Learn more ↗</a>'
        "</div>",
        unsafe_allow_html=True,
    )


def render_sidebar_navigation():
    caller_file = inspect.currentframe().f_back.f_globals.get("__file__", "")
    current_page = Path(caller_file).stem
    previous_page = st.session_state.get("_datadive_last_page")
    if current_page == "12_Project" and previous_page != current_page:
        st.session_state["_project_workspace_tabs_generation"] = int(
            st.session_state.get("_project_workspace_tabs_generation", 0)
        ) + 1
        st.session_state["_project_workspace_tab_default"] = "Dataset overview"
        # Clear project dialogs left open while navigating away. Preserve only
        # the dialog explicitly requested by a sidebar action on this route.
        sidebar_action = st.session_state.get("_project_sidebar_action")
        if sidebar_action != "add_dataset":
            st.session_state["_show_project_add_choice"] = False
        if sidebar_action != "new":
            st.session_state["_show_new_project_dialog"] = False
        if sidebar_action != "save":
            st.session_state["_show_project_save_dialog"] = False
        if sidebar_action != "load":
            st.session_state["_show_project_load"] = False
    st.session_state["_datadive_last_page"] = current_page
    if is_ephemeral_hosted_mode():
        with st.container(key="hosted-session-notice"):
            st.warning(
                "Hosted session: download a project backup before leaving to keep your datasets and plots. "
                "[Run DataDive locally](https://github.com/romaintilhac/DataDive) to save and resume "
                "projects on your computer."
            )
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
        .datadive-powered-badge {
            display:inline-flex;
            align-items:center;
            gap:.35rem;
            padding:.22rem .55rem;
            border:1px solid;
            border-radius:999px;
            font-size:.84rem;
            font-weight:600;
            color:#526778;
            margin:.05rem 0 .7rem;
            white-space:nowrap;
        }
        .datadive-powered-geopackage {border-color:#c5d6e5;background:#edf4fa;}
        .datadive-powered-pyrolite {border-color:#b8ddd3;background:#eaf5f2;}
        .datadive-powered-badge a {font-size:.82rem;font-weight:700;color:#123b63;text-decoration:underline;}
        .datadive-powered-badge a:hover {color:#06675f;}
        [data-testid="stMain"] button[kind="primary"],
        [data-testid="stMain"] button[data-testid="baseButton-primary"],
        [data-testid="stSidebar"] button[kind="primary"],
        [data-testid="stSidebar"] button[data-testid="baseButton-primary"] {
            background:#078579 !important;
            border-color:#078579 !important;
            color:#fff !important;
        }
        [data-testid="stMain"] button[kind="primary"]:hover:not(:disabled),
        [data-testid="stMain"] button[data-testid="baseButton-primary"]:hover:not(:disabled),
        [data-testid="stSidebar"] button[kind="primary"]:hover:not(:disabled),
        [data-testid="stSidebar"] button[data-testid="baseButton-primary"]:hover:not(:disabled) {
            background:#06675f !important;
            border-color:#06675f !important;
            color:#fff !important;
        }
        [data-testid="stMain"] button[kind="primary"]:disabled,
        [data-testid="stMain"] button[data-testid="baseButton-primary"]:disabled,
        [data-testid="stSidebar"] button[kind="primary"]:disabled,
        [data-testid="stSidebar"] button[data-testid="baseButton-primary"]:disabled {
            background:#e4e7eb !important;
            border-color:#c8cdd3 !important;
            color:#7a828b !important;
            opacity:1 !important;
        }
        [data-testid="stMainBlockContainer"],
        section.main > div.block-container {
            padding-top:.25rem !important;
            padding-bottom:3.5rem !important;
        }
        [data-testid="stMain"] .st-key-hosted-session-notice {
            position:sticky;
            top:3.5rem;
            z-index:10000;
        }
        .datadive-global-footer {
            position:fixed;
            right:1rem;
            bottom:.5rem;
            z-index:9999;
            max-width:calc(100vw - 2rem);
            padding:.45rem .75rem;
            border:1px solid rgba(120,130,140,.18);
            border-radius:.5rem;
            background:rgba(255,255,255,.96);
            box-shadow:0 2px 10px rgba(20,35,50,.08);
            color:#536273;
            font-size:.78rem;
            line-height:1.35;
            text-align:right;
        }
        .datadive-global-footer a { color:#123B63; text-decoration:none; }
        .datadive-global-footer a:hover { text-decoration:underline; }
        @media (max-width:700px) {
            .datadive-global-footer { left:.5rem; right:.5rem; text-align:center; font-size:.72rem; }
        }
        [data-testid="stSidebar"] .st-key-sidebar-project-group [data-testid="stExpander"] details > summary {
            background:#D99219 !important;
            color:#fff !important;
            border:0 !important;
            border-radius:4px !important;
            padding:8px 10px !important;
            min-height:2.3rem;
            box-sizing:border-box;
            font-weight:700 !important;
        }
        [data-testid="stSidebar"] .st-key-sidebar-project-group [data-testid="stExpander"] details > summary:hover {
            background:#C47E12 !important;
        }
        [data-testid="stSidebar"] .st-key-sidebar-project-group [data-testid="stExpander"] details > summary p,
        [data-testid="stSidebar"] .st-key-sidebar-project-group [data-testid="stExpander"] details > summary span,
        [data-testid="stSidebar"] .st-key-sidebar-project-group [data-testid="stExpander"] details > summary svg {
            color:#fff !important;
            fill:#fff !important;
            font-weight:700 !important;
        }
        [data-testid="stSidebar"] .st-key-sidebar-datasets-group [data-testid="stExpander"] details > summary {
            background:#123B63 !important;
            color:#fff !important;
            border:0 !important;
            border-radius:4px !important;
            padding:8px 10px !important;
            min-height:2.3rem;
            box-sizing:border-box;
            font-weight:700 !important;
        }
        [data-testid="stSidebar"] .st-key-sidebar-datasets-group [data-testid="stExpander"] details > summary:hover {
            background:#0D2F50 !important;
        }
        [data-testid="stSidebar"] .st-key-sidebar-datasets-group [data-testid="stExpander"] details > summary p,
        [data-testid="stSidebar"] .st-key-sidebar-datasets-group [data-testid="stExpander"] details > summary span,
        [data-testid="stSidebar"] .st-key-sidebar-datasets-group [data-testid="stExpander"] details > summary svg {
            color:#fff !important;
            fill:#fff !important;
            font-weight:700 !important;
        }
        [data-testid="stSidebar"] .st-key-sidebar_edit_actions [data-testid="stExpander"] details > summary {
            background:#078579 !important;
            color:#fff !important;
            border:0 !important;
            border-radius:4px !important;
            padding:8px 10px !important;
            min-height:2.3rem;
            box-sizing:border-box;
            font-weight:700 !important;
        }
        [data-testid="stSidebar"] .st-key-sidebar-datasets-group [data-testid="stExpander"],
        [data-testid="stSidebar"] .st-key-sidebar-project-group [data-testid="stExpander"],
        [data-testid="stSidebar"] .st-key-sidebar_edit_actions [data-testid="stExpander"],
        [data-testid="stSidebar"] .st-key-sidebar-visualize-group [data-testid="stExpander"],
        [data-testid="stSidebar"] .st-key-sidebar-documentation-group [data-testid="stExpander"] {
            margin-bottom:.5rem;
        }
        [data-testid="stSidebar"] .st-key-sidebar_edit_actions [data-testid="stExpander"] details > summary:hover {
            background:#06675F !important;
        }
        [data-testid="stSidebar"] .st-key-sidebar_edit_actions [data-testid="stExpander"] details > summary p,
        [data-testid="stSidebar"] .st-key-sidebar_edit_actions [data-testid="stExpander"] details > summary span,
        [data-testid="stSidebar"] .st-key-sidebar_edit_actions [data-testid="stExpander"] details > summary svg {
            color:#fff !important;
            fill:#fff !important;
            font-weight:700 !important;
        }
        [data-testid="stSidebar"] .st-key-sidebar-datasets-group [data-testid="stExpander"] [data-testid="stVerticalBlock"],
        [data-testid="stSidebar"] .st-key-sidebar-project-group [data-testid="stExpander"] [data-testid="stVerticalBlock"],
        [data-testid="stSidebar"] .st-key-sidebar_edit_actions [data-testid="stExpander"] [data-testid="stVerticalBlock"] {
            gap:.5rem !important;
        }
        [data-testid="stSidebar"] .st-key-sidebar-datasets-group [data-testid="stExpander"] [data-testid="stButton"] button,
        [data-testid="stSidebar"] .st-key-sidebar-project-group [data-testid="stExpander"] [data-testid="stButton"] button,
        [data-testid="stSidebar"] .st-key-sidebar_edit_actions [data-testid="stExpander"] [data-testid="stButton"] button {
            display:flex !important;
            justify-content:flex-start !important;
            text-align:left !important;
            width:100%;
            background:transparent !important;
            border:0 !important;
            color:#31333F !important;
            font-size:1.14rem !important;
            font-weight:400 !important;
            padding:0 .5rem !important;
            min-height:1.6rem !important;
            height:1.6rem !important;
            line-height:1.4 !important;
        }
        [data-testid="stSidebar"] .st-key-sidebar-datasets-group [data-testid="stExpander"] [data-testid="stButton"] button > div,
        [data-testid="stSidebar"] .st-key-sidebar-project-group [data-testid="stExpander"] [data-testid="stButton"] button > div,
        [data-testid="stSidebar"] .st-key-sidebar_edit_actions [data-testid="stExpander"] [data-testid="stButton"] button > div,
        [data-testid="stSidebar"] .st-key-sidebar-datasets-group [data-testid="stExpander"] [data-testid="stButton"] button > div > span,
        [data-testid="stSidebar"] .st-key-sidebar-project-group [data-testid="stExpander"] [data-testid="stButton"] button > div > span,
        [data-testid="stSidebar"] .st-key-sidebar_edit_actions [data-testid="stExpander"] [data-testid="stButton"] button > div > span {
            justify-content:flex-start !important;
            width:100% !important;
        }
        [data-testid="stSidebar"] .st-key-sidebar-datasets-group [data-testid="stExpander"] [data-testid="stButton"] button p,
        [data-testid="stSidebar"] .st-key-sidebar-project-group [data-testid="stExpander"] [data-testid="stButton"] button p,
        [data-testid="stSidebar"] .st-key-sidebar_edit_actions [data-testid="stExpander"] [data-testid="stButton"] button p {
            font-size:1.14rem !important;
            line-height:1.4 !important;
            text-align:left !important;
            width:100%;
            margin:0 !important;
        }
        [data-testid="stSidebar"] .st-key-sidebar-datasets-group [data-testid="stExpander"] [data-testid="stButton"] button:hover,
        [data-testid="stSidebar"] .st-key-sidebar-project-group [data-testid="stExpander"] [data-testid="stButton"] button:hover,
        [data-testid="stSidebar"] .st-key-sidebar_edit_actions [data-testid="stExpander"] [data-testid="stButton"] button:hover {
            background:#f0f2f6 !important;
            color:#31333F !important;
        }
        [data-testid="stSidebar"] .st-key-sidebar-visualize-group [data-testid="stExpander"] details > summary {
            background:#078579 !important;
            color:#fff !important;
            border:0 !important;
            border-radius:4px !important;
            padding:8px 10px !important;
            min-height:2.3rem;
            box-sizing:border-box;
            font-weight:700 !important;
        }
        [data-testid="stSidebar"] .st-key-sidebar-visualize-group [data-testid="stExpander"] details > summary:hover,
        [data-testid="stSidebar"] .st-key-sidebar-datasets-group [data-testid="stExpander"] details > summary:hover,
        [data-testid="stSidebar"] .st-key-sidebar-project-group [data-testid="stExpander"] details > summary:hover {
            filter:brightness(.92);
        }
        [data-testid="stSidebar"] .st-key-sidebar-visualize-group [data-testid="stExpander"] details > summary p,
        [data-testid="stSidebar"] .st-key-sidebar-visualize-group [data-testid="stExpander"] details > summary span,
        [data-testid="stSidebar"] .st-key-sidebar-visualize-group [data-testid="stExpander"] details > summary svg,
        [data-testid="stSidebar"] .st-key-sidebar-datasets-group [data-testid="stExpander"] details > summary p,
        [data-testid="stSidebar"] .st-key-sidebar-datasets-group [data-testid="stExpander"] details > summary span,
        [data-testid="stSidebar"] .st-key-sidebar-datasets-group [data-testid="stExpander"] details > summary svg {
            color:#fff !important;
            fill:#fff !important;
            font-weight:700 !important;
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
    if is_ephemeral_hosted_mode():
        st.markdown(
            """
            <style>
            [data-testid="stMainBlockContainer"] {
                padding-top:6.25rem !important;
            }
            [data-testid="stMain"] .st-key-hosted-session-notice {
                position:fixed !important;
                top:3.75rem;
                left:min(23rem, 28vw);
                right:1rem;
                z-index:10000;
            }
            @media (max-width:700px) {
                [data-testid="stMainBlockContainer"] { padding-top:7.5rem !important; }
                [data-testid="stMain"] .st-key-hosted-session-notice {
                    left:.5rem;
                    right:.5rem;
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

        with st.container(key="sidebar-project-group"):
            with st.expander("Project", expanded=True):
                if st.button("🏠 Workspace", key="sidebar_project_workspace", use_container_width=True):
                    st.session_state["_project_workspace_tab_default"] = "Dataset overview"
                    if current_page == "12_Project":
                        st.session_state["_project_workspace_tabs_generation"] = int(
                            st.session_state.get("_project_workspace_tabs_generation", 0)
                        ) + 1
                        st.rerun()
                    st.switch_page("pages/12_Project.py")
                for label, action in (("✨ New project", "new"), ("💾 Save project", "save"), ("📁 Load project", "load")):
                    if st.button(label, key=f"sidebar_project_{action}", width="stretch"):
                        st.session_state["_project_sidebar_action"] = action
                        if current_page == "12_Project":
                            st.rerun()
                        st.switch_page("pages/12_Project.py")
                if st.button("➕ Add data", key="sidebar_project_add_dataset", width="stretch"):
                    st.session_state["_project_sidebar_action"] = "add_dataset"
                    if current_page == "12_Project":
                        st.rerun()
                    st.switch_page("pages/12_Project.py")

        with st.container(key="sidebar-datasets-group"):
            with st.expander("Datasets", expanded=True):
                edit_actions = (
                    ("🧭 Map columns", "Map"),
                    ("🔎 Filter rows", "Query"),
                    ("✏️ Edit values", "Edit"),
                    ("🧹 Clean data", "Clean"),
                    ("Calculate", "Calculate"),
                )
                for label, mode in edit_actions:
                    action_icon = ":material/calculate:" if mode == "Calculate" else None
                    if st.button(label, key=f"sidebar_edit_action_{mode.lower()}", width="stretch", icon=action_icon):
                        st.session_state.manage_edit_mode = mode
                        st.session_state.library_persistence_mode = None
                        st.switch_page("pages/4_Edit_Datasets.py")

        with st.container(key="sidebar-visualize-group"):
            with st.expander("Visualize", expanded=True):
                st.page_link("pages/7_Visualizations.py", label="Plots & diagrams", icon="📊")
                st.page_link("pages/13_HfNd_Examples.py", label="Spatial distribution", icon="🌍")
                st.page_link("pages/8_Batch_Plotting.py", label="Batch plotting", icon="🧩")
                st.page_link("pages/8_Statistical_Analysis.py", label="Statistical analysis", icon="📈")

        with st.container(key="sidebar-documentation-group"):
            with st.expander("Documentation", expanded=False):
                st.page_link("pages/10_User_Guide.py", label="User guide", icon="📘")
                st.page_link("pages/9_Teaching_Example.py", label="Teaching example", icon="🎓")

    sidebar_script = """<script>
        const parentWindow = window.parent;
        const doc = parentWindow.document;
        const currentPage = "%CURRENT_PAGE%";
        const collapseSidebar = () => {
          const currentSidebar = doc.querySelector('[data-testid="stSidebar"]');
          const close = doc.querySelector(
            '[data-testid="stSidebar"] button[aria-label="Collapse sidebar"], ' +
            '[data-testid="stSidebar"] button[aria-label="Close sidebar"]'
          );
          if (close && currentSidebar && currentSidebar.getBoundingClientRect().width > 100) close.click();
        };
        const scheduleSidebarCollapse = () => {
          parentWindow.requestAnimationFrame(() => parentWindow.setTimeout(collapseSidebar, 80));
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
              scheduleSidebarCollapse();
              return;
            }
            scheduleSidebarCollapse();
          }, true);
        }
        </script>""".replace("%CURRENT_PAGE%", current_page)
    st.html(sidebar_script, unsafe_allow_javascript=True)

    # Home already has a large brand lockup. Keep a smaller, clickable logo
    # above the content on every other page for a consistent route home.
    if current_page != "0_Home":
        logo_path = Path(__file__).resolve().parent.parent / "assets" / "datadive-logo.png"
        logo_data = b64encode(logo_path.read_bytes()).decode("ascii")
        st.markdown(
            '<div style="display:flex;justify-content:flex-end;margin:0 0 .15rem;padding-top:.5rem;overflow:visible;">'
            '<a href="/" target="_self" aria-label="DataDive home" '
            'style="display:inline-block;line-height:0;background:transparent;">'
            f'<img src="data:image/png;base64,{logo_data}" alt="DataDive home" '
            'style="display:block;width:160px;max-width:100%;height:auto;background:transparent;">'
            '</a></div>',
            unsafe_allow_html=True,
        )
    st.markdown(
        '<div class="datadive-global-footer">'
        'Created by <a href="https://romaintilhac.github.io/" target="_blank">Romain Tilhac</a> · '
        'v0.7.0 · 20 December 2026 · '
        '<a href="https://github.com/romaintilhac/DataDive" target="_blank">DataDive on GitHub</a>'
        '</div>',
        unsafe_allow_html=True,
    )
