"""Explicit, grouped navigation for every DataDive page."""

from base64 import b64encode
from html import escape
import inspect
from pathlib import Path

import streamlit as st
from streamlit.components.v1 import html as components_html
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
    if is_ephemeral_hosted_mode():
        st.warning(
            "Hosted session: uploaded files are sent to and processed on the DataDive server. "
            "Your work is isolated to this session and is not saved to shared server library "
            "or workspace files. Download a library or workspace backup before the session "
            "ends. To keep files on your own computer during analysis, run DataDive locally."
        )
    st.markdown(
        """
        <style>
        [data-testid="stSidebar"] [data-testid="stPageLink-NavLink"] {
            font-size: 1.14rem !important;
            line-height: 1.4 !important;
        }
        [data-testid="stSidebar"] .st-key-sidebar-project-link {
            margin-top:.4rem;
            margin-bottom:.7rem;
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
        [data-testid="stSidebar"] .st-key-sidebar-geopackage-group [data-testid="stExpander"] details > summary {
            background:#123B63 !important;
            color:#fff !important;
            border:0 !important;
            border-radius:4px !important;
            padding:8px 10px !important;
            min-height:2.3rem;
            box-sizing:border-box;
            font-weight:700 !important;
        }
        [data-testid="stSidebar"] .st-key-sidebar-geopackage-group [data-testid="stExpander"] details > summary:hover {
            background:#0D2F50 !important;
        }
        [data-testid="stSidebar"] .st-key-sidebar-geopackage-group [data-testid="stExpander"] details > summary p,
        [data-testid="stSidebar"] .st-key-sidebar-geopackage-group [data-testid="stExpander"] details > summary span,
        [data-testid="stSidebar"] .st-key-sidebar-geopackage-group [data-testid="stExpander"] details > summary svg {
            color:#fff !important;
            fill:#fff !important;
            font-weight:700 !important;
        }
        [data-testid="stSidebar"] .st-key-sidebar_manage_library [data-testid="stExpander"] details > summary {
            background:#9CA9A3 !important;
            color:#fff !important;
            border:0 !important;
            border-radius:4px !important;
            padding:8px 10px !important;
            min-height:2.3rem;
            box-sizing:border-box;
            font-weight:700 !important;
        }
        [data-testid="stSidebar"] .st-key-sidebar_manage_library [data-testid="stExpander"] details > summary:hover {
            background:#899991 !important;
        }
        [data-testid="stSidebar"] .st-key-sidebar_manage_library [data-testid="stExpander"] details > summary p,
        [data-testid="stSidebar"] .st-key-sidebar_manage_library [data-testid="stExpander"] details > summary span,
        [data-testid="stSidebar"] .st-key-sidebar_manage_library [data-testid="stExpander"] details > summary svg {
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
        [data-testid="stSidebar"] .st-key-sidebar_manage_library [data-testid="stExpander"],
        [data-testid="stSidebar"] .st-key-sidebar-geopackage-group [data-testid="stExpander"],
        [data-testid="stSidebar"] .st-key-sidebar_edit_actions [data-testid="stExpander"],
        [data-testid="stSidebar"] .st-key-sidebar-visualize-group [data-testid="stExpander"],
        [data-testid="stSidebar"] .st-key-sidebar-documentation-group [data-testid="stExpander"],
        [data-testid="stSidebar"] .st-key-sidebar-project-group [data-testid="stExpander"] {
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
        [data-testid="stSidebar"] .st-key-sidebar_manage_library [data-testid="stExpander"] [data-testid="stVerticalBlock"],
        [data-testid="stSidebar"] .st-key-sidebar-geopackage-group [data-testid="stExpander"] [data-testid="stVerticalBlock"],
        [data-testid="stSidebar"] .st-key-sidebar_edit_actions [data-testid="stExpander"] [data-testid="stVerticalBlock"] {
            gap:.5rem !important;
        }
        [data-testid="stSidebar"] .st-key-sidebar_manage_library [data-testid="stExpander"] [data-testid="stButton"] button,
        [data-testid="stSidebar"] .st-key-sidebar-geopackage-group [data-testid="stExpander"] [data-testid="stButton"] button,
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
        [data-testid="stSidebar"] .st-key-sidebar_manage_library [data-testid="stExpander"] [data-testid="stButton"] button > div,
        [data-testid="stSidebar"] .st-key-sidebar-geopackage-group [data-testid="stExpander"] [data-testid="stButton"] button > div,
        [data-testid="stSidebar"] .st-key-sidebar_edit_actions [data-testid="stExpander"] [data-testid="stButton"] button > div,
        [data-testid="stSidebar"] .st-key-sidebar_manage_library [data-testid="stExpander"] [data-testid="stButton"] button > div > span,
        [data-testid="stSidebar"] .st-key-sidebar-geopackage-group [data-testid="stExpander"] [data-testid="stButton"] button > div > span,
        [data-testid="stSidebar"] .st-key-sidebar_edit_actions [data-testid="stExpander"] [data-testid="stButton"] button > div > span {
            justify-content:flex-start !important;
            width:100% !important;
        }
        [data-testid="stSidebar"] .st-key-sidebar_manage_library [data-testid="stExpander"] [data-testid="stButton"] button p,
        [data-testid="stSidebar"] .st-key-sidebar-geopackage-group [data-testid="stExpander"] [data-testid="stButton"] button p,
        [data-testid="stSidebar"] .st-key-sidebar_edit_actions [data-testid="stExpander"] [data-testid="stButton"] button p {
            font-size:1.14rem !important;
            line-height:1.4 !important;
            text-align:left !important;
            width:100%;
            margin:0 !important;
        }
        [data-testid="stSidebar"] .st-key-sidebar_manage_library [data-testid="stExpander"] [data-testid="stButton"] button:hover,
        [data-testid="stSidebar"] .st-key-sidebar-geopackage-group [data-testid="stExpander"] [data-testid="stButton"] button:hover,
        [data-testid="stSidebar"] .st-key-sidebar_edit_actions [data-testid="stExpander"] [data-testid="stButton"] button:hover {
            background:#f0f2f6 !important;
            color:#31333F !important;
        }
        [data-testid="stSidebar"] .st-key-sidebar-visualize-group [data-testid="stExpander"] details > summary {
            background:#D99219 !important;
            color:#fff !important;
            border:0 !important;
            border-radius:4px !important;
            padding:8px 10px !important;
            min-height:2.3rem;
            box-sizing:border-box;
            font-weight:700 !important;
        }
        [data-testid="stSidebar"] .st-key-sidebar-visualize-group [data-testid="stExpander"] details > summary:hover,
        [data-testid="stSidebar"] .st-key-sidebar-geopackage-group [data-testid="stExpander"] details > summary:hover {
            filter:brightness(.92);
        }
        [data-testid="stSidebar"] .st-key-sidebar-visualize-group [data-testid="stExpander"] details > summary p,
        [data-testid="stSidebar"] .st-key-sidebar-visualize-group [data-testid="stExpander"] details > summary span,
        [data-testid="stSidebar"] .st-key-sidebar-visualize-group [data-testid="stExpander"] details > summary svg,
        [data-testid="stSidebar"] .st-key-sidebar-geopackage-group [data-testid="stExpander"] details > summary p,
        [data-testid="stSidebar"] .st-key-sidebar-geopackage-group [data-testid="stExpander"] details > summary span,
        [data-testid="stSidebar"] .st-key-sidebar-geopackage-group [data-testid="stExpander"] details > summary svg {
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

        with st.container(key="sidebar-project-link"):
            st.page_link("pages/12_Project.py", label="Project workspace", icon="📁")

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

        with st.container(key="sidebar-geopackage-group"):
            with st.expander("GeoPackage database", expanded=True):
                if st.button("🗃️ Open database", key="sidebar_relational_open_database", use_container_width=True):
                    st.session_state.relational_active_section = "Browse & use data"
                    if current_page == "11_Relational_Database":
                        st.rerun()
                    else:
                        st.switch_page("pages/11_Relational_Database.py")
                relational_sections = (
                    ("🏗️ Structure & import", "Structure & import"),
                    ("🔎 Browse & use data", "Browse & use data"),
                )
                for label, section in relational_sections:
                    if st.button(label, key=f"sidebar_relational_{section}", use_container_width=True):
                        st.session_state.relational_active_section = section
                        if current_page == "11_Relational_Database":
                            st.rerun()
                        else:
                            st.switch_page("pages/11_Relational_Database.py")

        with st.container(key="sidebar_edit_actions"):
            with st.expander("Edit datasets", expanded=True):
                edit_actions = (
                    ("🧭 Map columns", "Map"),
                    ("🔎 Filter rows", "Query"),
                    ("✏️ Edit values", "Edit"),
                    ("🧹 Clean data", "Clean"),
                    ("📊 Calculate", "Calculate"),
                )
                for label, mode in edit_actions:
                    if st.button(label, key=f"sidebar_edit_action_{mode.lower()}", use_container_width=True):
                        st.session_state.manage_edit_mode = mode
                        st.session_state.library_persistence_mode = None
                        st.switch_page("pages/4_Edit_Datasets.py")

        with st.container(key="sidebar-visualize-group"):
            with st.expander("Visualize", expanded=True):
                st.page_link("pages/7_Visualizations.py", label="Plots & diagrams", icon="📊")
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

    # Home already has a large brand lockup. Keep a smaller, clickable logo
    # above the content on every other page for a consistent route home.
    if current_page != "0_Home":
        logo_path = Path(__file__).resolve().parent.parent / "assets" / "datadive-logo.png"
        logo_data = b64encode(logo_path.read_bytes()).decode("ascii")
        st.markdown(
            '<div style="display:flex;justify-content:flex-end;margin:0 0 .35rem;">'
            '<a href="/" target="_self" aria-label="DataDive home" '
            'style="display:inline-block;line-height:0;background:transparent;">'
            f'<img src="data:image/png;base64,{logo_data}" alt="DataDive home" '
            'style="display:block;width:220px;max-width:100%;height:auto;background:transparent;">'
            '</a></div>',
            unsafe_allow_html=True,
        )
