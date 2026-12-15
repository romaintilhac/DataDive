"""Explicit, grouped navigation for every DataDive page."""

from base64 import b64encode
from html import escape
from pathlib import Path

import streamlit as st


IMPORT_COLOR = "#123B63"
PROCESS_COLOR = "#078579"
VISUALIZE_COLOR = "#D99219"


def render_page_intro(text: str, *, help_link: bool = True):
    """Render a clear page purpose and a consistent contextual guide link."""
    intro_col, help_col = st.columns([8, 2]) if help_link else (st.container(), None)
    with intro_col:
        st.markdown(
            '<div style="font-size:1.28rem;line-height:1.45;font-weight:450;'
            'max-width:1450px;margin:0 0 1.35rem;color:#35495b;">'
            f"{escape(text)}"
            "</div>",
            unsafe_allow_html=True,
        )
    if help_col is not None:
        with help_col:
            st.page_link("pages/10_User_Guide.py", label="User guide", icon="📘")


def render_sidebar_navigation():
    st.markdown(
        """
        <style>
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
    with st.sidebar:
        logo_path = Path(__file__).resolve().parent.parent / "assets" / "datadive-logo.png"
        logo_data = b64encode(logo_path.read_bytes()).decode("ascii")
        st.markdown(
            f'<a href="/" target="_self" aria-label="DataDive home" style="display:block;margin:4px 0 16px;">'
            f'<img src="data:image/png;base64,{logo_data}" style="display:block;width:100%;height:auto;">'
            "</a>",
            unsafe_allow_html=True,
        )

        st.markdown(f'<div style="display:block;width:100%;box-sizing:border-box;background:{IMPORT_COLOR};color:#fff;padding:8px 10px;margin:18px 0 8px;border-radius:4px;font-weight:700;">Import</div>', unsafe_allow_html=True)
        st.page_link("pages/1_Data_Import.py", label="1. File upload", icon="📁")
        st.page_link("pages/2_Online_Search.py", label="2. Online search", icon="🌐")
        st.page_link("pages/3_Database_Handling.py", label="3. Manage library", icon="🧪")

        st.markdown(f'<div style="display:block;width:100%;box-sizing:border-box;background:{PROCESS_COLOR};color:#fff;padding:8px 10px;margin:22px 0 8px;border-radius:4px;font-weight:700;">Process</div>', unsafe_allow_html=True)
        st.page_link("pages/4_Data_Mapping.py", label="4. Data mapping", icon="🧭")
        st.page_link("pages/5_Data_Processing_and_Validation.py", label="5. Data processing", icon="⚙️")
        st.page_link("pages/6_Data_Query.py", label="6. Data query", icon="🔎")

        st.markdown(f'<div style="display:block;width:100%;box-sizing:border-box;background:{VISUALIZE_COLOR};color:#fff;padding:8px 10px;margin:22px 0 8px;border-radius:4px;font-weight:700;">Visualize</div>', unsafe_allow_html=True)
        st.page_link("pages/7_Visualizations.py", label="7. Plots & diagrams", icon="📊")
        st.page_link("pages/8_Plot_Gallery.py", label="8. Plot gallery", icon="🗂️")
        st.page_link("pages/8_Statistical_Analysis.py", label="9. Statistical analysis", icon="📈")

        st.markdown('<div style="display:block;width:100%;box-sizing:border-box;background:#64758A;color:#fff;padding:8px 10px;margin:24px 0 8px;border-radius:4px;font-weight:700;">Documentation</div>', unsafe_allow_html=True)
        st.page_link("pages/10_User_Guide.py", label="User guide", icon="📘")
        st.page_link("pages/9_Teaching_Example.py", label="Teaching example", icon="🎓")
