from pathlib import Path

import streamlit as st

from utils.deployment import is_ephemeral_hosted_mode
from utils.navigation import render_sidebar_navigation


render_sidebar_navigation()

logo_path = Path(__file__).resolve().parent.parent / "assets" / "datadive-logo.png"
logo_col, tagline_col = st.columns([1.25, 1], vertical_alignment="center")
with logo_col:
    st.image(str(logo_path), width=560)
with tagline_col:
    st.markdown(
        '<p style="font-size:1.75rem;font-weight:650;line-height:1.35;'
        'text-align:right;margin:0;color:#17324A;">'
        "Bring datasets together.<br>Turn them into clear figures."
        "</p>",
        unsafe_allow_html=True,
    )

st.markdown(
    """<style>
    .st-key-home-feature-card {
        background:linear-gradient(115deg,#fff7f7 0%,#ffffff 72%);
        border:1px solid #efcaca !important;
        box-shadow:0 6px 20px rgba(90,35,35,.06);
    }
    .st-key-home_add_dataset button {
        background:#c83b3b !important;
        border-color:#c83b3b !important;
        color:#fff !important;
        min-height:3.1rem;
        font-size:1.08rem;
        font-weight:700;
        box-shadow:0 3px 9px rgba(155,35,35,.18);
    }
    .st-key-home_add_dataset button:hover {
        background:#ad2e2e !important;
        border-color:#ad2e2e !important;
        color:#fff !important;
    }
    .home-card-copy {min-height:5.2rem;color:#596a79;line-height:1.5;}
    .home-card-title {font-size:1.12rem;font-weight:700;color:#17324a;margin:.1rem 0 .45rem;}
    </style>""",
    unsafe_allow_html=True,
)
st.markdown("## Start with a dataset")
st.markdown("Upload a file or search geochemistry sources, then edit, analyze, and visualize your data.")

with st.container(key="home-feature-card", border=True):
    feature_text, feature_action = st.columns([2.6, 1], vertical_alignment="center")
    with feature_text:
        st.markdown("### Add a dataset to get started")
        st.markdown(
            '<div class="home-card-copy">Upload a CSV or Excel file, or search for data online. '
            'Your dataset will be added to the library, ready to edit and explore.</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<a href="https://pyrolite.readthedocs.io/" target="_blank" rel="noopener" '
            'style="display:inline-flex;align-items:center;gap:.4rem;padding:.3rem .65rem;'
            'border:1px solid #b8ddd3;border-radius:999px;background:#eaf5f2;'
            'color:#06675f !important;font-weight:650;text-decoration:none;">'
            '🧪 Pyrolite enhanced ↗</a>',
            unsafe_allow_html=True,
        )
    with feature_action:
        if st.button("📁  Add a dataset", type="primary", use_container_width=True, key="home_add_dataset"):
            st.session_state.manage_open_section = "import"
            st.session_state.library_persistence_mode = None
            st.switch_page("pages/3_Database_Handling.py")

st.markdown("#### Or continue with your library")
manage_col, edit_col, plots_col = st.columns(3, gap="medium")
with manage_col:
    with st.container(border=True):
        st.markdown('<div class="home-card-title">📚 Manage your library</div>', unsafe_allow_html=True)
        st.markdown('<div class="home-card-copy">Choose datasets, organize your library, and combine records.</div>', unsafe_allow_html=True)
        st.page_link("pages/3_Database_Handling.py", label="Open dataset library", use_container_width=True)
with edit_col:
    with st.container(border=True):
        st.markdown('<div class="home-card-title">✏️ Edit a dataset</div>', unsafe_allow_html=True)
        st.markdown('<div class="home-card-copy">Select a dataset to map columns, clean values, or adjust records.</div>', unsafe_allow_html=True)
        st.page_link("pages/4_Edit_Datasets.py", label="Open dataset editor", use_container_width=True)
with plots_col:
    with st.container(border=True):
        st.markdown('<div class="home-card-title">📊 Create figures</div>', unsafe_allow_html=True)
        st.markdown('<div class="home-card-copy">Build plots and diagrams from datasets in your library.</div>', unsafe_allow_html=True)
        st.page_link("pages/7_Visualizations.py", label="Open visualizations", use_container_width=True)

st.divider()
if is_ephemeral_hosted_mode():
    with st.expander("About this hosted session"):
        st.write(
            "Uploads are processed in an isolated app session and are not saved to the shared "
            "server library or workspace. Download a backup to keep your work. For persistent "
            "local saves and sensitive data, run DataDive on your own computer."
        )
else:
    with st.expander("About local data storage"):
        st.write(
            "Uploaded files and analysis stay on your computer. Your dataset library and plot "
            "workspace can be saved there for future sessions."
        )

st.caption("Created by [Romain Tilhac](https://romaintilhac.github.io) · [DataDive on GitHub](https://github.com/romaintilhac/DataDive)")
