from pathlib import Path

import streamlit as st

from utils.deployment import is_ephemeral_hosted_mode
from utils.navigation import render_powered_badge, render_sidebar_navigation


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
        background:linear-gradient(115deg,rgba(7,133,121,.12) 0%,rgba(7,133,121,.045) 58%,rgba(255,255,255,.82) 100%);
        border:1px solid rgba(7,133,121,.26) !important;
        box-shadow:0 6px 20px rgba(6,103,95,.08);
        min-height:9.5rem;
        padding:1rem 1.35rem !important;
    }
    .st-key-home-feature-card > [data-testid="stVerticalBlockBorderWrapper"] > [data-testid="stVerticalBlock"] {
        min-height:8.25rem;
        justify-content:center;
    }
    .st-key-home-feature-text {
        min-height:8.25rem;
        display:flex;
        flex-direction:column;
        justify-content:center;
    }
    .st-key-home-feature-text h3 {margin:.1rem 0 .45rem;}
    .st-key-home-feature-text .home-card-copy {padding-bottom:.3rem;}
    .st-key-home-feature-actions {
        min-height:8.25rem;
        display:flex;
        flex-direction:column;
        justify-content:center;
        align-items:flex-end;
        gap:.35rem;
    }
    .st-key-home-feature-actions [data-testid="stButton"] {
        display:flex;
        justify-content:flex-end;
        width:100%;
        margin:0 !important;
    }
    .st-key-home-feature-actions [data-testid="stButton"] button {
        width:auto !important;
        margin-left:auto !important;
    }
    .st-key-home_add_dataset button {
        background:#078579 !important;
        border-color:#078579 !important;
        color:#fff !important;
        min-height:2.55rem;
        padding:.4rem .8rem !important;
        font-size:1rem;
        font-weight:700;
        box-shadow:0 3px 9px rgba(6,103,95,.2);
    }
    .st-key-home_add_dataset button:hover {
        background:#06675f !important;
        border-color:#06675f !important;
        color:#fff !important;
    }
    .st-key-home_create_relational_database button {
        display:inline-flex !important;
        justify-content:center !important;
        align-items:center !important;
        width:auto !important;
        min-height:2.75rem !important;
        margin:.35rem 0 0 !important;
        padding:.5rem .75rem !important;
        box-sizing:border-box !important;
        background:#123B63 !important;
        border:1px solid #123B63 !important;
        border-radius:.5rem !important;
        box-shadow:0 3px 9px rgba(18,59,99,.2) !important;
        color:#fff !important;
        font-size:1.04rem !important;
        line-height:1.3 !important;
        font-weight:700 !important;
        text-align:center !important;
    }
    .st-key-home_create_relational_database button:hover {
        background:#0D2F50 !important;
        border-color:#0D2F50 !important;
        color:#fff !important;
    }
    .home-card-title {font-size:1.12rem;font-weight:700;color:#17324a;margin:.1rem 0 .45rem;}
    .home-card-copy {flex:1;color:#596a79;line-height:1.5;}
    .st-key-home-database-card .datadive-powered-badge,
    .st-key-home-figures-card .datadive-powered-badge {margin-bottom:.35rem;}
    .home-card-title {margin-bottom:.25rem;}
    .home-card-copy {margin-top:.45rem;}
    .st-key-home-project-card > [data-testid="stVerticalBlockBorderWrapper"] > [data-testid="stVerticalBlock"],
    .st-key-home-database-card > [data-testid="stVerticalBlockBorderWrapper"] > [data-testid="stVerticalBlock"],
    .st-key-home-figures-card > [data-testid="stVerticalBlockBorderWrapper"] > [data-testid="stVerticalBlock"] {
        min-height:13rem;
        box-sizing:border-box;
        padding-bottom:2.3rem;
        display:flex;
        flex-direction:column;
    }
    .st-key-home-card-cta-project,
    .st-key-home-card-cta-database,
    .st-key-home-card-cta-figures {
        position:absolute !important;
        right:1.15rem !important;
        bottom:.55rem !important;
        z-index:2 !important;
        width:auto !important;
    }
    .st-key-home-card-cta-project a[data-testid="stPageLink-NavLink"],
    .st-key-home-card-cta-database a[data-testid="stPageLink-NavLink"],
    .st-key-home-card-cta-figures a[data-testid="stPageLink-NavLink"] {
        display:inline-flex !important;
        width:auto !important;
        min-height:0 !important;
        box-sizing:border-box !important;
        justify-content:flex-end !important;
        align-items:center !important;
        padding:.35rem 0 .1rem .5rem !important;
        margin:.7rem 0 0 !important;
        background:transparent !important;
        border:0 !important;
        border-radius:0 !important;
        box-shadow:none !important;
        color:#17324a !important;
        font-size:1.35rem !important;
        line-height:1.35 !important;
        font-weight:800 !important;
        text-decoration:none !important;
    }
    .st-key-home-card-cta-project a[data-testid="stPageLink-NavLink"]:hover,
    .st-key-home-card-cta-database a[data-testid="stPageLink-NavLink"]:hover,
    .st-key-home-card-cta-figures a[data-testid="stPageLink-NavLink"]:hover {
        color:#078579 !important;
        text-decoration:underline !important;
    }
    .st-key-home-card-cta-project a[data-testid="stPageLink-NavLink"]:focus-visible,
    .st-key-home-card-cta-database a[data-testid="stPageLink-NavLink"]:focus-visible,
    .st-key-home-card-cta-figures a[data-testid="stPageLink-NavLink"]:focus-visible {
        outline:3px solid #efad37 !important;
        outline-offset:2px !important;
    }
    .st-key-home-project-card, .st-key-home-database-card, .st-key-home-figures-card {
        position:relative !important;
        min-height:13rem;
    }
    </style>""",
    unsafe_allow_html=True,
)
st.markdown("## Get started")

with st.container(key="home-feature-card", border=True):
    feature_text, feature_action = st.columns([2.6, 1], vertical_alignment="center")
    with feature_text:
        with st.container(key="home-feature-text"):
            st.markdown("### Upload data, search online, or create a relational database.")
    with feature_action:
        with st.container(key="home-feature-actions"):
            if st.button("＋ Add dataset / GeoPackage", type="primary", key="home_add_dataset"):
                st.session_state.manage_open_section = "import"
                st.session_state.library_persistence_mode = None
                st.switch_page("pages/3_Database_Handling.py")

st.markdown("#### Project and data tools")
project_col, database_col, plots_col = st.columns(3, gap="medium")
with project_col:
    with st.container(key="home-project-card", border=True):
        st.markdown('<div class="home-card-title">📁 Project workspace</div>', unsafe_allow_html=True)
        st.markdown('<div class="home-card-copy">Create a fresh workspace, or save and load a project backup containing your dataset library and saved plots.</div>', unsafe_allow_html=True)
        with st.container(key="home-card-cta-project"):
            st.page_link("pages/12_Project.py", label="Open project workspace →")
with database_col:
    with st.container(key="home-database-card", border=True):
        st.markdown('<div class="home-card-title">🗃️ GeoPackage database</div>', unsafe_allow_html=True)
        render_powered_badge("🗃️ GeoPackage powered", "https://www.geopackage.org/", "geopackage")
        st.markdown('<div class="home-card-copy">Create and manage a relational database, browse records, and prepare data for analysis.</div>', unsafe_allow_html=True)
        with st.container(key="home-card-cta-database"):
            st.page_link("pages/11_Relational_Database.py", label="Create or open GeoPackage →")
with plots_col:
    with st.container(key="home-figures-card", border=True):
        st.markdown('<div class="home-card-title">📊 Create figures</div>', unsafe_allow_html=True)
        render_powered_badge("🧪 Pyrolite enhanced", "https://pyrolite.readthedocs.io/", "pyrolite")
        st.markdown('<div class="home-card-copy">Build plots and diagrams from datasets in your library.</div>', unsafe_allow_html=True)
        with st.container(key="home-card-cta-figures"):
            st.page_link("pages/7_Visualizations.py", label="Open visualizations →")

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
