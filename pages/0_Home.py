from pathlib import Path

import streamlit as st

from utils.dataset_registry import ensure_dataset_registry
from utils.deployment import is_ephemeral_hosted_mode
from utils.navigation import (
    IMPORT_COLOR,
    PROCESS_COLOR,
    VISUALIZE_COLOR,
    render_sidebar_navigation,
)

render_sidebar_navigation()

logo_path = Path(__file__).resolve().parent.parent / "assets" / "datadive-logo.png"
hero_logo, hero_links = st.columns([5, 2])
with hero_logo:
    st.image(str(logo_path), width=620)
with hero_links:
    st.markdown(
        '<div style="display:flex;justify-content:flex-end;padding:20px 12px 0 0;">'
        '<a href="https://github.com/romaintilhac/DataDive" target="_blank" '
        'aria-label="DataDive on GitHub" title="GitHub">'
        '<img src="https://cdn.simpleicons.org/github/181717" alt="GitHub" '
        'style="width:52px;height:52px;display:block;">'
        '</a></div>',
        unsafe_allow_html=True,
    )
st.markdown(
    '<p style="font-size:1.8rem;font-weight:600;line-height:1.35;max-width:1250px;">'
    "Bring datasets together. Turn them into clear figures."
    "</p>",
    unsafe_allow_html=True,
)
st.caption("Created by [Romain Tilhac](https://romaintilhac.github.io)")

if is_ephemeral_hosted_mode():
    st.info(
        "**Hosted session:** uploads are sent to the server for processing and kept in your "
        "isolated app session; they are not saved to the shared server library or workspace. "
        "Download a backup if you want to keep your work. For sensitive data and persistent "
        "local saves, run DataDive on your own computer."
    )
else:
    st.info(
        "**Running DataDive locally:** uploaded files and analysis stay on your computer, "
        "and your dataset library and plot workspace can be saved there for future sessions. "
        "Local use gives you more control over private data and persistent saves."
    )

library = ensure_dataset_registry()
if library:
    st.success(f"Dataset library: {len(library)} named dataset(s). Choose a dataset inside each module.")
else:
    st.info("Your dataset library is empty. Start with File upload or Online search.")

categories = [
    (
        "Import",
        IMPORT_COLOR,
        [
            ("File upload", "Import one or more local files as a named raw dataset.", "pages/1_Data_Import.py", "📁"),
            ("Online search", "Under development. Search online geochemistry sources and save retrieved data.", "pages/2_Online_Search.py", "🌐"),
            ("Manage library", "Edit and combine datasets, manage validated M3G updates, and save the library.", "pages/3_Database_Handling.py", "🧪"),
        ],
    ),
    (
        "Process",
        PROCESS_COLOR,
        [
            ("Data mapping", "Map and edit columns, then save a named mapped dataset.", "pages/4_Data_Mapping.py", "🧭"),
            ("Data processing", "Validate, transform, and calculate derived geochemical parameters.", "pages/5_Data_Processing_and_Validation.py", "⚙️"),
            ("Data query", "Filter one dataset or the full library and save named subsets.", "pages/6_Data_Query.py", "🔎"),
        ],
    ),
    (
        "Visualize",
        VISUALIZE_COLOR,
        [
            ("Plots & diagrams", "Build geochemical diagrams with adjustable axes, colors, symbols, and error bars.", "pages/7_Visualizations.py", "📊"),
            ("Plot gallery", "Collect plots and arrange compatible diagrams into multi-panel figures.", "pages/8_Plot_Gallery.py", "🗂️"),
            ("Statistical analysis", "Explore summaries, correlations, group comparisons, and multivariate patterns.", "pages/8_Statistical_Analysis.py", "📈"),
        ],
    ),
]

card_styles = []
for category, color, modules in categories:
    background = {
        "Import": "#F1F4F7",
        "Process": "#EFF6F4",
        "Visualize": "#FBF5E9",
    }[category]
    for module_index in range(len(modules)):
        card_styles.append(
            f'.st-key-home-card-{category.lower()}-{module_index} '
            f'a[data-testid="stPageLink-NavLink"] {{'
            f'background:{background} !important;color:#17324A !important;'
            'display:flex !important;align-items:center !important;column-gap:20px !important;'
            'justify-content:flex-start !important;text-align:left !important;'
            'white-space:normal !important;min-height:132px;box-sizing:border-box;'
            f'width:100%;padding:19px 20px;border:1px solid {color}33;border-radius:12px;'
            'font-size:1.08rem;line-height:1.45;'
            'box-shadow:0 2px 6px rgba(20,40,60,.06);transition:transform .16s ease,box-shadow .16s ease,border-color .16s ease;'
            'text-decoration:none !important;}'
            f'.st-key-home-card-{category.lower()}-{module_index} a[data-testid="stPageLink-NavLink"] [data-testid="stMarkdownContainer"] p {{margin:0;}}'
            f'.st-key-home-card-{category.lower()}-{module_index} a[data-testid="stPageLink-NavLink"] [data-testid="stMarkdownContainer"] p:first-child {{font-size:1.22rem;font-weight:700;line-height:1.3;color:#17324A;margin-bottom:7px;letter-spacing:-.01em;}}'
            f'.st-key-home-card-{category.lower()}-{module_index} a[data-testid="stPageLink-NavLink"] strong {{font-size:1.38rem !important;font-weight:750;line-height:1.25;color:#17324A;letter-spacing:-.015em;}}'
            f'.st-key-home-card-{category.lower()}-{module_index} a[data-testid="stPageLink-NavLink"] span[data-testid="stIconEmoji"] {{font-size:1.7rem !important;line-height:1;}}'
            f'.st-key-home-card-{category.lower()}-{module_index} a[data-testid="stPageLink-NavLink"] [data-testid="stMarkdownContainer"] p + p {{font-size:1.04rem;line-height:1.45;color:#526477;}}'
            f'.st-key-home-card-{category.lower()}-{module_index} a[data-testid="stPageLink-NavLink"]:hover {{background:#FFFFFF !important;border-color:{color} !important;transform:translateY(-2px);box-shadow:0 5px 12px rgba(20,40,60,.11);}}'
        )
for module_index in range(2):
    card_styles.append(
        f'.st-key-home-card-documentation-{module_index} a[data-testid="stPageLink-NavLink"] {{'
        'background:#F3F5F7 !important;color:#17324A !important;display:flex !important;'
        'align-items:center !important;column-gap:20px !important;justify-content:flex-start !important;'
        'text-align:left !important;white-space:normal !important;min-height:132px;box-sizing:border-box;'
        'width:100%;padding:19px 20px;border:1px solid #64758A33;border-radius:12px;'
        'font-size:1.08rem;line-height:1.45;box-shadow:0 2px 6px rgba(20,40,60,.06);'
        'transition:transform .16s ease,box-shadow .16s ease,border-color .16s ease;text-decoration:none !important;}'
        f'.st-key-home-card-documentation-{module_index} a[data-testid="stPageLink-NavLink"] [data-testid="stMarkdownContainer"] p {{margin:0;}}'
        f'.st-key-home-card-documentation-{module_index} a[data-testid="stPageLink-NavLink"] [data-testid="stMarkdownContainer"] p:first-child {{font-size:1.22rem;font-weight:700;line-height:1.3;color:#17324A;margin-bottom:7px;letter-spacing:-.01em;}}'
        f'.st-key-home-card-documentation-{module_index} a[data-testid="stPageLink-NavLink"] strong {{font-size:1.38rem !important;font-weight:750;line-height:1.25;color:#17324A;letter-spacing:-.015em;}}'
        f'.st-key-home-card-documentation-{module_index} a[data-testid="stPageLink-NavLink"] span[data-testid="stIconEmoji"] {{font-size:1.7rem !important;line-height:1;}}'
        f'.st-key-home-card-documentation-{module_index} a[data-testid="stPageLink-NavLink"] [data-testid="stMarkdownContainer"] p + p {{font-size:1.04rem;line-height:1.45;color:#526477;}}'
        f'.st-key-home-card-documentation-{module_index} a[data-testid="stPageLink-NavLink"]:hover {{background:#FFFFFF !important;border-color:#64758A !important;transform:translateY(-2px);box-shadow:0 5px 12px rgba(20,40,60,.11);}}'
    )
st.markdown(f"<style>{''.join(card_styles)}</style>", unsafe_allow_html=True)

for category, color, modules in categories:
    st.markdown(
        f'<div style="display:block;width:100%;box-sizing:border-box;background:{color};color:#fff;padding:10px 14px;margin:32px 0 16px;border-radius:5px;font-size:1.35rem;font-weight:700;">{category}</div>',
        unsafe_allow_html=True,
    )
    for offset in range(0, len(modules), 2):
        columns = st.columns(2)
        for module_index, (column, (title, description, page, icon)) in enumerate(
            zip(columns, modules[offset:offset + 2]), start=offset
        ):
            with column:
                with st.container(key=f"home-card-{category.lower()}-{module_index}"):
                    st.page_link(
                        page,
                        label=f"**{title}**\n\n{description}",
                        icon=icon,
                        use_container_width=True,
                    )

st.markdown(
    '<div style="display:block;width:100%;box-sizing:border-box;background:#64758A;'
    'color:#fff;padding:10px 14px;margin:32px 0 16px;border-radius:5px;'
    'font-size:1.35rem;font-weight:700;">Documentation</div>',
    unsafe_allow_html=True,
)
with st.container(key="home-card-documentation-1"):
    st.page_link("pages/9_Teaching_Example.py", label="**Teaching example**\n\nTry a guided comparison with bundled synthetic data.", icon="🎓", use_container_width=True)
