from pathlib import Path

import streamlit as st

from utils.dataset_registry import ensure_dataset_registry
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
    "Bring datasets together. Explore.<br>Turn them into clear figures."
    "</p>",
    unsafe_allow_html=True,
)
st.caption("Created by [Romain Tilhac](https://romaintilhac.github.io)")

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
            ("1. File upload", "Import one or more local files as a named raw dataset.", "pages/1_Data_Import.py", "📁"),
            ("2. Online search", "Under development. Search online geochemistry sources and save retrieved data.", "pages/2_Online_Search.py", "🌐"),
            ("3. Manage library", "Edit and combine datasets, manage validated M3G updates, and save the library.", "pages/3_Database_Handling.py", "🧪"),
        ],
    ),
    (
        "Process",
        PROCESS_COLOR,
        [
            ("4. Data mapping", "Map and edit columns, then save a named mapped dataset.", "pages/4_Data_Mapping.py", "🧭"),
            ("5. Data processing", "Validate, transform, and calculate derived geochemical parameters.", "pages/5_Data_Processing_and_Validation.py", "⚙️"),
            ("6. Data query", "Filter one dataset or the full library and save named subsets.", "pages/6_Data_Query.py", "🔎"),
        ],
    ),
    (
        "Visualize",
        VISUALIZE_COLOR,
        [
            ("7. Plots & diagrams", "Build geochemical diagrams with adjustable axes, colors, symbols, and error bars.", "pages/7_Visualizations.py", "📊"),
            ("8. Plot gallery", "Collect plots and arrange compatible diagrams into multi-panel figures.", "pages/8_Plot_Gallery.py", "🗂️"),
            ("9. Statistical analysis", "Explore summaries, correlations, group comparisons, and multivariate patterns.", "pages/8_Statistical_Analysis.py", "📈"),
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
            'display:flex !important;align-items:flex-start !important;'
            'justify-content:flex-start !important;text-align:left !important;'
            'white-space:normal !important;min-height:112px;box-sizing:border-box;'
            f'width:100%;padding:16px;border:1px solid {color}33;border-radius:8px;'
            'font-size:1.12rem;line-height:1.4;'
            'text-decoration:none !important;}'
            f'.st-key-home-card-{category.lower()}-{module_index} a[data-testid="stPageLink-NavLink"]:hover {{background:#FFFFFF !important;border-color:{color} !important;}}'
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
                        label=f"**{title}**  \n{description}",
                        icon=icon,
                        use_container_width=True,
                    )

st.markdown(
    '<div style="display:block;width:100%;box-sizing:border-box;background:#64758A;'
    'color:#fff;padding:10px 14px;margin:32px 0 16px;border-radius:5px;'
    'font-size:1.35rem;font-weight:700;">Documentation</div>',
    unsafe_allow_html=True,
)
guide_col, teaching_col = st.columns(2)
with guide_col:
    st.page_link("pages/10_User_Guide.py", label="**User guide**  \nRead workflow instructions and tips.", icon="📘", use_container_width=True)
with teaching_col:
    st.page_link("pages/9_Teaching_Example.py", label="**Teaching example**  \nTry a guided comparison with bundled synthetic data.", icon="🎓", use_container_width=True)
