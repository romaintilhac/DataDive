"""Shared dataset role controls and previews for import/database pages."""

import pandas as pd
import streamlit as st

from .dataset_registry import activate_main_dataset, ensure_dataset_registry


def _activate_selected_main_dataset():
    activate_main_dataset(st.session_state.get("main_dataset_selector", ""))


def render_dataset_library():
    """Show named datasets, analysis/comparison roles, and per-dataset previews."""
    st.divider()
    st.header("Dataset library and preview")
    dataset_library = ensure_dataset_registry()
    dataset_names = list(dataset_library)
    if not dataset_names:
        st.info("No datasets have been imported yet. Upload a file, add records from M3G, or search an online database; each will appear here with a preview.")
        return

    current_main = st.session_state.get("main_dataset_name")
    if current_main not in dataset_names:
        current_main = dataset_names[0]
        activate_main_dataset(current_main)
    if st.session_state.get("main_dataset_selector") not in dataset_names:
        st.session_state.main_dataset_selector = current_main

    selected_main = st.selectbox(
        "Main analysis dataset", dataset_names, index=dataset_names.index(current_main),
        key="main_dataset_selector", on_change=_activate_selected_main_dataset,
        help="This dataset is used by Data Processing and as the primary dataset in Visualizations and Statistics.",
    )
    if selected_main != st.session_state.get("main_dataset_name"):
        activate_main_dataset(selected_main)

    compare_options = [name for name in dataset_names if name != selected_main]
    valid_comparisons = [name for name in st.session_state.get("comparison_dataset_names", []) if name in compare_options]
    if "comparison_dataset_selector" in st.session_state:
        st.session_state.comparison_dataset_selector = [
            name for name in st.session_state.comparison_dataset_selector if name in compare_options
        ]
    selected_comparisons = st.multiselect(
        "Datasets to include for comparison", compare_options, default=valid_comparisons,
        key="comparison_dataset_selector",
        help="Comparison datasets are available alongside the main dataset in visualizations and statistics.",
    )
    st.session_state.comparison_dataset_names = selected_comparisons

    role_rows = []
    for name in dataset_names:
        item = dataset_library[name]
        role_rows.append({
            "Dataset": name,
            "Records": len(item["data"]),
            "Role": "Main analysis" if name == selected_main else ("Comparison" if name in selected_comparisons else "Available"),
        })
    st.dataframe(pd.DataFrame(role_rows), use_container_width=True, hide_index=True)

    for name in dataset_names:
        item = dataset_library[name]
        role = "Main analysis" if name == selected_main else ("Comparison" if name in selected_comparisons else "Available")
        with st.expander(f"{name} · {role} · {len(item['data']):,} records"):
            if item.get("filename"):
                st.caption(f"Imported from: {item['filename']}")
            st.dataframe(item["data"].head(20), use_container_width=True, hide_index=True)
            st.download_button(
                f"Download {name}", item["data"].to_csv(index=False).encode("utf-8"),
                file_name=f"{name.strip().replace(' ', '_')}.csv", mime="text/csv",
                key=f"download_dataset_{name}",
            )
