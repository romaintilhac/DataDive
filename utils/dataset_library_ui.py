"""Shared dataset role controls and previews for import/database pages."""

import pandas as pd
import streamlit as st
import re

from .navigation import render_page_intro
from .dataset_registry import (
    activate_main_dataset,
    ensure_dataset_registry,
    local_dataset_library_path,
    remove_dataset,
    reset_dataset_library_locally,
    save_dataset_library_locally,
    serialize_dataset_library,
)


def _activate_selected_main_dataset():
    activate_main_dataset(st.session_state.get("main_dataset_selector", ""))


def render_library_persistence_controls():
    """Save or reset the session library stored on this app's host machine."""
    library = ensure_dataset_registry()
    path = local_dataset_library_path()
    st.subheader("Save library")
    render_page_intro(
        "Save the current dataset library on this computer. DataDive will reload it automatically "
        "the next time a new app session starts. For a hosted app, this file is on the server and is shared "
        "between sessions; download a backup for a separate personal copy."
    )
    library_name = st.text_input("Library name", key="dataset_library_name")
    if path.is_file():
        saved_time = pd.Timestamp(path.stat().st_mtime, unit="s").strftime("%Y-%m-%d %H:%M")
        st.caption(f"Saved library: **{library_name}** · {path} · last saved {saved_time}")
    else:
        st.caption(f"Local save location: {path}")

    save_col, download_col = st.columns(2)
    with save_col:
        if st.button(
            "Save library on this computer",
            type="primary",
            key="save_dataset_library_locally",
            use_container_width=True,
            disabled=not library or not library_name.strip(),
        ):
            try:
                saved_path = save_dataset_library_locally()
                st.success(f"Saved **{library_name.strip()}** with {len(library)} datasets to {saved_path}.")
            except Exception as exc:
                st.error(f"Could not save the dataset library: {exc}")
    with download_col:
        st.download_button(
            "Download library backup",
            data=serialize_dataset_library(library),
            file_name=f"{re.sub(r'[^A-Za-z0-9._-]+', '_', library_name.strip()).strip('_') or 'datadive_library'}.zip",
            mime="application/zip",
            key="download_dataset_library_backup",
            use_container_width=True,
            disabled=not library,
        )

    with st.expander("Reset the DataDive dataset library", expanded=False):
        st.warning(
            "This clears all datasets from the current session and deletes the saved local library file. "
            "On a hosted app, the saved file is shared by sessions. M3G reference libraries are not affected."
        )
        confirmation = st.text_input(
            "Type RESET LIBRARY to confirm",
            key="confirm_reset_dataset_library",
        )
        if st.button(
            "Reset dataset library",
            key="reset_dataset_library",
            disabled=confirmation != "RESET LIBRARY",
        ):
            try:
                reset_dataset_library_locally()
                st.success("The current and saved DataDive dataset libraries have been reset.")
                st.rerun()
            except Exception as exc:
                st.error(f"Could not reset the dataset library: {exc}")

    load_error = st.session_state.get("dataset_library_load_error")
    if load_error:
        st.error(f"The saved dataset library could not be loaded: {load_error}")


def render_dataset_library():
    """Show named datasets, analysis/comparison roles, and per-dataset previews."""
    st.divider()
    st.markdown(
        "<style>.st-key-dataset-library-panel { background: #f3f5f7; "
        "border: 1px solid #e3e7eb; border-radius: 0.75rem; "
        "padding: 1.25rem 1.5rem; }</style>",
        unsafe_allow_html=True,
    )
    with st.container(key="dataset-library-panel"):
        st.subheader("Dataset library and preview")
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
            st.session_state["main_dataset_selector"] = dataset_names[0]

        selected_main = st.selectbox(
            "Main analysis dataset", dataset_names, index=dataset_names.index(current_main),
            key="main_dataset_selector", on_change=_activate_selected_main_dataset,
            help="This dataset is used by Data Processing and as the primary dataset in Plots & diagrams and Statistical analysis.",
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
                if item.get("source") == "Bundled M3G shipped reference database":
                    st.caption(
                        "Bundled with DataDive and available in the shared dataset library. "
                        "Removing it here does not change the original M3G database; save the library "
                        "afterward to keep it removed across sessions."
                    )
                st.dataframe(item["data"].head(20), use_container_width=True, hide_index=True)
                st.download_button(
                    f"Download {name}", item["data"].to_csv(index=False).encode("utf-8"),
                    file_name=f"{name.strip().replace(' ', '_')}.csv", mime="text/csv",
                    key=f"download_dataset_{name}",
                )
                if item.get("source") == "Bundled M3G shipped reference database":
                    if st.button(
                        "Remove shipped M3G dataset from library",
                        key="remove_shipped_m3g_dataset",
                    ):
                        remove_dataset(name)
                        st.rerun()
