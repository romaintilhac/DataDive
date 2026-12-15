"""Shared dataset role controls and previews for import/database pages."""

import pandas as pd
import streamlit as st
import re
import hashlib

from .navigation import render_page_intro, render_section_description
from .deployment import is_ephemeral_hosted_mode
from .dataset_registry import (
    activate_main_dataset,
    ensure_dataset_registry,
    local_dataset_library_path,
    remove_dataset,
    reset_dataset_library_locally,
    save_dataset_library_locally,
    load_dataset_library_archive,
    serialize_dataset_library,
    register_dataset,
    replace_dataset,
)


def _activate_selected_main_dataset():
    activate_main_dataset(st.session_state.get("main_dataset_selector", ""))


def render_library_persistence_controls():
    """Save locally, or offer portable backups in hosted ephemeral sessions."""
    pending_name = st.session_state.pop("_pending_dataset_library_name", None)
    if pending_name is not None:
        st.session_state["dataset_library_name"] = pending_name
    load_notice = st.session_state.pop("_dataset_library_load_notice", None)
    library = ensure_dataset_registry()
    path = local_dataset_library_path()
    st.subheader("Save/load library")
    hosted = is_ephemeral_hosted_mode()
    render_page_intro(
        "This hosted session is isolated. Library data stay in this session; download a backup to keep them."
        if hosted else
        "Save this dataset library for future sessions, restore a downloaded DataDive library backup, "
        "or merge its datasets into the current session."
    )
    library_name = st.text_input("Library name", key="dataset_library_name")
    if load_notice:
        st.success(load_notice)
    if hosted:
        st.caption("Hosted sessions do not read or write shared server library files.")
    elif path.is_file():
        saved_time = pd.Timestamp(path.stat().st_mtime, unit="s").strftime("%Y-%m-%d %H:%M")
        st.caption(f"Saved library: **{library_name}** · {path} · last saved {saved_time}")
    else:
        st.caption(f"Local save location: {path}")

    if hosted:
        st.download_button(
            "Download library backup",
            data=serialize_dataset_library(library),
            file_name=f"{re.sub(r'[^A-Za-z0-9._-]+', '_', library_name.strip()).strip('_') or 'datadive_library'}.zip",
            mime="application/zip", key="download_dataset_library_backup",
            use_container_width=True, disabled=not library,
        )
    else:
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

    st.markdown("**Load library**")
    uploaded_library = st.file_uploader(
        "Choose a DataDive library backup (.zip)",
        type=["zip"],
        key="load_dataset_library_file",
    )
    if st.button(
        "Load library…",
        key="stage_dataset_library_archive",
        use_container_width=True,
        disabled=uploaded_library is None,
    ):
        st.session_state["_pending_dataset_library_archive"] = uploaded_library.getvalue()
        st.session_state["_pending_dataset_library_filename"] = uploaded_library.name
        st.rerun()

    pending_archive = st.session_state.get("_pending_dataset_library_archive")
    if pending_archive:
        st.info(f"Ready to load **{st.session_state.get('_pending_dataset_library_filename', 'library backup')}**. Choose what to do with the current library.")
        load_mode = st.radio(
            "Load into the current session",
            ["Replace current library", "Add to current library"],
            key="load_dataset_library_mode",
            help="Adding keeps existing datasets and renames imported datasets when names conflict.",
            horizontal=True,
        )
        confirmed_replace = True
        if load_mode == "Replace current library":
            confirmed_replace = st.checkbox(
                "I understand this replaces the current session library",
                key="confirm_load_dataset_library_replace",
            )
        action_col, cancel_col = st.columns([2, 1])
        with action_col:
            if st.button(
                "Confirm and load library",
                type="primary",
                key="confirm_load_dataset_library_archive",
                use_container_width=True,
                disabled=not confirmed_replace,
            ):
                try:
                    count, loaded_name = load_dataset_library_archive(
                        pending_archive,
                        merge=load_mode == "Add to current library",
                    )
                    st.session_state.pop("_pending_dataset_library_archive", None)
                    st.session_state.pop("_pending_dataset_library_filename", None)
                    st.session_state["_dataset_library_load_notice"] = (
                        f"Loaded {count} datasets from **{loaded_name}** into this session. "
                        + ("Download a backup to keep a copy." if hosted else "Save the library above to keep it across future sessions.")
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not load the library backup: {exc}")
        with cancel_col:
            if st.button("Cancel", key="cancel_load_dataset_library_archive", use_container_width=True):
                st.session_state.pop("_pending_dataset_library_archive", None)
                st.session_state.pop("_pending_dataset_library_filename", None)
                st.rerun()

    with st.expander("Reset the DataDive dataset library", expanded=False):
        st.warning(
            "This clears the current session library. M3G reference libraries are not affected."
            if hosted else
            "This clears all datasets from the current session and deletes the saved local library file. M3G reference libraries are not affected."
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
                st.success("The current DataDive dataset library has been reset.")
                st.rerun()
            except Exception as exc:
                st.error(f"Could not reset the dataset library: {exc}")

    load_error = st.session_state.get("dataset_library_load_error")
    if load_error:
        st.error(f"The saved dataset library could not be loaded: {load_error}")


def render_dataset_editor_and_combiner():
    """Edit one library dataset or append several datasets into a named result."""
    library = ensure_dataset_registry()
    names = list(library)
    st.subheader("Edit dataset")
    if not names:
        st.info("Import a dataset first to edit or combine it.")
        return

    selected = st.selectbox("Dataset to edit", names, key="library_edit_dataset")
    item = library[selected]
    frame = item["data"].copy()
    frame_signature = hashlib.sha1(pd.util.hash_pandas_object(frame, index=True).values.tobytes()).hexdigest()[:10]
    st.caption(f"{selected} · {len(frame):,} rows × {len(frame.columns):,} columns")
    columns_key = f"library_drop_columns_{selected}"
    st.session_state[columns_key] = [column for column in st.session_state.get(columns_key, []) if column in frame.columns]
    remove_cols = st.multiselect(
        "Columns to delete", list(frame.columns), key=columns_key,
        help="Choose columns to remove from the edited dataset.",
    )
    edited = frame.drop(columns=remove_cols, errors="ignore")
    render_section_description("Mark rows for deletion in the table, then save the edited dataset below.")
    editor_frame = edited.copy()
    delete_column = "Delete this row"
    while delete_column in editor_frame.columns:
        delete_column = f"_{delete_column}"
    editor_frame.insert(0, delete_column, False)
    changed = st.data_editor(
        editor_frame, hide_index=True, use_container_width=True, num_rows="fixed",
        key=f"library_row_editor_{selected}_{frame_signature}",
        column_config={delete_column: st.column_config.CheckboxColumn("Delete row")},
    )
    delete_mask = changed[delete_column].fillna(False).astype(bool)
    result = changed.loc[~delete_mask, edited.columns].copy()
    out_col, name_col, save_col = st.columns([1.2, 1.5, 1.2])
    with out_col:
        output_mode = st.radio("Save edit as", ["Replace dataset", "Save as new dataset"], key="library_edit_mode", horizontal=True)
    with name_col:
        new_name = st.text_input("New dataset name", value=f"{selected} · edited", key="library_edit_name", disabled=output_mode == "Replace dataset")
    with save_col:
        st.write("")
        if st.button("Save edited dataset", type="primary", key="save_library_edit", use_container_width=True):
            try:
                metadata = [column for column in item.get("metadata_columns", []) if column in result.columns]
                if output_mode == "Replace dataset":
                    replace_dataset(selected, result, metadata_columns=metadata)
                    st.success(f"Updated **{selected}** ({len(result):,} rows).")
                else:
                    actual = register_dataset(result, new_name, metadata_columns=metadata)
                    st.success(f"Saved edited data as **{actual}**.")
                st.rerun()
            except Exception as exc:
                st.error(f"Could not save edited dataset: {exc}")

    st.divider()
    st.subheader("Combine datasets")
    render_section_description("Map incoming columns and validate them before combining records. Choose a new DataDive dataset, an existing library dataset, or an M3G reference database as the destination.")
    destination_options = ["New DataDive dataset", *names, "M3G reference database"]
    destination = st.selectbox("Destination", destination_options, key="library_combine_destination")

    if destination == "M3G reference database":
        from .composition_library_ui import render_m3g_dataset_combination
        render_m3g_dataset_combination()
        return

    if destination == "New DataDive dataset":
        result_name = st.text_input("Combined dataset name", value="Combined dataset", key="library_combine_name")
        source_options = names
    else:
        source_options = [name for name in names if name != destination]

    st.session_state["library_combine_sources"] = [
        name for name in st.session_state.get("library_combine_sources", []) if name in source_options
    ]
    source_names = st.multiselect(
        "Datasets to combine", source_options, default=[], key="library_combine_sources",
        help="Select one or more sources. Map their columns to the output schema below.",
    )
    if not source_names:
        st.info("Select source datasets to map their columns and review the combination.")
        return

    destination_columns = []
    if destination != "New DataDive dataset":
        destination_columns.extend(str(column) for column in library[destination]["data"].columns)
    mapping_rows = []
    for source_name in source_names:
        source_item = library[source_name]
        source_frame = source_item["data"]
        source_metadata = {str(column) for column in source_item.get("metadata_columns", [])}
        for column in source_frame.columns:
            column_name = str(column)
            if column_name not in destination_columns:
                destination_columns.append(column_name)
            if column_name in source_metadata:
                role = "Metadata"
            elif pd.api.types.is_numeric_dtype(source_frame[column]):
                role = "Data"
            else:
                role = "Metadata"
            mapping_rows.append({
                "Source dataset": source_name,
                "Incoming column": column_name,
                "Destination column": column_name,
                "Column role": role,
            })

    ignore_label = "— Ignore —"
    mapping_signature = hashlib.sha1(
        repr((destination, tuple(source_names), tuple(destination_columns))).encode("utf-8")
    ).hexdigest()[:12]
    st.markdown("#### Map and validate columns")
    render_section_description("Rename or align each incoming column to the destination schema. Mark fields as metadata or data, or ignore them.")
    mapping_frame = st.data_editor(
        pd.DataFrame(mapping_rows),
        hide_index=True,
        use_container_width=True,
        num_rows="fixed",
        disabled=["Source dataset", "Incoming column"],
        key=f"library_combine_mapping_{mapping_signature}",
        column_config={
            "Destination column": st.column_config.SelectboxColumn(
                "Destination column", options=[ignore_label, *destination_columns], required=True,
            ),
            "Column role": st.column_config.SelectboxColumn(
                "Column role", options=["Metadata", "Data", "Ignore"], required=True,
            ),
        },
    )

    mapped_frames = []
    mapped_metadata = set()
    mapping_errors = []
    for source_name in source_names:
        source_frame = library[source_name]["data"].copy()
        source_frame.columns = [str(column) for column in source_frame.columns]
        source_mapping = mapping_frame.loc[mapping_frame["Source dataset"] == source_name]
        active_mappings = source_mapping.loc[
            (source_mapping["Column role"] != "Ignore")
            & (source_mapping["Destination column"] != ignore_label)
        ]
        duplicate_targets = active_mappings["Destination column"].duplicated(keep=False)
        if duplicate_targets.any():
            duplicate_names = sorted(set(active_mappings.loc[duplicate_targets, "Destination column"].astype(str)))
            mapping_errors.append(f"{source_name}: multiple incoming columns map to {', '.join(duplicate_names)}.")
        renames = dict(zip(active_mappings["Incoming column"], active_mappings["Destination column"]))
        roles = dict(zip(active_mappings["Destination column"], active_mappings["Column role"]))
        selected_columns = [column for column in source_frame.columns if column in renames]
        mapped_frame = source_frame[selected_columns].rename(columns=renames)
        mapped_frames.append(mapped_frame)
        mapped_metadata.update(column for column, role in roles.items() if role == "Metadata")

    if destination != "New DataDive dataset":
        destination_frame = library[destination]["data"].copy()
        destination_frame.columns = [str(column) for column in destination_frame.columns]
        mapped_frames.insert(0, destination_frame)
        mapped_metadata.update(str(column) for column in library[destination].get("metadata_columns", []))
    combined_preview = pd.concat(mapped_frames, ignore_index=True, sort=False)
    mapped_metadata = [column for column in combined_preview.columns if column in mapped_metadata]
    if not len(combined_preview.columns):
        mapping_errors.append("The mapping excludes every column. Keep at least one metadata or data column.")

    if mapping_errors:
        for error in mapping_errors:
            st.error(error)
        st.warning("Resolve duplicate destination mappings before combining these datasets.")
    else:
        st.success(f"Column mapping is valid · {len(mapped_metadata)} metadata columns · {len(combined_preview.columns) - len(mapped_metadata)} data columns")
    st.caption(f"Mapped preview · {len(combined_preview):,} rows × {len(combined_preview.columns):,} columns")
    st.dataframe(combined_preview.head(12), use_container_width=True, hide_index=True)
    button_label = "Append to destination" if destination != "New DataDive dataset" else "Save combined dataset"
    if st.button(button_label, type="primary", key="combine_library_datasets", use_container_width=True, disabled=bool(mapping_errors)):
        try:
            if destination == "New DataDive dataset":
                actual = register_dataset(combined_preview, result_name, metadata_columns=mapped_metadata)
                st.success(f"Combined datasets saved as **{actual}**.")
            else:
                replace_dataset(destination, combined_preview, metadata_columns=mapped_metadata)
                appended_rows = sum(len(library[name]["data"]) for name in source_names)
                st.success(f"Appended {appended_rows:,} records to **{destination}**.")
            st.rerun()
        except Exception as exc:
            st.error(f"Could not combine datasets: {exc}")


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
                    render_section_description(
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
