"""Shared dataset role controls and previews for import/database pages."""

import pandas as pd
import streamlit as st
import re
import hashlib
from io import BytesIO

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
    rename_dataset,
    duplicate_dataset,
    is_default_dataset,
    dataset_display_name,
)


def _activate_selected_main_dataset():
    selected = st.session_state.get("main_dataset_selector", "")
    activate_main_dataset(selected)
    if selected in ensure_dataset_registry():
        st.session_state.edit_workspace_dataset = selected


def _note_library_download(filename, library_name, dataset_count):
    st.session_state["library_download_notice"] = (
        f"Saved **{library_name}** with {dataset_count} datasets as `{filename}`."
    )


def export_dataset_bytes(frame, export_format):
    if str(export_format).startswith("Excel"):
        output = BytesIO()
        frame.to_excel(output, index=False)
        return output.getvalue(), "xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    return frame.to_csv(index=False).encode("utf-8"), "csv", "text/csv"


def render_library_persistence_controls(mode):
    """Render either the library save controls or the library load controls."""
    pending_name = st.session_state.pop("_pending_dataset_library_name", None)
    if pending_name is not None:
        st.session_state["dataset_library_name"] = pending_name
    load_notice = st.session_state.pop("_dataset_library_load_notice", None) if mode == "load" else None
    library = ensure_dataset_registry()
    path = local_dataset_library_path()
    hosted = is_ephemeral_hosted_mode()
    library_name = st.session_state.get("dataset_library_name", "DataDive library")
    if mode == "save":
        render_page_intro(
            "This hosted session is isolated. Download a backup to keep this library."
            if hosted else "Save this library for future sessions or download a portable backup."
        )
        library_name = st.session_state.get("dataset_library_name", library_name)
    if load_notice and mode == "load":
        st.success(load_notice)
    if mode == "save":
        if hosted:
            st.caption("Hosted sessions do not read or write shared server library files.")
        download_filename = f"{re.sub(r'[^A-Za-z0-9._-]+', '_', library_name.strip()).strip('_') or 'datadive_library'}.zip"
        if hosted:
            st.download_button(
                "💾 Save library", data=serialize_dataset_library(library),
                file_name=download_filename, mime="application/zip",
                key="download_dataset_library_backup", type="primary",
                use_container_width=True, disabled=not library or not library_name.strip(),
                on_click=_note_library_download,
                args=(download_filename, library_name.strip(), len(library)),
            )
            download_notice = st.session_state.pop("library_download_notice", None)
            if download_notice:
                st.success(download_notice)
        else:
            if st.button(
                "💾 Save library", key="save_dataset_library_locally", type="primary",
                use_container_width=True, disabled=not library or not library_name.strip(),
            ):
                try:
                    saved_path = save_dataset_library_locally()
                    st.success(f"Saved **{library_name.strip()}** with {len(library)} datasets to `{saved_path}`.")
                except Exception as exc:
                    st.error(f"Could not save the dataset library: {exc}")
            st.download_button(
                "📤 Download a copy", data=serialize_dataset_library(library),
                file_name=download_filename, mime="application/zip",
                key="download_dataset_library_backup", type="secondary",
                disabled=not library or not library_name.strip(),
            )

    if mode == "load":
        render_page_intro("Load a library by replacing the current library or combining it with the current library.")
        st.markdown("**📥 Choose a library to load**")
        uploaded_library = st.file_uploader(
            "Choose a DataDive library file (.zip)", type=["zip"], key="load_dataset_library_file",
        )
        pending_archive = uploaded_library.getvalue() if uploaded_library is not None else None
        if pending_archive:
            st.info(f"Ready to load **{uploaded_library.name}**. Choose what to do with the current library.")
            load_mode = st.radio(
                "Choose how to load it", ["Replace current library", "Combine with current library"],
                key="load_dataset_library_mode",
                help="Combining keeps existing items and renames loaded datasets or relational databases when names conflict.",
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
                    "📥 Confirm and load library", type="primary",
                    key="confirm_load_dataset_library_archive", use_container_width=True,
                    disabled=not confirmed_replace,
                ):
                    try:
                        count, loaded_name = load_dataset_library_archive(
                            pending_archive, merge=load_mode == "Combine with current library",
                        )
                        st.session_state["_dataset_library_load_notice"] = (
                            f"Loaded {count} library items from **{loaded_name}** into this session. "
                            + ("Download a library copy to keep it." if hosted else "Save the library to keep it across future sessions.")
                        )
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Could not load the library: {exc}")
            with cancel_col:
                st.caption("Choose another file above to change the selection.")

    if mode == "reset":
        render_page_intro("Reset the current DataDive library, including relational GeoPackage databases.")
        st.warning(
            "This clears the current session dataset and relational database library."
            if hosted else
            "This clears all datasets and relational databases from the current session and deletes the saved local library file."
        )
        confirmed_reset = st.checkbox(
            "I understand this will clear the current DataDive library",
            key="confirm_reset_dataset_library",
        )
        if st.button("↻ Confirm reset library", key="reset_dataset_library", type="secondary", disabled=not confirmed_reset):
            try:
                reset_dataset_library_locally()
                st.session_state.library_persistence_mode = None
                st.success("The current DataDive dataset library has been reset.")
                st.rerun()
            except Exception as exc:
                st.error(f"Could not reset the dataset library: {exc}")

    load_error = st.session_state.get("dataset_library_load_error")
    if mode == "load" and load_error:
        st.error(f"The saved dataset library could not be loaded: {load_error}")


def _render_library_persistence_entry():
    """Render the active save or load workspace inline."""
    active_mode = st.session_state.get("library_persistence_mode")
    if active_mode:
        heading_col, close_col = st.columns([5, 2])
        with heading_col:
            st.subheader({"save": "💾 Save library", "load": "📥 Load library", "reset": "↻ Reset library"}[active_mode])
        with close_col:
            if st.button("← Back to library", key="close_library_persistence", type="tertiary"):
                st.session_state.library_persistence_mode = None
                st.rerun()
        render_library_persistence_controls(active_mode)


def render_dataset_editor(selected=None, *, defer_save=False):
    """Edit rows in one library dataset and optionally return the working result."""
    library = ensure_dataset_registry()
    pending = st.session_state.get("pending_dataset_import")
    has_pending = isinstance(pending, dict) and isinstance(pending.get("data"), pd.DataFrame) and pending.get("library_source_name") is None
    names = (["Current upload"] if has_pending else []) + list(library)
    if not names:
        st.info("Import a dataset first to edit it.")
        return
    if selected not in names:
        selected = names[0]
    if selected == "Current upload":
        item = {"data": pending["data"], "metadata_columns": []}
    else:
        item = library[selected]
        if is_default_dataset(item):
            st.info("Bundled default datasets are read-only. Duplicate this dataset in the library to edit a copy.")
            return
    frame = item["data"].copy()
    frame_signature = hashlib.sha1(pd.util.hash_pandas_object(frame, index=True).values.tobytes()).hexdigest()[:10]
    st.caption(f"{selected} · {len(frame):,} rows × {len(frame.columns):,} columns")
    render_section_description("Edit cells, paste data from a spreadsheet, and add or delete rows. Column selection and mapping are handled in Map columns.")
    result = st.data_editor(
        frame, hide_index=True, use_container_width=True, num_rows="dynamic",
        key=f"library_row_editor_{selected}_{frame_signature}",
    )
    metadata = [column for column in item.get("metadata_columns", []) if column in result.columns]
    if defer_save:
        return {
            "data": result,
            "metadata_columns": metadata,
            "source_name": selected,
            "source": pending.get("source", "") if selected == "Current upload" else item.get("filename", ""),
            "valid": True,
            "errors": [],
            "operation": "edited",
        }
    out_col, name_col, save_col = st.columns([1.2, 1.5, 1.2])
    with out_col:
        output_modes = ["Save as new dataset"] if selected == "Current upload" else ["Replace dataset", "Save as new dataset"]
        output_mode = st.radio("Save edit as", output_modes, key=f"library_edit_mode_{hashlib.sha1(selected.encode()).hexdigest()[:8]}", horizontal=True)
    with name_col:
        new_name = st.text_input(
            "Name edited dataset", value=f"{selected} · edited",
            key=f"library_edit_name_{hashlib.sha1(selected.encode()).hexdigest()[:8]}",
            disabled=output_mode == "Replace dataset",
        )
    with save_col:
        st.write("")
        if st.button("Save edited dataset", type="primary", key="save_library_edit", use_container_width=True):
            try:
                if output_mode == "Replace dataset":
                    replace_dataset(selected, result, metadata_columns=metadata)
                    st.success(f"Updated **{selected}** ({len(result):,} rows).")
                else:
                    actual = register_dataset(result, new_name, pending.get("source", "") if selected == "Current upload" else "", metadata_columns=metadata)
                    st.success(f"Saved edited data as **{actual}**.")
                st.rerun()
            except Exception as exc:
                st.error(f"Could not save edited dataset: {exc}")



def render_dataset_combiner():
    """Combine mapped datasets into a new or replacement library entry."""
    library = ensure_dataset_registry()
    names = list(library)
    if not names:
        st.info("Import a dataset first to combine it.")
        return
    st.divider()
    st.subheader("🔀 Combine datasets")
    render_section_description("Map incoming columns and validate them before combining records. Save the result as a new dataset or replace an existing dataset.")
    output_mode = st.radio(
        "Combination result",
        ["Save as a new dataset", "Replace selected dataset"],
        key="library_combine_output_mode",
        horizontal=True,
    )

    target_name = None
    if output_mode == "Save as a new dataset":
        result_name = st.text_input("Name combined dataset", value="Combined dataset", key="library_combine_name")
        source_options = names
    else:
        replace_options = [name for name in names if not is_default_dataset(library[name])]
        if not replace_options:
            st.info("There are no editable datasets available to replace. Save the combination as a new dataset instead.")
            return
        target_name = st.selectbox(
            "Dataset to replace", replace_options, key="library_combine_target",
            format_func=lambda name: dataset_display_name(name, library),
        )
        source_options = [name for name in names if name != target_name]

    st.session_state["library_combine_sources"] = [
        name for name in st.session_state.get("library_combine_sources", []) if name in source_options
    ]
    source_names = st.multiselect(
        "Datasets to combine", source_options, default=[], key="library_combine_sources",
        help="Select one or more sources. Map their columns to the output schema below.",
        format_func=lambda name: dataset_display_name(name, library),
    )
    if not source_names:
        st.info("Select source datasets to map their columns and review the combination.")
        return

    destination_columns = []
    if target_name is not None:
        destination_columns.extend(str(column) for column in library[target_name]["data"].columns)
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
        repr((output_mode, target_name, tuple(source_names), tuple(destination_columns))).encode("utf-8")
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

    if target_name is not None:
        destination_frame = library[target_name]["data"].copy()
        destination_frame.columns = [str(column) for column in destination_frame.columns]
        mapped_frames.insert(0, destination_frame)
        mapped_metadata.update(str(column) for column in library[target_name].get("metadata_columns", []))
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
    confirmed_replace = True
    if target_name is not None:
        st.warning(f"This will replace **{dataset_display_name(target_name, library)}** with the existing records plus the selected datasets.")
        confirmed_replace = st.checkbox(
            f"Replace {dataset_display_name(target_name, library)} with this combination",
            key="confirm_library_combine_replace",
        )
    button_label = "Replace selected dataset" if target_name is not None else "Save combined dataset"
    if st.button(
        button_label, type="primary", key="combine_library_datasets", use_container_width=True,
        disabled=bool(mapping_errors) or not confirmed_replace or (output_mode == "Save as a new dataset" and not result_name.strip()),
    ):
        try:
            if target_name is None:
                actual = register_dataset(combined_preview, result_name, metadata_columns=mapped_metadata)
                st.success(f"Combined datasets saved as **{actual}**.")
            else:
                replace_dataset(target_name, combined_preview, metadata_columns=mapped_metadata)
                appended_rows = sum(len(library[name]["data"]) for name in source_names)
                st.success(f"Replaced **{target_name}** with the combined dataset, including {appended_rows:,} incoming rows.")
            st.rerun()
        except Exception as exc:
            st.error(f"Could not combine datasets: {exc}")

def render_dataset_library(*, show_management_links=False):
    """Show named datasets, analysis/comparison roles, and per-dataset previews."""
    pending_name = st.session_state.pop("_pending_dataset_library_name", None)
    if pending_name is not None:
        st.session_state["dataset_library_name"] = pending_name
    st.session_state.setdefault("dataset_library_name", "My DataDive library")
    st.markdown(
        "<style>.st-key-dataset-library-panel { background: #f3f5f7; "
        "border: 1px solid #e3e7eb; border-radius: 0.75rem; "
        "padding: 1.25rem 1.5rem; }"
        ".dataset-library-heading { font-size:1.6rem;font-weight:750;line-height:1.2;color:#123B63;margin:.25rem 0 .75rem; }"
        ".st-key-library_panel_combine_datasets button { background:#087f75;color:#fff;border-color:#087f75; }"
        ".st-key-library_panel_combine_datasets button:hover { background:#06675f;color:#fff;border-color:#06675f; }"
        ".st-key-open_library_save button,.st-key-open_library_load button,"
        ".st-key-open_library_reset button,.st-key-close_library_persistence button,"
        "button[kind='tertiary'],button[data-testid='stBaseButton-tertiary'] { font-weight:700 !important; }"
        ".st-key-close_library_persistence button { background:transparent !important;color:#4b5563 !important;border-color:transparent !important; }"
        "button[kind='tertiary'] p,button[data-testid='stBaseButton-tertiary'] p { font-weight:700 !important; }</style>",
        unsafe_allow_html=True,
    )
    with st.container(key="dataset-library-panel"):
        if show_management_links:
            heading_col, save_col, load_col, reset_col, add_col = st.columns([3.4, 1.3, 1.3, 1.4, 2.2], vertical_alignment="center")
            with heading_col:
                st.markdown('<div class="dataset-library-heading">📚 Dataset library</div>', unsafe_allow_html=True)
                if st.session_state.get("library_persistence_mode") in (None, "save"):
                    st.text_input("Library name", key="dataset_library_name")
            active_mode = st.session_state.get("library_persistence_mode")
            with save_col:
                if st.button("💾 Save library", key="open_library_save", type="tertiary", help="Choose a name and download this library"):
                    st.session_state.library_persistence_mode = "save"
                    st.rerun()
            with load_col:
                if st.button("📥 Load library", key="open_library_load", type="tertiary", help="Load or combine a library"):
                    st.session_state.library_persistence_mode = "load"
                    st.rerun()
            with reset_col:
                if st.button("↻ Reset library", key="open_library_reset", type="tertiary", help="Clear this library"):
                    st.session_state.library_persistence_mode = "reset"
                    st.rerun()
            with add_col:
                if st.button("＋ Add dataset / GeoPackage", type="primary", key="library_panel_import_dataset", use_container_width=True):
                    st.session_state.manage_open_section = "import"
                    st.session_state.library_persistence_mode = None
                    st.rerun()
        else:
            st.markdown('<div class="dataset-library-heading">📚 Dataset library</div>', unsafe_allow_html=True)
        if show_management_links and st.session_state.get("library_persistence_mode"):
            _render_library_persistence_entry()
            return
        if show_management_links:
            st.success(
                "Built-in Pyrolite reference compositions · "
                "[Explore Pyrolite](https://pyrolite.readthedocs.io/)",
                icon="🧪",
            )
        dataset_library = ensure_dataset_registry()
        dataset_names = list(dataset_library)
        relational_items = st.session_state.setdefault("relational_database_library", {})
        if relational_items and not show_management_links:
            st.markdown(f"#### Relational databases · {len(relational_items)}")
            st.caption("GeoPackage databases can be opened or downloaded here.")
            for database_name, database_item in relational_items.items():
                with st.container(border=True):
                    name_col, open_col, download_col = st.columns([3, 1, 1], vertical_alignment="center")
                    with name_col:
                        st.markdown(f"**{database_name}**")
                        st.caption(database_item.get("filename", f"{database_name}.gpkg"))
                    with open_col:
                        if st.button(f"Open", key=f"open_relational_library_{database_name}", use_container_width=True):
                            st.session_state.relational_library_open_content = database_item["content"]
                            st.session_state.relational_library_open_name = database_item.get("filename", f"{database_name}.gpkg")
                            st.switch_page("pages/11_Relational_Database.py")
                    with download_col:
                        st.download_button(
                            "Download .gpkg", database_item["content"],
                            file_name=database_item.get("filename", f"{database_name}.gpkg"),
                            mime="application/geopackage+sqlite3",
                            key=f"download_relational_library_{database_name}", use_container_width=True,
                        )
        if not dataset_names and not (show_management_links and relational_items):
            if relational_items:
                st.info("Your library contains relational GeoPackage databases. Open one above to browse its records or prepare data for plotting.")
                return
            st.info("No datasets have been imported yet. Upload a file or search an online source to add records to your library.")
            return

        current_main = st.session_state.get("main_dataset_name")
        if dataset_names and current_main not in dataset_names:
            current_main = dataset_names[0]
            activate_main_dataset(current_main)
        if show_management_links:
            def overview_type(item):
                source_label = f"{item.get('source', '')} {item.get('filename', '')}".casefold()
                if "pyrolite" in source_label and "reference" in source_label:
                    return "Built-in Pyrolite reference"
                if "geopackage" in source_label or ".gpkg" in source_label:
                    return "GeoPackage database"
                return "Dataset"

            overview_entries = [("dataset", name) for name in dataset_names]
            overview_entries.extend(("geopackage", name) for name in relational_items)
            overview_rows = []
            for entry_type, name in overview_entries:
                if entry_type == "dataset":
                    overview_rows.append({
                        "Dataset": dataset_display_name(name, dataset_library),
                        "Records": f"{len(dataset_library[name]['data']):,}",
                        "Type": overview_type(dataset_library[name]),
                    })
                else:
                    overview_rows.append({
                        "Dataset": name,
                        "Records": "—",
                        "Type": "GeoPackage database",
                    })
            table_version = st.session_state.get("library_overview_version", 0)
            overview_event = st.dataframe(
                pd.DataFrame(overview_rows), use_container_width=True, hide_index=True,
                key=f"library_overview_table_{table_version}",
                on_select="rerun", selection_mode="multi-row",
            )
            st.caption("Select one or more rows in the overview to use the actions below.")
            st.caption("Types: built-in Pyrolite reference, dataset, or GeoPackage database. Select a GeoPackage row to preview or export it.")
            selected_rows = getattr(getattr(overview_event, "selection", None), "rows", [])
            selected_entries = [overview_entries[index] for index in selected_rows if 0 <= index < len(overview_entries)]
            selected_for_management = [name for kind, name in selected_entries if kind == "dataset"]
            selected_geopackages = [name for kind, name in selected_entries if kind == "geopackage"]
            selected_main = selected_for_management[0] if len(selected_for_management) == 1 else current_main
            analysis_main = current_main
            selected_comparisons = [name for name in st.session_state.get("comparison_dataset_names", []) if name in dataset_names]
        else:
            if not dataset_names:
                return
            if st.session_state.get("main_dataset_selector") not in dataset_names:
                st.session_state["main_dataset_selector"] = dataset_names[0]
            selected_main = st.selectbox(
                "Main analysis dataset", dataset_names, index=dataset_names.index(current_main),
                key="main_dataset_selector", on_change=_activate_selected_main_dataset,
                format_func=lambda name: dataset_display_name(name, dataset_library),
                help="This dataset is used by Data Processing and as the primary dataset in Plots & diagrams and Statistical analysis.",
            )
            if selected_main != st.session_state.get("main_dataset_name"):
                activate_main_dataset(selected_main)
                st.session_state.edit_workspace_dataset = selected_main
            analysis_main = selected_main
            compare_options = [name for name in dataset_names if name != selected_main]
            valid_comparisons = [name for name in st.session_state.get("comparison_dataset_names", []) if name in compare_options]
            saved_comparisons = st.session_state.get("comparison_dataset_selector", valid_comparisons)
            st.session_state.comparison_dataset_selector = [
                name for name in saved_comparisons if name in compare_options
            ]
            selected_comparisons = st.multiselect(
                "Datasets to include for comparison", compare_options,
                key="comparison_dataset_selector",
                format_func=lambda name: dataset_display_name(name, dataset_library),
                help="Comparison datasets are available alongside the main dataset in visualizations and statistics.",
            )
            st.session_state.comparison_dataset_names = selected_comparisons
            selected_for_management = []
            selected_geopackages = []
            selected_entries = []

        if show_management_links:
            read_only_selected = [name for name in selected_for_management if is_default_dataset(dataset_library[name])]
            if read_only_selected:
                read_only_labels = ", ".join(dataset_display_name(name, dataset_library) for name in read_only_selected)
                st.info(f"{read_only_labels} are read-only. Duplicate a dataset to create an editable copy.")

        if not show_management_links:
            role_rows = []
            for name in dataset_names:
                item = dataset_library[name]
                role_rows.append({
                    "Dataset": dataset_display_name(name, dataset_library),
                    "Records": len(item["data"]),
                    "Role": "Main analysis" if name == analysis_main else ("Comparison" if name in selected_comparisons else "Available"),
                })
            st.dataframe(pd.DataFrame(role_rows), use_container_width=True, hide_index=True)

        if show_management_links:
            rename_col, edit_col, format_col, export_col, spacer_col, combine_col, duplicate_col, delete_col = st.columns(
                [1.0, 0.8, 0.9, 0.8, 1.2, 1.1, 1.1, 1.0]
            )
            selected_one = (
                selected_for_management[0]
                if len(selected_entries) == 1 and len(selected_for_management) == 1 else None
            )
            selected_geopackage = (
                selected_geopackages[0]
                if len(selected_entries) == 1 and len(selected_geopackages) == 1 else None
            )
            selected_is_read_only = selected_one is not None and is_default_dataset(dataset_library[selected_one])
            selected_are_read_only = any(is_default_dataset(dataset_library[name]) for name in selected_for_management)
            with rename_col:
                if st.button("✏️ Rename", key="library_panel_rename_dataset", disabled=selected_one is None or selected_is_read_only, use_container_width=True):
                    st.session_state.library_pending_rename = selected_one
                    st.rerun()
            with edit_col:
                if st.button(
                    "🛠️ Open / edit", key="library_panel_edit_dataset", use_container_width=True,
                    disabled=(selected_entries == [] or len(selected_entries) != 1 or selected_is_read_only),
                ):
                    if selected_one is not None:
                        st.session_state.edit_workspace_dataset = selected_one
                        st.session_state.library_persistence_mode = None
                        st.switch_page("pages/4_Edit_Datasets.py")
                    elif selected_geopackage is not None:
                        database_item = relational_items[selected_geopackage]
                        st.session_state.relational_library_open_content = database_item["content"]
                        st.session_state.relational_library_open_name = database_item.get(
                            "filename", f"{selected_geopackage}.gpkg"
                        )
                        st.switch_page("pages/11_Relational_Database.py")
            if selected_one:
                export_frame = dataset_library[selected_one]["data"]
                with format_col:
                    export_format = st.selectbox("Export format", ["CSV", "Excel"], key="library_panel_export_format_dataset", label_visibility="collapsed")
                export_data, export_ext, export_mime = export_dataset_bytes(export_frame, export_format)
                with export_col:
                    st.download_button("📤 Export", export_data, f"{selected_one.strip().replace(' ', '_')}.{export_ext}", export_mime, key="library_panel_export_dataset", use_container_width=True)
            elif selected_geopackage:
                database_item = relational_items[selected_geopackage]
                with format_col:
                    st.selectbox(
                        "Export format", ["GeoPackage (.gpkg)"],
                        key="library_panel_export_format_geopackage", label_visibility="collapsed",
                    )
                with export_col:
                    st.download_button(
                        "📤 Export", database_item["content"],
                        file_name=database_item.get("filename", f"{selected_geopackage}.gpkg"),
                        mime="application/geopackage+sqlite3", key="library_panel_export_geopackage",
                        use_container_width=True,
                    )
            else:
                with format_col:
                    st.selectbox("Export format", ["CSV", "Excel", "GeoPackage (.gpkg)"], key="library_panel_export_format_disabled", disabled=True, label_visibility="collapsed")
                with export_col:
                    st.button("📤 Export", key="library_panel_export_dataset_disabled", disabled=True, use_container_width=True)
            with combine_col:
                if st.button("🔀 Combine", key="library_panel_combine_datasets", disabled=len(selected_for_management) < 2 or bool(selected_geopackages)):
                    st.session_state.library_combine_destination = "New DataDive dataset"
                    st.session_state.library_combine_sources = list(selected_for_management)
                    st.session_state.manage_open_section = "combine"
                    st.session_state.library_persistence_mode = None
                    st.rerun()
            with duplicate_col:
                if st.button("📄 Duplicate", key="library_panel_duplicate_dataset", disabled=not selected_for_management or bool(selected_geopackages)):
                    copied_names = [duplicate_dataset(name) for name in selected_for_management]
                    st.session_state.library_overview_version = st.session_state.get("library_overview_version", 0) + 1
                    st.session_state["_dataset_library_action_notice"] = (
                        "Created copies: " + ", ".join(f"**{name}**" for name in copied_names) + "."
                    )
                    st.rerun()
            with delete_col:
                if st.button("❌ Delete", key="library_panel_delete_dataset", disabled=not selected_for_management or bool(selected_geopackages) or selected_are_read_only):
                    st.session_state.library_pending_delete = list(selected_for_management)
                    st.session_state.pop("confirm_library_dataset_delete", None)

            action_notice = st.session_state.pop("_dataset_library_action_notice", None)
            if action_notice:
                st.success(action_notice)

            pending_rename = st.session_state.get("library_pending_rename")
            if pending_rename in dataset_names and not is_default_dataset(dataset_library[pending_rename]):
                st.markdown(f"Rename **{pending_rename}**")
                rename_col_input, rename_col_confirm, rename_col_cancel = st.columns([3, 1, 1])
                rename_key = f"library_rename_value_{hashlib.sha1(pending_rename.encode()).hexdigest()[:10]}"
                with rename_col_input:
                    proposed_name = st.text_input("New dataset name", value=pending_rename, key=rename_key)
                with rename_col_confirm:
                    if st.button("Save name", type="primary", key="confirm_library_rename", use_container_width=True):
                        try:
                            renamed = rename_dataset(pending_rename, proposed_name)
                            st.session_state.library_overview_version = st.session_state.get("library_overview_version", 0) + 1
                            st.session_state["_dataset_library_action_notice"] = f"Renamed dataset to **{renamed}**."
                            st.session_state.pop("library_pending_rename", None)
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Could not rename the dataset: {exc}")
                with rename_col_cancel:
                    if st.button("Cancel", key="cancel_library_rename", use_container_width=True):
                        st.session_state.pop("library_pending_rename", None)
                        st.rerun()

            pending_delete = st.session_state.get("library_pending_delete")
            if (
                isinstance(pending_delete, list) and pending_delete
                and all(name in dataset_names and not is_default_dataset(dataset_library[name]) for name in pending_delete)
            ):
                dataset_list = ", ".join(f"**{name}**" for name in pending_delete)
                st.warning(f"Delete {dataset_list} from this library? This removes these datasets from the current library.")
                confirm_delete = st.checkbox("Confirm dataset deletion", key="confirm_library_dataset_delete")
                confirm_col, cancel_col = st.columns(2)
                with confirm_col:
                    if st.button("❌ Confirm delete", type="secondary", key="confirm_library_dataset_delete_button", disabled=not confirm_delete):
                        for name in pending_delete:
                            remove_dataset(name)
                        st.session_state.pop("library_pending_delete", None)
                        st.session_state.library_overview_version = st.session_state.get("library_overview_version", 0) + 1
                        st.rerun()
                with cancel_col:
                    if st.button("Cancel delete", key="cancel_library_dataset_delete_button"):
                        st.session_state.pop("library_pending_delete", None)
                        st.session_state.pop("confirm_library_dataset_delete", None)
                        st.rerun()
            elif pending_delete:
                st.session_state.pop("library_pending_delete", None)
                st.session_state.pop("confirm_library_dataset_delete", None)
        if show_management_links and selected_geopackages and len(selected_entries) == 1:
            preview_database_name = selected_geopackages[0]
            preview_database = relational_items[preview_database_name]
            st.markdown(f"**Preview: {preview_database_name}** · GeoPackage database")
            file_name = preview_database.get("filename", f"{preview_database_name}.gpkg")
            file_size = len(preview_database.get("content", b""))
            st.caption(f"{file_name} · {file_size:,} bytes · Select **GeoPackage (.gpkg)** above to export the database.")
        elif show_management_links and selected_geopackages:
            st.info("Select one item at a time to preview or export it.")
        else:
            preview_candidates = selected_for_management if show_management_links and selected_for_management else [selected_main]
            preview_name = next(iter(preview_candidates), None)
            if preview_name is not None:
                selected_frame = dataset_library[preview_name]["data"]
                st.markdown(f"**Preview: {dataset_display_name(preview_name, dataset_library)}** · {len(selected_frame):,} rows × {len(selected_frame.columns):,} columns")
                st.dataframe(selected_frame.head(20), use_container_width=True, hide_index=True)

        for name in dataset_names:
            item = dataset_library[name]
            role = "Main analysis" if name == analysis_main else ("Comparison" if name in selected_comparisons else "Available")
            with st.expander(f"{dataset_display_name(name, dataset_library)} · {role} · {len(item['data']):,} records"):
                if item.get("filename"):
                    st.caption(f"Imported from: {item['filename']}")
                lineage = item.get("lineage", [])
                if lineage:
                    with st.expander("Dataset history", expanded=False):
                        st.caption("Inspired by GCDkit’s focus on data management and recalculation ([source](https://gcdkit.org/)). DataDive records library actions here. Timestamps use UTC; this is a working history, not a cryptographic audit log.")
                        for event in lineage:
                            when = event.get("time_utc", "")
                            action = event.get("action", "Dataset action")
                            details = event.get("details", "")
                            st.markdown(f"- **{action}** · {when}  \n  {details}")
                if is_default_dataset(item):
                    render_section_description("Bundled reference dataset · read-only. Duplicate this dataset to create an editable copy.")
                st.dataframe(item["data"].head(20), use_container_width=True, hide_index=True)
                if show_management_links:
                    preview_rename_col, preview_edit_col, preview_format_col, preview_export_col, preview_spacer_col, preview_duplicate_col, preview_delete_col = st.columns(
                        [1.0, 0.8, 0.9, 0.8, 2.0, 1.1, 1.0]
                    )
                    with preview_rename_col:
                        read_only_default = is_default_dataset(item)
                        if st.button("✏️ Rename", key=f"rename_preview_{name}", use_container_width=True, disabled=read_only_default):
                            st.session_state.library_pending_rename = name
                            st.rerun()
                    with preview_edit_col:
                        if st.button("🛠️ Edit", key=f"edit_preview_{name}", use_container_width=True, disabled=read_only_default):
                            st.session_state.edit_workspace_dataset = name
                            st.session_state.library_persistence_mode = None
                            st.switch_page("pages/4_Edit_Datasets.py")
                    with preview_format_col:
                        preview_export_format = st.selectbox(
                            "Export format", ["CSV", "Excel"],
                            key=f"export_format_{name}", label_visibility="collapsed",
                        )
                    preview_export_data, preview_export_ext, preview_export_mime = export_dataset_bytes(item["data"], preview_export_format)
                    with preview_export_col:
                        st.download_button(
                            "Export", preview_export_data,
                            file_name=f"{name.strip().replace(' ', '_')}.{preview_export_ext}", mime=preview_export_mime,
                            key=f"download_dataset_{name}", use_container_width=True,
                        )
                    with preview_duplicate_col:
                        if st.button("📄 Duplicate", key=f"duplicate_preview_{name}"):
                            copied_name = duplicate_dataset(name)
                            st.session_state.library_overview_version = st.session_state.get("library_overview_version", 0) + 1
                            st.session_state["_dataset_library_action_notice"] = f"Created **{copied_name}** as a copy."
                            st.rerun()
                    with preview_delete_col:
                        if st.button("❌ Delete", key=f"delete_preview_{name}", disabled=read_only_default):
                            st.session_state.library_pending_delete = [name]
                            st.session_state.pop("confirm_library_dataset_delete", None)
                            st.rerun()
                else:
                    st.download_button(
                        f"📤 Download {name}", item["data"].to_csv(index=False).encode("utf-8"),
                        file_name=f"{name.strip().replace(' ', '_')}.csv", mime="text/csv",
                        key=f"download_dataset_{name}",
                    )
