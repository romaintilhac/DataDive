"""Shared column mapping and review UI for imported analysis datasets."""

import hashlib
from importlib import resources
from pathlib import Path

import pandas as pd
import streamlit as st
from streamlit.components.v1 import declare_component

from m3g import CompositionDatabase
from utils.data_status_ui import render_current_data_status
from utils.dataset_registry import dataset_display_name, ensure_dataset_registry, is_default_dataset, register_dataset, replace_dataset
from utils.navigation import mark_workflow_step_complete, render_section_description

_mapping_table = declare_component(
    "datadive_dataset_mapping_table",
    path=str(Path(__file__).parent / "dataset_mapping_component"),
)
_role_chips = declare_component(
    "datadive_dataset_role_chips",
    path=str(Path(__file__).parent / "dataset_role_chips_component"),
)


def make_unique_column_names(df):
    """Disambiguate repeated headers while keeping their original text readable."""
    used = set()
    occurrences = {}
    unique_names = []
    for column in df.columns:
        base = str(column)
        count = occurrences.get(base, 0) + 1
        candidate = base if count == 1 else f"{base}.{count}"
        while candidate in used:
            count += 1
            candidate = f"{base}.{count}"
        occurrences[base] = count
        used.add(candidate)
        unique_names.append(candidate)
    result = df.copy()
    result.columns = unique_names
    return result


def prepare_imported_dataframe(df):
    """Pivot common long sample/variable/value exports for mapping and analysis."""
    df = make_unique_column_names(df)
    lower_to_original = {str(column).strip().lower(): column for column in df.columns}
    sample_col = next((lower_to_original[key] for key in ("samplename", "sample_name", "sample", "sampleid", "sample_id") if key in lower_to_original), None)
    variable_col = next((lower_to_original[key] for key in ("itemname", "variable", "analyte", "parameter", "element") if key in lower_to_original), None)
    value_col = next((lower_to_original[key] for key in ("value", "result", "concentration", "measurement") if key in lower_to_original), None)
    if sample_col and variable_col and value_col:
        metadata_cols = [column for column in df.columns if column not in (variable_col, value_col)]
        prepared = df.copy()
        prepared[value_col] = pd.to_numeric(prepared[value_col], errors="coerce")
        prepared = prepared.pivot_table(index=metadata_cols, columns=variable_col, values=value_col, aggfunc="first").reset_index()
        prepared.columns.name = None
        df = prepared
    if sample_col and sample_col in df.columns and sample_col != "Sample":
        df = df.rename(columns={sample_col: "Sample"})
    return make_unique_column_names(df)


def _bundled_variables():
    try:
        data_dir = Path(str(resources.files("m3g").joinpath("data")))
        database = CompositionDatabase(
            data_dir / "reference_compositions.csv",
            data_dir / "variable_definitions.csv",
        )
        return database.composition_columns
    except Exception:
        return []


def _normalize(value):
    return "".join(character.casefold() for character in str(value) if character.isalnum())


def render_raw_dataset_save(*, source_label=None, excluded_source=None):
    """Save the untouched imported dataframe as a named dataset."""
    pending = st.session_state.get("pending_dataset_import")
    if not isinstance(pending, dict) or not isinstance(pending.get("raw_data"), pd.DataFrame):
        return
    source = pending.get("source", "")
    if source_label is not None and source != source_label:
        return
    if excluded_source is not None and source == excluded_source:
        return

    signature = str(pending.get("signature", "raw"))
    if pending.get("raw_dataset_saved_name"):
        st.success(f"Raw dataset **{pending['raw_dataset_saved_name']}** is saved in the shared library.")
        return

    st.markdown("**Save raw dataset**")
    raw_name = st.text_input(
        "Name raw dataset",
        value=pending.get("raw_name", pending.get("name", "Imported dataset")),
        key=f"raw_dataset_name_{hashlib.sha1(signature.encode()).hexdigest()[:10]}",
    )
    if st.button(
        "Save raw dataset to library",
        type="primary",
        key=f"save_raw_dataset_{hashlib.sha1(signature.encode()).hexdigest()[:10]}",
        use_container_width=True,
    ):
        actual_name = register_dataset(pending["raw_data"], raw_name, source)
        st.session_state.edit_workspace_dataset = actual_name
        st.session_state.main_dataset_selector = actual_name
        pending["raw_dataset_saved_name"] = actual_name
        st.session_state.pending_dataset_import = pending
        if source != "GEOROC 2.0 API":
            mark_workflow_step_complete(1)
        saved_frame = ensure_dataset_registry()[actual_name]["data"]
        if not saved_frame.equals(pending["raw_data"]):
            st.error(f"The saved copy of **{actual_name}** does not match the uploaded data.")
        else:
            st.success(f"Saved raw dataset **{actual_name}** · {len(saved_frame):,} rows × {len(saved_frame.columns):,} columns.")
            st.dataframe(saved_frame.head(20), use_container_width=True, hide_index=True)


def render_dataset_import_mapping(source_name=None, *, show_title=True, defer_save=False):
    """Map any library dataset's columns and save a separately named mapped copy."""
    success_message = st.session_state.pop("dataset_import_success_message", None)
    if success_message:
        st.success(success_message)
    if show_title:
        st.header("Map dataset columns")
    library = ensure_dataset_registry()
    pending_upload = st.session_state.get("pending_dataset_import")
    has_pending_upload = isinstance(pending_upload, dict) and pending_upload.get("library_source_name") is None
    names = (["Current upload"] if has_pending_upload else []) + list(library)
    if not names:
        st.info("No datasets are available to map yet. Import a file or save online search results first.")
        return
    if source_name is None:
        current_source = st.session_state.get("mapping_source_dataset")
        if current_source not in names:
            current_source = names[0]
            st.session_state["mapping_source_dataset"] = current_source
        source_name = st.selectbox(
            "Dataset to map", names, index=names.index(current_source), key="mapping_source_dataset",
            format_func=lambda name: dataset_display_name(name, library) if name in library else name,
        )
    elif source_name not in names:
        st.info("Select an available dataset to map.")
        return
    if source_name != "Current upload" and is_default_dataset(library.get(source_name)):
        st.info("Bundled default datasets are read-only. Duplicate this dataset in the library to map an editable copy.")
        return
    pending = st.session_state.get("pending_dataset_import")
    if source_name == "Current upload":
        source_frame = pending["raw_data"].copy()
        source_metadata_columns = set()
    else:
        source_frame = library[source_name]["data"].copy()
        source_metadata_columns = set(library[source_name].get("metadata_columns", []))
    if source_name == "Current upload":
        pass
    elif not isinstance(pending, dict) or pending.get("library_source_name") != source_name:
        pending = {
            "data": prepare_imported_dataframe(source_frame), "raw_data": source_frame.copy(),
            "name": source_name, "raw_name": source_name,
            "source": library[source_name].get("filename", source_name),
            "signature": hashlib.sha1((source_name + source_frame.to_csv(index=False)).encode("utf-8")).hexdigest(),
            "library_source_name": source_name,
        }
        st.session_state.pending_dataset_import = pending
    if not isinstance(pending, dict) or not isinstance(pending.get("data"), pd.DataFrame):
        st.info("Save a raw dataset in File upload or Online search first; it will be available to map here.")
        return
    frame = pending["data"].copy()
    columns = list(frame.columns)
    if not columns:
        st.error("The incoming dataset has no columns to map.")
        return

    token = hashlib.sha1(str(pending.get("signature", "pending")).encode("utf-8")).hexdigest()[:10]
    render_section_description(
        "Review the incoming fields before adding this dataset. Map the sample identifier, preserve metadata, "
        "and map measurements to familiar geochemical variables when possible."
    )
    st.write(f"**{pending.get('name', 'Imported dataset')}** · {pending.get('source', '')} · {len(frame):,} rows × {len(columns):,} columns")
    mapping_table_placeholder = st.empty()

    sample_columns = [column for column in columns if column in source_metadata_columns]
    sample_aliases = {"sample", "samplename", "sampleid", "samplenum", "samplenumber", "specimen", "specimenid", "igsn"}
    if "Sample" in columns and any(
        "".join(character for character in str(column).casefold() if character.isalnum()) in sample_aliases
        for column in source_metadata_columns
    ):
        sample_columns = list(dict.fromkeys([*sample_columns, "Sample"]))
    sample_options = ["None"] + sample_columns
    sample_guess = next(
        (name for name in sample_columns if _normalize(name) in sample_aliases),
        None,
    )
    st.markdown("**Sample identifier**")
    sample_column = st.selectbox(
        "Sample identifier",
        sample_options,
        index=sample_options.index(sample_guess) if sample_guess else 0,
        key=f"dataset_sample_map_{token}",
        label_visibility="collapsed",
    )

    metadata_candidates = [column for column in columns if column != sample_column and column != "None"]
    metadata_defaults = [
        column for column in metadata_candidates
        if not pd.api.types.is_numeric_dtype(frame[column])
    ]
    st.markdown("**Columns to keep as metadata**")
    metadata_key = f"dataset_metadata_cols_{token}_{hashlib.sha1(str(sample_column).encode()).hexdigest()[:6]}"
    saved_metadata = st.session_state.get(metadata_key)
    selected_metadata = (
        [column for column in saved_metadata if column in metadata_candidates]
        if isinstance(saved_metadata, list) else metadata_defaults
    )
    metadata_value = _role_chips(
        items=metadata_candidates,
        selected=selected_metadata,
        role="metadata",
        default=selected_metadata,
        key=metadata_key,
    )
    metadata_columns = (
        [column for column in metadata_value if column in metadata_candidates]
        if isinstance(metadata_value, list) else selected_metadata
    )
    variable_candidates = [
        column for column in columns
        if column != sample_column and column != "None" and column not in metadata_columns
    ]
    numeric_defaults = [
        column for column in variable_candidates
        if pd.api.types.is_numeric_dtype(frame[column])
    ]
    st.markdown("**Columns to keep as data**")
    variable_key = f"dataset_variable_cols_{token}_{hashlib.sha1(repr(tuple(metadata_columns)).encode()).hexdigest()[:6]}"
    saved_variables = st.session_state.get(variable_key)
    selected_variables = (
        [column for column in saved_variables if column in variable_candidates]
        if isinstance(saved_variables, list) else numeric_defaults
    )
    variable_value = _role_chips(
        items=variable_candidates,
        selected=selected_variables,
        role="data",
        default=selected_variables,
        key=variable_key,
    )
    variable_columns = (
        [column for column in variable_value if column in variable_candidates]
        if isinstance(variable_value, list) else selected_variables
    )

    builtin_variables = _bundled_variables()
    default_names = {}
    for column in columns:
        if column == sample_column:
            default_names[column] = "Sample"
        elif column in metadata_columns:
            default_names[column] = str(column)
        elif column in variable_columns:
            default_names[column] = next(
                (name for name in builtin_variables if _normalize(name) == _normalize(column)),
                str(column),
            )
        else:
            default_names[column] = ""
    role_key = hashlib.sha1(
        repr((sample_column, tuple(metadata_columns), tuple(variable_columns))).encode("utf-8")
    ).hexdigest()[:8]
    header_key = f"dataset_mapped_headers_{token}_{role_key}"
    header_values = st.session_state.get(header_key)
    if not isinstance(header_values, list) or len(header_values) != len(columns):
        header_values = [default_names[column] for column in columns]
    role_labels = {"sample": "Sample ID", "metadata": "Metadata", "data": "Data", "excluded": "Excluded"}
    component_columns = []
    for column in columns:
        if column == sample_column:
            role = "sample"
        elif column in metadata_columns:
            role = "metadata"
        elif column in variable_columns:
            role = "data"
        else:
            role = "excluded"
        dtype = frame[column].dtype
        if pd.api.types.is_bool_dtype(dtype):
            detected_type = "bool"
        elif pd.api.types.is_integer_dtype(dtype):
            detected_type = "int"
        elif pd.api.types.is_numeric_dtype(dtype):
            detected_type = "double"
        else:
            detected_type = "str"
        component_columns.append({
            "name": str(column),
            "type": detected_type,
            "role": role,
            "role_label": role_labels[role],
        })
    preview_rows = []
    for row in frame.head(8).itertuples(index=False, name=None):
        preview_rows.append([
            None if value is None or (not isinstance(value, (list, dict)) and pd.isna(value)) else str(value)
            for value in row
        ])
    with mapping_table_placeholder.container():
        edited_header_values = _mapping_table(
            columns=component_columns,
            rows=preview_rows,
            mapped_names=header_values,
            revision=role_key,
            default=header_values,
            key=header_key,
        )
    if isinstance(edited_header_values, list) and len(edited_header_values) == len(columns):
        header_values = edited_header_values
    name_values = dict(zip(columns, header_values))
    def mapped_name(column):
        value = name_values.get(column, "")
        return "" if value is None or pd.isna(value) else str(value).strip()

    metadata_renames = {
        column: mapped_name(column) for column in metadata_columns
    }
    variable_renames = {
        column: mapped_name(column) for column in variable_columns
    }

    all_targets = list(variable_renames.values()) + list(metadata_renames.values())
    if sample_column != "None":
        all_targets.append("Sample")
    blank_targets = [source for source, target in {**metadata_renames, **variable_renames}.items() if not target]
    if blank_targets:
        st.warning(f"Enter a mapped name for selected fields: {', '.join(blank_targets)}.")
    duplicate_targets = sorted({name for name in all_targets if all_targets.count(name) > 1})
    if duplicate_targets:
        st.error(f"More than one column maps to the same output name: {', '.join(duplicate_targets)}. Rename one of them to continue.")

    retained_sources = []
    if sample_column != "None":
        retained_sources.append(sample_column)
    retained_sources.extend(metadata_columns)
    retained_sources.extend(variable_columns)
    output = frame[list(dict.fromkeys(retained_sources))].copy()
    rename_map = {**metadata_renames, **variable_renames}
    if sample_column != "None":
        rename_map[sample_column] = "Sample"
    output = output.rename(columns=rename_map)

    numeric_valid = True
    for column in variable_renames.values():
        if column in output.columns:
            try:
                output[column] = pd.to_numeric(output[column], errors="raise")
            except (TypeError, ValueError):
                numeric_valid = False
                st.error(f"Measurement column {column!r} contains non-numeric values. Edit those values or classify the column as metadata.")

    mapped_metadata = [metadata_renames[column] for column in metadata_columns]
    if sample_column != "None":
        mapped_metadata.append("Sample")
    if defer_save:
        return {
            "data": output,
            "metadata_columns": mapped_metadata,
            "source_name": source_name,
            "source": pending.get("source", ""),
            "valid": not duplicate_targets and not blank_targets and numeric_valid and bool(retained_sources),
            "errors": duplicate_targets + blank_targets,
            "operation": "mapped",
        }

    render_current_data_status(output)
    with st.expander("Preview mapped dataset", expanded=True):
        preview_output = make_unique_column_names(output)
        if duplicate_targets:
            st.caption("Preview headers have temporary suffixes because multiple source columns currently map to the same output name. Resolve the mapping warnings above before saving.")
        st.dataframe(preview_output.head(30), use_container_width=True, hide_index=True)

    st.markdown("**Save mapping result**")
    save_mode = st.radio(
        "Save mapping result",
        ["Save as a new dataset", "Replace source dataset"],
        horizontal=True,
        label_visibility="collapsed",
        key=f"dataset_mapping_save_mode_{token}",
    )
    confirmed_replace = save_mode == "Save as a new dataset"
    if save_mode == "Save as a new dataset":
        dataset_name = st.text_input(
            "Name this mapped dataset",
            value=pending.get("mapped_name", f"{pending.get('name', 'Imported dataset')} (mapped)"),
            key=f"dataset_import_name_{token}",
        )
    else:
        dataset_name = source_name
        st.warning(f"This will replace **{source_name}** in the library with the mapped version.")
        confirmed_replace = st.checkbox(
            f"Replace {source_name} with this mapped dataset",
            key=f"confirm_dataset_mapping_replace_{token}",
        )

    download_col, save_col = st.columns(2)
    with download_col:
        st.download_button(
            "Download mapped dataset",
            output.to_csv(index=False).encode("utf-8"),
            file_name=f"{dataset_name.strip().replace(' ', '_') or 'mapped_dataset'}.csv",
            mime="text/csv",
            key=f"download_mapped_dataset_{token}",
            use_container_width=True,
            disabled=bool(duplicate_targets) or bool(blank_targets) or not numeric_valid or not retained_sources,
        )
    with save_col:
        save_clicked = st.button(
            "Add mapped dataset to library" if save_mode == "Save as a new dataset" else "Replace source dataset",
            type="primary",
            use_container_width=True,
            key=f"commit_dataset_import_{token}",
            disabled=(
                bool(duplicate_targets) or bool(blank_targets) or not numeric_valid
                or not retained_sources or not confirmed_replace or not dataset_name.strip()
            ),
        )
    if save_clicked:
        mapped_metadata = [metadata_renames[column] for column in metadata_columns]
        if sample_column != "None":
            mapped_metadata.append("Sample")
        if save_mode == "Save as a new dataset":
            actual_name = register_dataset(
                output,
                dataset_name,
                pending.get("source", ""),
                metadata_columns=mapped_metadata,
            )
            st.session_state.edit_workspace_dataset = actual_name
            st.session_state.main_dataset_selector = actual_name
            action = "Added"
        else:
            actual_name = replace_dataset(
                source_name,
                output,
                metadata_columns=mapped_metadata,
            )
            action = "Replaced"
        st.session_state.last_saved_dataset_import_signature = pending.get("signature")
        mark_workflow_step_complete(4)
        st.session_state.dataset_query_scope = actual_name
        st.session_state.dataset_import_success_message = (
            f"{action} **{actual_name}** with {len(output):,} rows and {len(output.columns):,} mapped columns."
        )
        st.session_state.pop("pending_dataset_import", None)
        st.rerun()
