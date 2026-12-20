"""Shared column mapping and review UI for imported analysis datasets."""

import hashlib
from pathlib import Path

import pandas as pd
import streamlit as st
from utils.plot_formatting import render_dataframe
from streamlit.components.v1 import declare_component

from utils.data_status_ui import render_current_data_status
from utils.dataset_registry import dataset_display_name, ensure_dataset_registry, is_default_dataset, register_dataset, replace_dataset
from utils.navigation import render_section_description
from utils.name_prompt import render_name_prompt, request_name_prompt
from utils.dataset_library_ui import export_dataset_bytes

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
    prompt_id = f"raw_dataset_{hashlib.sha1(signature.encode()).hexdigest()[:10]}"
    if st.button(
        "Save dataset",
        type="primary",
        key=f"save_raw_dataset_{hashlib.sha1(signature.encode()).hexdigest()[:10]}",
        width="stretch",
    ):
        request_name_prompt(prompt_id, pending.get("raw_name", pending.get("name", "Imported dataset")))

    def save_raw(actual_name):
        actual_name = register_dataset(pending["raw_data"], actual_name, source)
        st.session_state.edit_workspace_dataset = actual_name
        st.session_state.main_dataset_selector = actual_name
        pending["raw_dataset_saved_name"] = actual_name
        st.session_state.pending_dataset_import = pending
        saved_frame = ensure_dataset_registry()[actual_name]["data"]
        if not saved_frame.equals(pending["raw_data"]):
            raise ValueError(f"The saved copy of {actual_name} does not match the uploaded data.")
        return None

    notice = render_name_prompt(prompt_id, title="Save raw dataset", label="Dataset name", default_name=pending.get("raw_name", pending.get("name", "Imported dataset")), on_submit=save_raw)
    if notice:
        st.success(notice)
        saved = pending.get("raw_dataset_saved_name")
        if saved in ensure_dataset_registry():
            render_dataframe(ensure_dataset_registry()[saved]["data"].head(20), width="stretch", hide_index=True)


def render_dataset_import_mapping(
    source_name=None, *, show_title=True, defer_save=False, source_frame=None,
    source_metadata_columns=None, source_label=None, source_signature=None,
    inline_save_name=False, forced_metadata_columns=None, forced_data_columns=None,
    columns_after_sample=None, hide_role_candidates=None,
):
    """Map any library dataset's columns and save a separately named mapped copy."""
    success_message = st.session_state.pop("dataset_import_success_message", None)
    if success_message:
        st.success(success_message)
    if show_title:
        st.header("Map dataset columns")
    library = ensure_dataset_registry()
    direct_source = isinstance(source_frame, pd.DataFrame)
    if direct_source:
        source_name = source_name or "Incoming dataset"
        source_frame = source_frame.copy()
        source_metadata_columns = set(source_metadata_columns or [])
        signature = source_signature or hashlib.sha1(
            (str(source_name) + source_frame.to_csv(index=False)).encode("utf-8")
        ).hexdigest()
        pending = {
            "data": source_frame.copy(), "raw_data": source_frame.copy(),
            "name": source_name, "raw_name": source_name,
            "source": source_label or source_name, "signature": signature,
        }
    else:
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
        if source_name != "Current upload" and (
            not isinstance(pending, dict) or pending.get("library_source_name") != source_name
        ):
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
    forced_metadata_columns = set(forced_metadata_columns or []) & set(columns)
    forced_data_columns = set(forced_data_columns or []) & set(columns)
    hidden_role_candidates = set(hide_role_candidates or []) & set(columns)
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

    sample_aliases = {"sample", "samplename", "sampleid", "samplenum", "samplenumber", "specimen", "specimenid", "igsn"}
    # Any incoming field can serve as an identifier, including numeric IDs or
    # columns whose names do not use a familiar sample/specimen label.
    sample_columns = list(columns)
    sample_options = ["None"] + sample_columns
    sample_guess = next((name for name in sample_columns if _normalize(name) in sample_aliases), None)
    if sample_guess is None:
        sample_guess = next((name for name in sample_columns if any(_normalize(name).endswith(alias) for alias in sample_aliases)), None)
    st.markdown("**Sample identifier**")
    sample_column = st.selectbox(
        "Sample identifier",
        sample_options,
        index=sample_options.index(sample_guess) if sample_guess else 0,
        key=f"dataset_sample_map_{token}",
        label_visibility="collapsed",
    )

    if columns_after_sample:
        prioritized_sources = [
            column for column in columns_after_sample
            if column in columns and column != sample_column
        ]
        leading_sources = [sample_column] if sample_column != "None" else []
        leading_sources.extend(column for column in prioritized_sources if column not in leading_sources)
        leading_sources.extend(column for column in columns if column not in leading_sources)
        frame = frame[leading_sources].copy()
        columns = list(frame.columns)

    metadata_candidates = [
        column for column in columns
        if column != sample_column and column != "None" and column not in hidden_role_candidates
    ]
    metadata_defaults = [
        column for column in metadata_candidates
        if column in forced_metadata_columns
        or (column not in forced_data_columns and not pd.api.types.is_numeric_dtype(frame[column]))
    ]
    st.markdown("**Columns to keep as metadata**")
    metadata_key = f"dataset_metadata_cols_{token}_{hashlib.sha1(str(sample_column).encode()).hexdigest()[:6]}"
    saved_metadata = st.session_state.get(metadata_key)
    selected_metadata_base = (
        [column for column in saved_metadata if column in metadata_candidates]
        if isinstance(saved_metadata, list) else metadata_defaults
    )
    if (
        isinstance(saved_metadata, list)
        and not selected_metadata_base
        and any(column in hidden_role_candidates for column in saved_metadata)
    ):
        selected_metadata_base = metadata_defaults
    fixed_metadata_columns = [
        column for column in forced_metadata_columns if column != sample_column
    ]
    selected_metadata = list(dict.fromkeys([*selected_metadata_base, *fixed_metadata_columns]))
    metadata_value = _role_chips(
        items=metadata_candidates,
        selected=selected_metadata,
        role="metadata",
        default=selected_metadata,
        key=metadata_key,
    )
    selected_metadata_columns = (
        [column for column in metadata_value if column in metadata_candidates]
        if isinstance(metadata_value, list) else selected_metadata
    )
    metadata_columns = list(dict.fromkeys([*selected_metadata_columns, *fixed_metadata_columns]))
    variable_candidates = [
        column for column in columns
        if column != sample_column and column != "None"
        and column not in metadata_columns and column not in hidden_role_candidates
    ]
    numeric_defaults = [
        column for column in variable_candidates
        if column in forced_data_columns
        or (column not in forced_metadata_columns and pd.api.types.is_numeric_dtype(frame[column]))
    ]
    st.markdown("**Columns to keep as data**")
    variable_key = f"dataset_variable_cols_{token}_{hashlib.sha1(repr(tuple(metadata_columns)).encode()).hexdigest()[:6]}"
    saved_variables = st.session_state.get(variable_key)
    selected_variables_base = (
        [column for column in saved_variables if column in variable_candidates]
        if isinstance(saved_variables, list) else numeric_defaults
    )
    if (
        isinstance(saved_variables, list)
        and not selected_variables_base
        and any(column in hidden_role_candidates for column in saved_variables)
    ):
        selected_variables_base = numeric_defaults
    fixed_data_columns = [
        column for column in forced_data_columns if column != sample_column
    ]
    selected_variables = list(dict.fromkeys([*selected_variables_base, *fixed_data_columns]))
    variable_value = _role_chips(
        items=variable_candidates,
        selected=selected_variables,
        role="data",
        default=selected_variables,
        key=variable_key,
    )
    selected_variable_columns = (
        [column for column in variable_value if column in variable_candidates]
        if isinstance(variable_value, list) else selected_variables
    )
    variable_columns = list(dict.fromkeys([*selected_variable_columns, *fixed_data_columns]))

    default_names = {}
    for column in columns:
        if column == sample_column:
            default_names[column] = "Sample"
        elif column in metadata_columns:
            default_names[column] = str(column)
        elif column in variable_columns:
            default_names[column] = str(column)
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
            "hierarchy_added": column in set(columns_after_sample or []),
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
    mapping_customized = (
        set(metadata_columns) != set(metadata_defaults).union(fixed_metadata_columns)
        or set(variable_columns) != set(numeric_defaults).union(fixed_data_columns)
        or any(mapped_name(column) != default_names[column] for column in columns)
    )

    all_targets = list(variable_renames.values()) + list(metadata_renames.values())
    if sample_column != "None":
        all_targets.append("Sample")
    blank_targets = [source for source, target in {**metadata_renames, **variable_renames}.items() if not target]
    if blank_targets:
        st.warning(f"Enter a mapped name for selected fields: {', '.join(blank_targets)}.")
    duplicate_targets = sorted({name for name in all_targets if all_targets.count(name) > 1})
    if duplicate_targets:
        st.error(f"More than one column maps to the same output name: {', '.join(duplicate_targets)}. Rename one of them to continue.")

    prioritized_sources = [
        column for column in (columns_after_sample or [])
        if column in metadata_columns or column in variable_columns
    ]
    retained_sources = [sample_column] if sample_column != "None" else []
    retained_sources.extend(column for column in prioritized_sources if column not in retained_sources)
    retained_sources.extend(column for column in metadata_columns if column not in retained_sources)
    retained_sources.extend(column for column in variable_columns if column not in retained_sources)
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
            "source_to_output": rename_map,
            "customized": mapping_customized,
        }

    render_current_data_status(output)
    with st.expander("Preview mapped dataset", expanded=True):
        preview_output = make_unique_column_names(output)
        if duplicate_targets:
            st.caption("Preview headers have temporary suffixes because multiple source columns currently map to the same output name. Resolve the mapping warnings above before saving.")
        render_dataframe(preview_output.head(30), width="stretch", hide_index=True)

    st.markdown("**Save mapping result**")
    if direct_source or inline_save_name:
        save_mode = "Save as a new dataset"
    else:
        save_mode = st.radio(
            "Save mapping result",
            ["Save as a new dataset", "Replace source dataset"],
            horizontal=True,
            label_visibility="collapsed",
            key=f"dataset_mapping_save_mode_{token}",
        )
    confirmed_replace = save_mode == "Save as a new dataset"
    default_mapped_name = pending.get("mapped_name", f"{pending.get('name', 'Imported dataset')} (mapped)")
    if save_mode == "Save as a new dataset":
        dataset_name = (
            st.text_input("Dataset name", value=default_mapped_name, key=f"inline_mapped_dataset_name_{token}")
            if inline_save_name else default_mapped_name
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
        with st.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center", gap="small"):
            export_format = st.selectbox(
                "Export format", ["CSV", "Excel"],
                key=f"mapped_export_format_{token}", label_visibility="collapsed", width=110,
            )
            export_data, export_ext, export_mime = export_dataset_bytes(output, export_format)
            st.download_button(
                "Export",
                export_data,
                file_name=f"{dataset_name.strip().replace(' ', '_') or 'mapped_dataset'}.{export_ext}",
                mime=export_mime,
                key=f"download_mapped_dataset_{token}",
                width=110,
                disabled=bool(duplicate_targets) or bool(blank_targets) or not numeric_valid or not retained_sources,
            )
    with save_col:
        save_clicked = st.button(
            "Add to library" if save_mode == "Save as a new dataset" else "Replace source",
            type="primary",
            width="stretch",
            key=f"commit_dataset_import_{token}",
            disabled=(
                bool(duplicate_targets) or bool(blank_targets) or not numeric_valid
                or not retained_sources or not confirmed_replace
            ),
        )
    prompt_id = f"mapped_dataset_{token}"
    def _save_mapped_dataset(name):
        mapped_metadata = [metadata_renames[column] for column in metadata_columns]
        if sample_column != "None":
            mapped_metadata.append("Sample")
        if save_mode == "Save as a new dataset":
            actual_name = register_dataset(
                output,
                name,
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
        st.session_state.dataset_query_scope = actual_name
        st.session_state.dataset_import_success_message = (
            f"{action} **{actual_name}** with {len(output):,} rows and {len(output.columns):,} mapped columns."
        )
        st.session_state.pop("pending_dataset_import", None)
        st.rerun()

    if save_clicked:
        if save_mode == "Save as a new dataset":
            if inline_save_name:
                _save_mapped_dataset(dataset_name)
            else:
                request_name_prompt(prompt_id, default_mapped_name)
        else:
            _save_mapped_dataset(source_name)

    notice = render_name_prompt(prompt_id, title="Save mapped dataset", label="Dataset name", default_name=default_mapped_name, on_submit=_save_mapped_dataset)
    if notice:
        st.success(notice)
