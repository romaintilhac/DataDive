import hashlib

import pandas as pd
import streamlit as st
from utils.plot_formatting import render_dataframe

from utils.navigation import render_page_intro, render_section_description, render_sidebar_navigation
from utils.dataset_library_ui import export_dataset_bytes, render_dataset_editor
from utils.dataset_import_ui import make_unique_column_names, render_dataset_import_mapping
from utils.dataset_query_ui import render_dataset_query
from utils.dataset_registry import (
    activate_main_dataset,
    dataset_display_name,
    ensure_dataset_registry,
    is_default_dataset,
    register_dataset,
    replace_dataset,
)
from utils.relational_database import levels as relational_levels
from utils.relational_database import (
    all_entities_frame,
    analysis_field_options,
    analysis_frame,
    update_data_row,
    update_entity,
)
from utils.data_status_ui import render_current_data_status
from utils.edit_calculation_ui import render_edit_calculations
from utils.name_prompt import render_name_prompt, request_name_prompt

render_sidebar_navigation()
st.markdown(
    "<style>.st-key-edit-result-add-to-library button { background:#b42318 !important;color:#fff !important;border-color:#b42318 !important; }"
    ".st-key-edit-result-add-to-library button:hover { background:#912018 !important;border-color:#912018 !important; }"
    ".st-key-edit-add-dataset button { background:#b42318 !important;color:#fff !important;border-color:#b42318 !important; }"
    ".st-key-edit-add-dataset button:hover { background:#912018 !important;border-color:#912018 !important; }</style>",
    unsafe_allow_html=True,
)

def _activate_edit_selection_as_main():
    selected = st.session_state.get("edit_workspace_dataset")
    if selected in ensure_dataset_registry():
        activate_main_dataset(selected)
        st.session_state.main_dataset_selector = selected


def _relational_context_for(dataset_name):
    contexts = st.session_state.get("relational_edit_contexts", {})
    context = contexts.get(dataset_name) if isinstance(contexts, dict) else None
    if not isinstance(context, dict):
        candidate = st.session_state.get("relational_edit_context", {})
        context = candidate if isinstance(candidate, dict) and candidate.get("dataset_name") == dataset_name else {}
    return context


def _render_edit_result_save(result, source_name):
    """Show one final preview and one save/download control for the edit workflow."""
    if not isinstance(result, dict) or not isinstance(result.get("data"), pd.DataFrame):
        return
    result_frame = result["data"]
    metadata = result.get("metadata_columns", [])
    valid = result.get("valid", True)
    relational_context = _relational_context_for(source_name)
    st.divider()
    st.subheader("📋 Preview and save")
    st.caption(f"Working result · {len(result_frame):,} rows × {len(result_frame.columns):,} columns")
    render_current_data_status(result_frame)
    with st.expander("Preview working dataset", expanded=True):
        render_dataframe(make_unique_column_names(result_frame).head(30), width="stretch", hide_index=True)
    if not valid:
        st.warning("Resolve the mapping issues above before saving this result.")
    can_replace = (
        result.get("operation") in {"mapped", "edited", "cleaned", "calculated"}
        and source_name != "Current upload"
        and source_name in ensure_dataset_registry()
        and not is_default_dataset(ensure_dataset_registry().get(source_name))
    )
    save_options = ["Save as a new dataset", "Replace selected dataset"] if can_replace else ["Save as a new dataset"]
    save_mode = st.radio("Save result", save_options, horizontal=True, key=f"edit_save_mode_{source_name}")
    if save_mode == "Save as a new dataset":
        suffix = result.get("operation", "edited")
        suggested_name = f"{source_name} ({suffix})"
        output_name = suggested_name
    else:
        output_name = source_name
        st.warning(f"This replaces **{source_name}** in the library.")
        confirmed = st.checkbox(f"Replace {source_name}", key=f"confirm_edit_replace_{source_name}")
    download_col, save_col = st.columns(2)
    with download_col:
        with st.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center", gap="small"):
            export_format = st.selectbox(
                "Export format", ["CSV", "Excel"], key=f"edit_export_format_{source_name}",
                label_visibility="collapsed", width=110,
            )
            export_data, export_ext, export_mime = export_dataset_bytes(result_frame, export_format)
            st.download_button(
                "Export", export_data, f"{output_name}.{export_ext}", export_mime,
                key=f"download_edit_result_{source_name}",
                width=110,
            )
    with save_col:
        with st.container(key="edit-result-add-to-library"):
            if st.button(
                "Replace dataset" if save_mode == "Replace selected dataset" else "Add to library",
                type="primary", key=f"save_edit_result_{source_name}",
                width="stretch", disabled=not valid
                or (save_mode == "Replace selected dataset" and not confirmed),
            ):
                if save_mode == "Save as a new dataset":
                    request_name_prompt(f"edit_result_{source_name}_{suffix}", suggested_name)
                else:
                    saved_name = replace_dataset(source_name, result_frame, metadata_columns=metadata)
                    if relational_context:
                        copied_context = {**relational_context, "dataset_name": saved_name}
                        st.session_state.setdefault("relational_edit_contexts", {})[saved_name] = copied_context
                    st.success(f"Saved **{saved_name}** · {len(result_frame):,} rows × {len(result_frame.columns):,} columns.")
                    st.rerun()

    if save_mode == "Save as a new dataset":
        prompt_id = f"edit_result_{source_name}_{suffix}"
        def save_edit_result(name):
            saved_name = register_dataset(result_frame, name, result.get("source", ""), metadata_columns=metadata)
            if relational_context:
                copied_context = {**relational_context, "dataset_name": saved_name}
                st.session_state.setdefault("relational_edit_contexts", {})[saved_name] = copied_context
            st.session_state["_pending_edit_workspace_dataset"] = saved_name
            activate_main_dataset(saved_name)
            st.session_state.main_dataset_selector = saved_name
            return f"Saved **{saved_name}** · {len(result_frame):,} rows × {len(result_frame.columns):,} columns."
        notice = render_name_prompt(prompt_id, title="Save edited dataset", label="Dataset name", default_name=suggested_name, on_submit=save_edit_result)
        if notice:
            st.success(notice)


def _parse_relational_editor_value(value, series):
    value = value.strip()
    if not value:
        return None
    if pd.api.types.is_bool_dtype(series.dtype):
        if value.casefold() in {"true", "1", "yes"}:
            return True
        if value.casefold() in {"false", "0", "no"}:
            return False
        raise ValueError("Enter true or false for this field.")
    if pd.api.types.is_integer_dtype(series.dtype):
        return int(value)
    if pd.api.types.is_float_dtype(series.dtype):
        return float(value)
    return value


def _render_individual_relational_record_editor(dataset_name, context):
    item = ensure_dataset_registry().get(dataset_name, {})
    frame = item.get("data", pd.DataFrame()).copy()
    database_path = context.get("database_path", "")
    if frame.empty or "id" not in frame or not database_path:
        st.info("This relational record selection is no longer available. Open it again from the GeoPackage browser.")
        return

    allowed_ids = set(context.get("record_ids", []))
    records = frame[frame["id"].isin(allowed_ids)]
    if records.empty:
        st.info("No selected records are available in this dataset.")
        return

    def _record_label(record_id):
        row = records.loc[records["id"] == record_id].iloc[0]
        if "display_name" in row.index and pd.notna(row["display_name"]):
            return f"{row['display_name']} · record {record_id}"
        return f"Record {record_id}"

    selected_id = st.selectbox(
        "Record to edit", records["id"].astype(int).tolist(),
        format_func=_record_label,
        key=f"relational_individual_record_{hash(dataset_name)}",
    )
    row = records.loc[records["id"].astype(int) == int(selected_id)].iloc[0]
    record_type = context.get("record_type")
    if record_type == "entity":
        editable_columns = [column for column in frame.columns if column.startswith("Attributes · ")]
    else:
        editable_columns = [column for column in frame.columns if column.startswith("Data · ")]
    if record_type == "entity" and "display_name" in frame.columns:
        editable_columns.insert(0, "display_name")
    if not editable_columns:
        st.info("This record has no editable values.")
        return

    st.caption("Save each record directly to the open GeoPackage. Internal IDs and parent links stay protected; the DataDive dataset copy is refreshed after saving.")
    with st.form(f"relational_record_form_{hash(dataset_name)}_{selected_id}"):
        if record_type == "entity":
            st.markdown("**Record name and attributes**")
        else:
            st.markdown("**Measurement values**")
        entered = {}
        for column in editable_columns:
            value = row[column]
            entered[column] = st.text_input(
                column,
                value="" if pd.isna(value) else str(value),
                key=f"relational_record_value_{hash(dataset_name)}_{selected_id}_{column}",
            )
        submitted = st.form_submit_button("Save record", type="primary", width="stretch")

    if submitted:
        try:
            values = {
                column: _parse_relational_editor_value(value, frame[column])
                for column, value in entered.items() if column != "display_name"
            }
            if record_type == "entity":
                level = next(
                    level for level in relational_levels(database_path)
                    if level["id"] == context.get("level_id")
                )
                display_name = entered.get("display_name", str(row.get("display_name", "")))
                parent_id = row.get("parent_id")
                if pd.isna(parent_id):
                    parent_id = None
                else:
                    parent_id = int(parent_id)
                update_entity(database_path, level, int(selected_id), display_name, values, parent_id=parent_id)
            elif record_type == "data":
                update_data_row(database_path, int(selected_id), values)
            else:
                raise ValueError("Unknown relational record type.")

            updated = frame.copy()
            row_index = updated.index[updated["id"].astype(int) == int(selected_id)][0]
            for column, value in entered.items():
                if column == "display_name":
                    updated.at[row_index, column] = value.strip()
                else:
                    updated.at[row_index, column] = values[column]
            replace_dataset(dataset_name, updated, metadata_columns=item.get("metadata_columns", []))
            st.success("Record saved to the GeoPackage and the DataDive dataset.")
            st.rerun()
        except Exception as exc:
            st.error(f"Could not save this record: {exc}")


def _render_relational_remap_columns(dataset_name, item, context):
    """Offer columns from related GeoPackage levels in the remapping workflow."""
    database_path = context.get("database_path")
    record_type = context.get("record_type")
    record_ids = [int(value) for value in context.get("record_ids", [])]
    if not database_path or not record_ids or record_type not in {"entity", "data"}:
        return render_dataset_import_mapping(dataset_name, show_title=False, defer_save=True)

    configured_levels = relational_levels(database_path)
    level_by_id = {level["id"]: level for level in configured_levels}
    if record_type == "entity":
        current_level = level_by_id.get(context.get("level_id"))
        related_level_ids = {
            level["id"] for level in configured_levels
            if current_level and level["position"] < current_level["position"]
        }
        related_description = "parent levels"
    else:
        related_level_ids = set(level_by_id)
        related_description = "linked hierarchy levels"

    field_options = [
        option for option in analysis_field_options(database_path)
        if option.get("scope") != "data" and option.get("level_id") in related_level_ids
    ]
    base_frame = item.get("data", pd.DataFrame()).copy()
    if "id" not in base_frame.columns:
        return render_dataset_import_mapping(dataset_name, show_title=False, defer_save=True)
    existing_columns = set(str(column) for column in base_frame.columns)
    field_options = [option for option in field_options if option["label"] not in existing_columns]
    if not field_options:
        st.caption("No additional linked hierarchy columns are available for this selection.")
        return render_dataset_import_mapping(dataset_name, show_title=False, defer_save=True)

    st.markdown("**Import columns from related GeoPackage levels**")
    st.caption(f"Choose {related_description} to add to this mapping. The selected fields will be available alongside the current dataset columns.")
    field_labels = [option["label"] for option in field_options]
    selection_key = f"relational_remap_fields_{hashlib.sha1(dataset_name.encode()).hexdigest()[:10]}"
    selected_labels = st.multiselect(
        "Related level columns", field_labels, key=selection_key,
        placeholder="Select related hierarchy columns",
    )

    source_frame = base_frame.copy()
    if selected_labels:
        selected_options = [option for option in field_options if option["label"] in selected_labels]
        if record_type == "data":
            related_frame = analysis_frame(
                database_path, [option["key"] for option in selected_options],
            )
            if "id" in related_frame.columns:
                related_frame = related_frame.loc[related_frame["id"].isin(record_ids)]
                related_lookup = related_frame.drop_duplicates("id").set_index("id")
                for option in selected_options:
                    if option["label"] in related_lookup.columns:
                        source_frame[option["label"]] = source_frame["id"].map(related_lookup[option["label"]])
        else:
            entities = all_entities_frame(database_path)
            if entities.empty or "id" not in entities.columns:
                return render_dataset_import_mapping(dataset_name, show_title=False, defer_save=True)
            entity_lookup = entities.set_index("id")
            entity_rows = []
            for entity_id in source_frame.get("id", pd.Series(dtype=int)).tolist():
                values = {}
                try:
                    current = entity_lookup.loc[int(entity_id)]
                except KeyError:
                    current = None
                visited = set()
                while current is not None:
                    parent_id = current.get("parent_id")
                    if pd.isna(parent_id) or int(parent_id) in visited:
                        break
                    visited.add(int(parent_id))
                    try:
                        parent = entity_lookup.loc[int(parent_id)]
                    except KeyError:
                        break
                    parent_level_id = parent.get("level_id")
                    for option in selected_options:
                        if option.get("level_id") != parent_level_id:
                            continue
                        if option.get("scope") == "name":
                            values[option["label"]] = parent.get("display_name")
                        elif option["label"] in parent.index:
                            values[option["label"]] = parent.get(option["label"])
                    current = parent
                entity_rows.append(values)
            related_frame = pd.DataFrame(entity_rows, index=source_frame.index)
            for option in selected_options:
                if option["label"] in related_frame:
                    source_frame[option["label"]] = related_frame[option["label"]]

    source_metadata = set(item.get("metadata_columns", []))
    signature = hashlib.sha1(
        (dataset_name + repr(tuple(selected_labels)) + str(context.get("level_id"))).encode("utf-8")
    ).hexdigest()
    return render_dataset_import_mapping(
        source_name=dataset_name,
        source_frame=source_frame,
        source_metadata_columns=source_metadata,
        source_label=item.get("filename", dataset_name),
        source_signature=signature,
        show_title=False,
        defer_save=True,
    )
st.title("✏️ Edit datasets")
render_page_intro("Choose a dataset to map columns, edit values, clean data, calculate variables, or query rows. Save results as a new dataset or replace the source.")

edit_library = ensure_dataset_registry()
pending_selection = st.session_state.pop("_pending_edit_workspace_dataset", None)
if pending_selection in edit_library:
    st.session_state["edit_workspace_dataset"] = pending_selection
pending_edit = st.session_state.get("pending_dataset_import")
edit_options = (
    ["Current upload"]
    if isinstance(pending_edit, dict) and isinstance(pending_edit.get("data"), pd.DataFrame)
    and pending_edit.get("library_source_name") is None else []
) + list(edit_library)
if edit_options:
    if st.session_state.get("edit_workspace_dataset") not in edit_options:
        st.session_state.edit_workspace_dataset = edit_options[0]
    selected_edit_dataset = st.selectbox(
        "Dataset", edit_options, key="edit_workspace_dataset",
        on_change=_activate_edit_selection_as_main,
        format_func=lambda name: dataset_display_name(name, edit_library) if name in edit_library else name,
    )
    if selected_edit_dataset in edit_library and selected_edit_dataset != st.session_state.get("main_dataset_name"):
        activate_main_dataset(selected_edit_dataset)
        st.session_state.main_dataset_selector = selected_edit_dataset

    read_only_default = selected_edit_dataset != "Current upload" and is_default_dataset(edit_library.get(selected_edit_dataset))
    if read_only_default:
        st.info("Bundled default datasets are read-only. Use Duplicate in the library to create an editable copy.")
        add_col, back_col = st.columns(2)
        with add_col:
            with st.container(key="edit-add-dataset"):
                if st.button("＋ Add dataset / GeoPackage", key="edit_add_dataset_from_read_only", type="primary", width="stretch"):
                    st.session_state.manage_open_section = "import"
                    st.session_state.library_persistence_mode = None
                    st.switch_page("pages/3_Database_Handling.py")
        with back_col:
            if st.button("← Back to Project workspace", key="edit_read_only_back_to_library", width="stretch"):
                st.session_state.manage_open_section = None
                st.switch_page("pages/12_Project.py")
    else:
        mode_options = [
            ("Map", "🧭 Map columns"),
            ("Query", "🔎 Filter rows"),
            ("Edit", "✏️ Edit values"),
            ("Clean", "🧹 Clean data"),
            ("Calculate", "📊 Calculate"),
        ]
        active_mode = st.session_state.setdefault("manage_edit_mode", "Map")
        mode_columns = st.columns(len(mode_options))
        for column, (mode, label) in zip(mode_columns, mode_options):
            with column:
                with st.container(border=True):
                    if st.button(
                        label, key=f"manage_edit_mode_{mode}",
                        type="primary" if active_mode == mode else "secondary",
                        width="stretch",
                    ):
                        st.session_state.manage_edit_mode = mode
                        st.rerun()
        result = None
        if active_mode == "Map":
            st.subheader("🧭 Map columns")
            relational_context = _relational_context_for(selected_edit_dataset)
            if relational_context:
                result = _render_relational_remap_columns(
                    selected_edit_dataset,
                    edit_library.get(selected_edit_dataset, {}),
                    relational_context,
                )
            else:
                result = render_dataset_import_mapping(selected_edit_dataset, show_title=False, defer_save=True)
        elif active_mode == "Edit":
            relational_context = _relational_context_for(selected_edit_dataset)
            if relational_context:
                edit_view = st.radio(
                    "Edit values as",
                    ["Spreadsheet", "One record at a time"],
                    horizontal=True,
                    key=f"relational_edit_view_{hashlib.sha1(selected_edit_dataset.encode()).hexdigest()[:10]}",
                )
                if edit_view == "One record at a time":
                    _render_individual_relational_record_editor(selected_edit_dataset, relational_context)
                else:
                    result = render_dataset_editor(selected_edit_dataset, defer_save=True)
            else:
                result = render_dataset_editor(selected_edit_dataset, defer_save=True)
        elif active_mode == "Clean":
            item = edit_library.get(selected_edit_dataset)
            if selected_edit_dataset == "Current upload":
                pending = st.session_state.get("pending_dataset_import", {})
                clean_frame = pending.get("data", pd.DataFrame()).copy()
                clean_metadata = []
                clean_source = pending.get("source", "")
            else:
                clean_frame = item["data"].copy()
                clean_metadata = item.get("metadata_columns", [])
                clean_source = item.get("filename", "")
            st.subheader("🧹 Clean dataset")
            clean_col, fill_col = st.columns(2)
            with clean_col:
                drop_blank_rows = st.checkbox("Drop rows with no values", key="edit_clean_drop_rows")
                drop_blank_columns = st.checkbox("Drop columns with no values", key="edit_clean_drop_columns")
                duplicate_candidates = [column for column in clean_metadata if column in clean_frame.columns]
                for column in ("Sample", "sample", "Sample ID", "Sample_ID", "ID"):
                    if column in clean_frame.columns and column not in duplicate_candidates:
                        duplicate_candidates.append(column)
                sample_key = st.selectbox(
                    "Optional identifier for duplicate removal",
                    ["Keep all rows", *duplicate_candidates],
                    key="edit_clean_duplicate_identifier",
                    help="Keeps the first row for each identifier value.",
                )
            with fill_col:
                numeric_columns = clean_frame.select_dtypes(include="number").columns.tolist()
                fill_numeric = st.checkbox("Fill missing values in selected numeric columns", key="edit_clean_fill_numeric")
                if fill_numeric:
                    fill_columns = st.multiselect(
                        "Numeric columns to fill", numeric_columns, default=[], key="edit_clean_fill_columns",
                    )
                    fill_strategy = st.selectbox(
                        "Fill value",
                        ["Median", "Mean (average)", "Zero", "Custom value for all selected columns", "Custom value per column", "Leave as NA"],
                        key="edit_clean_fill_strategy",
                        help="Fills missing cells in selected numeric columns only.",
                    )
                    custom_fill_all = None
                    custom_fill_values = {}
                    if fill_strategy == "Custom value for all selected columns":
                        custom_fill_all = st.number_input("Custom fill value for all selected columns", value=0.0, key="edit_clean_custom_fill_all")
                    elif fill_strategy == "Custom value per column":
                        for column in fill_columns:
                            custom_fill_values[column] = st.number_input(
                                f"Fill value for {column}", value=0.0, key=f"edit_clean_custom_fill_{column}",
                            )
                else:
                    fill_columns = []
                    fill_strategy = "Leave as NA"
                    custom_fill_all = None
                    custom_fill_values = {}
                render_section_description("Text and metadata columns are never changed by numeric fill.")

            clean_options = (
                drop_blank_rows, drop_blank_columns, sample_key, fill_numeric,
                tuple(fill_columns), fill_strategy, custom_fill_all,
                tuple(sorted(custom_fill_values.items())),
            )
            clean_signature = hashlib.sha1(
                pd.util.hash_pandas_object(clean_frame, index=True).values.tobytes()
            ).hexdigest()
            if st.button("Apply cleaning", type="primary", key="apply_dataset_cleaning"):
                cleaned_frame = clean_frame.copy()
                if drop_blank_rows:
                    cleaned_frame = cleaned_frame.dropna(how="all")
                if drop_blank_columns:
                    cleaned_frame = cleaned_frame.dropna(axis=1, how="all")
                if sample_key != "Keep all rows":
                    cleaned_frame = cleaned_frame.drop_duplicates(subset=[sample_key], keep="first")
                if fill_numeric and fill_strategy != "Leave as NA":
                    for column in fill_columns:
                        if column not in cleaned_frame.columns:
                            continue
                        if fill_strategy == "Median":
                            fill_value = cleaned_frame[column].median()
                        elif fill_strategy == "Mean (average)":
                            fill_value = cleaned_frame[column].mean()
                        elif fill_strategy == "Zero":
                            fill_value = 0
                        elif fill_strategy == "Custom value for all selected columns":
                            fill_value = custom_fill_all
                        else:
                            fill_value = custom_fill_values[column]
                        if pd.notna(fill_value):
                            cleaned_frame[column] = cleaned_frame[column].fillna(fill_value)
                st.session_state.edit_clean_applied = {
                    "source_name": selected_edit_dataset,
                    "signature": clean_signature,
                    "options": clean_options,
                    "result": {
                        "data": cleaned_frame,
                        "metadata_columns": [column for column in clean_metadata if column in cleaned_frame.columns],
                        "source_name": selected_edit_dataset,
                        "source": clean_source,
                        "valid": True,
                        "errors": [],
                        "operation": "cleaned",
                    },
                }
            applied_cleaning = st.session_state.get("edit_clean_applied", {})
            if (
                applied_cleaning.get("source_name") == selected_edit_dataset
                and applied_cleaning.get("signature") == clean_signature
                and applied_cleaning.get("options") == clean_options
            ):
                result = applied_cleaning["result"]
            else:
                st.caption("Choose cleaning options, then click Apply cleaning to preview the result.")
        elif active_mode == "Calculate":
            if selected_edit_dataset == "Current upload":
                pending = st.session_state.get("pending_dataset_import", {})
                calculation_frame = pending.get("data", pd.DataFrame()).copy()
                calculation_metadata = []
                calculation_source = pending.get("source", "")
            else:
                item = edit_library.get(selected_edit_dataset, {})
                calculation_frame = item.get("data", pd.DataFrame()).copy()
                calculation_metadata = item.get("metadata_columns", [])
                calculation_source = item.get("filename", "")
            result = render_edit_calculations(
                calculation_frame,
                source_name=selected_edit_dataset,
                source=calculation_source,
                metadata_columns=calculation_metadata,
            )
        elif active_mode == "Query":
            render_dataset_query()
        if result is not None:
            result_source = result.get("source_name", selected_edit_dataset)
            _render_edit_result_save(result, result_source)
else:
    st.info("Import a dataset before mapping or editing it.")

if not (edit_options and read_only_default) and st.button("← Back to Project workspace", key="edit_datasets_back_to_library"):
    st.switch_page("pages/12_Project.py")
