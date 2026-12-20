"""Relational database navigation and mapping into project datasets."""

from __future__ import annotations

import hashlib
from pathlib import Path
import tempfile

import pandas as pd
import streamlit as st
from utils.plot_formatting import render_dataframe, render_data_editor

from .dataset_registry import activate_main_dataset, register_dataset
from .dataset_library_ui import export_dataset_bytes
from .dataset_import_ui import _role_chips, render_dataset_import_mapping
from .name_prompt import render_name_prompt, request_name_prompt
from .relational_database import (
    counts,
    data_frame,
    entity_frame,
    levels,
    subtree_analysis_frame,
)


def _database_path(name: str, content: bytes) -> Path:
    digest = hashlib.sha1(content).hexdigest()
    path = Path(tempfile.gettempdir()) / f"datadive_project_db_{digest}.gpkg"
    if not path.is_file() or path.stat().st_size != len(content):
        path.write_bytes(content)
    return path


def _mapping_frame(
    path: Path,
    level: dict,
    selected: list[dict],
    *,
    record_type: str = "entity",
) -> pd.DataFrame:
    configured_levels = levels(path)
    level_position = next(index for index, item in enumerate(configured_levels) if item["id"] == level["id"])
    if record_type == "data":
        selected_ids = [int(record["id"]) for record in selected]
        selected_data = subtree_analysis_frame(
            path, selected_ids, include_internal=True, include_selected_root=True,
        )
        frames = []
        for record in selected:
            if selected_data.empty:
                continue
            branch = selected_data.loc[
                selected_data["_dd_selected_root_id"].eq(int(record["id"]))
            ].drop(
                columns=["id", "parent_entity_id", "source", "_dd_selected_root_id"],
                errors="ignore",
            ).copy()
            if branch.empty:
                continue
            branch.insert(0, "Record · " + level["label"], record.get("display_name", ""))
            branch.insert(1, "_dd_selected_record_key", str(record["id"]))
            frames.append(branch)
        return pd.concat(frames, ignore_index=True, sort=False) if frames else pd.DataFrame()

    frames = []
    for record in selected:
        record_id = int(record["id"])
        values = {
            level["label"]: record.get("display_name", ""),
            "_dd_selected_record_key": str(record_id),
        }
        # Fields on the selected level form the current table. Ancestor fields
        # remain optional hierarchy columns that can be added to the mapping.
        for column, value in record.items():
            if str(column).startswith("Attributes · "):
                values[str(column).removeprefix("Attributes · ")] = value

        parent_id = record.get("parent_id")
        for parent_level in reversed(configured_levels[:level_position]):
            if parent_id is None or pd.isna(parent_id):
                break
            parent_records = entity_frame(path, parent_level, limit=None)
            parent_record = parent_records.loc[parent_records["id"] == int(parent_id)]
            if parent_record.empty:
                break
            parent = parent_record.iloc[0].to_dict()
            prefix = f"Level {parent_level['position'] + 1} · {parent_level['label']}"
            values[f"{prefix} · record name"] = parent.get("display_name")
            for column, value in parent.items():
                if str(column).startswith("Attributes · "):
                    values[f"{prefix} · {str(column).removeprefix('Attributes · ')}"] = value
            parent_id = parent.get("parent_id")
        frames.append(pd.DataFrame([values]))
    return pd.concat(frames, ignore_index=True, sort=False) if frames else pd.DataFrame()


def _default_mapped_dataset(frame: pd.DataFrame, metadata_columns: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """Apply the same default sample, metadata, and numeric field choices as Map columns."""
    aliases = {"sample", "samplename", "sampleid", "samplenum", "samplenumber", "specimen", "specimenid", "igsn"}

    def normalize(value: str) -> str:
        return "".join(character.casefold() for character in str(value) if character.isalnum())

    sample_candidates = [
        column for column in frame.columns
        if column in metadata_columns
        and any(normalize(column).endswith(alias) for alias in aliases)
    ]
    sample_column = next((column for column in sample_candidates if normalize(column) in aliases), None)
    if sample_column is None and sample_candidates:
        sample_column = sample_candidates[0]

    metadata = [
        column for column in metadata_columns
        if column != sample_column and column in frame.columns
    ]
    data = [
        column for column in frame.columns
        if column != sample_column and column not in metadata
        and pd.api.types.is_numeric_dtype(frame[column])
    ]
    retained = ([sample_column] if sample_column else []) + metadata + data
    output = frame[retained].copy()
    if sample_column:
        output = output.rename(columns={sample_column: "Sample"})
    mapped_metadata = metadata + (["Sample"] if sample_column else [])
    return output, mapped_metadata


def _aggregate(values: pd.Series, operation: str):
    flattened = []
    list_values_seen = False
    for value in values.dropna():
        if isinstance(value, (list, tuple, set)):
            if list_values_seen:
                continue
            list_values_seen = True
            flattened.extend(item for item in value if not pd.isna(item))
        else:
            flattened.append(value)
    if operation == "Keep rows":
        return values
    if operation == "First value":
        return flattened[0] if flattened else pd.NA
    if operation == "Unique values":
        unique = list(dict.fromkeys(str(value) for value in flattened))
        return "; ".join(unique) if unique else pd.NA
    if operation == "Count":
        return len(flattened)
    numeric = pd.to_numeric(pd.Series(flattened), errors="coerce").dropna()
    if numeric.empty:
        return pd.NA
    operations = {
        "Mean": numeric.mean,
        "Median": numeric.median,
        "Minimum": numeric.min,
        "Maximum": numeric.max,
        "Sum": numeric.sum,
        "Standard deviation": numeric.std,
        "Variance": numeric.var,
    }
    return operations[operation]()


def _render_mapping(
    path: Path,
    database_name: str,
    level: dict,
    selected: list[dict],
    key: str,
    *,
    record_type: str = "entity",
) -> None:
    raw = _mapping_frame(path, level, selected, record_type=record_type)
    if raw.empty:
        st.info("There are no fields or records to add from this selection.")
        return
    raw = raw.drop(columns=[column for column in raw.columns if str(column).startswith("_dd_")], errors="ignore")
    if record_type == "data":
        main_data_columns = [column for column in raw.columns if str(column).startswith("Data · ")]
    else:
        main_data_columns = [
            column for column in raw.columns
            if not str(column).startswith(("Level ", "_dd_"))
        ]
    hierarchy_columns = [column for column in raw.columns if column not in main_data_columns]
    main_raw = raw[main_data_columns].copy()
    default_name = f"{database_name} · {level['label']} selection"
    selected_hierarchy_metadata = []
    selected_hierarchy_data = []
    full_raw = raw
    raw = main_raw.copy()
    add_default_clicked = False
    with st.container(border=True):
        st.markdown("**Add hierarchy columns**")
        st.markdown("Choose hierarchy fields to include with the dataset.")
        if hierarchy_columns:
            metadata_key = f"project_db_hierarchy_metadata_{key}"
            data_key = f"project_db_hierarchy_data_{key}"
            hierarchy_numeric_columns = [
                column for column in hierarchy_columns
                if pd.api.types.is_numeric_dtype(full_raw[column])
            ]
            previously_selected_data_value = st.session_state.get(data_key, [])
            previously_selected_data = set(
                previously_selected_data_value
                if isinstance(previously_selected_data_value, list)
                else []
            )
            metadata_options = [column for column in hierarchy_columns if column not in previously_selected_data]
            saved_metadata = st.session_state.get(metadata_key, [])
            if not isinstance(saved_metadata, list):
                saved_metadata = []
            valid_metadata = [column for column in saved_metadata if column in metadata_options]
            if valid_metadata != saved_metadata:
                st.session_state[metadata_key] = valid_metadata
            st.markdown("**Metadata columns**")
            metadata_value = _role_chips(
                items=metadata_options,
                selected=valid_metadata,
                role="metadata-added",
                default=[],
                key=metadata_key,
            )
            selected_hierarchy_metadata = (
                [column for column in metadata_value if column in metadata_options]
                if isinstance(metadata_value, list)
                else [column for column in saved_metadata if column in metadata_options]
            )
            allowed_data_columns = [
                column for column in hierarchy_numeric_columns if column not in selected_hierarchy_metadata
            ]
            saved_data = st.session_state.get(data_key, [])
            if not isinstance(saved_data, list):
                saved_data = []
            valid_data = [column for column in saved_data if column in allowed_data_columns]
            if valid_data != saved_data:
                st.session_state[data_key] = valid_data
            st.markdown("**Data columns**")
            data_value = _role_chips(
                items=allowed_data_columns,
                selected=valid_data,
                role="data-added",
                default=[],
                key=data_key,
            )
            selected_hierarchy_data = (
                [column for column in data_value if column in allowed_data_columns]
                if isinstance(data_value, list)
                else valid_data
            )
        add_default_clicked = st.button(
            "＋ Add with default mapping",
            type="primary",
            key=f"project_db_add_default_dataset_{key}",
        )

    for column in [*selected_hierarchy_metadata, *selected_hierarchy_data]:
        if column in full_raw.columns:
            raw[column] = full_raw[column].to_numpy()
    input_metadata = [
        column for column in main_data_columns
        if not pd.api.types.is_numeric_dtype(raw[column])
    ]
    input_metadata.extend(selected_hierarchy_metadata)
    input_name = f"{database_name} · {level['label']} selection"
    default_output, default_metadata = _default_mapped_dataset(raw, input_metadata)
    prompt_key = f"project_db_dataset_name_{key}"
    mapped = render_dataset_import_mapping(
        source_name=input_name,
        source_frame=raw,
        source_metadata_columns=input_metadata,
        source_label=database_name,
        source_signature=key,
        show_title=False,
        defer_save=True,
        forced_metadata_columns=selected_hierarchy_metadata,
        forced_data_columns=selected_hierarchy_data,
        columns_after_sample=[*selected_hierarchy_metadata, *selected_hierarchy_data],
        hide_role_candidates=[*selected_hierarchy_metadata, *selected_hierarchy_data],
    )
    if not isinstance(mapped, dict) or not isinstance(mapped.get("data"), pd.DataFrame):
        return
    output = mapped["data"]
    source_to_output = mapped.get("source_to_output", {})
    hierarchy_output_columns = [
        source_to_output.get(column)
        for column in [*selected_hierarchy_metadata, *selected_hierarchy_data]
        if source_to_output.get(column) in output.columns
    ]
    sample_output_columns = ["Sample"] if "Sample" in output.columns else []
    remaining_output_columns = [
        column for column in output.columns
        if column not in sample_output_columns and column not in hierarchy_output_columns
    ]
    output = output[[*sample_output_columns, *hierarchy_output_columns, *remaining_output_columns]]
    mapping_label = "custom" if mapped.get("customized", False) else "default"
    add_clicked = st.button(
        f"＋ Add with {mapping_label} mapping",
        type="primary",
        key=f"project_db_add_dataset_{key}",
    )
    if add_default_clicked and default_output.empty:
        st.error("The default mapping did not retain any columns. Adjust the mapping below and add a custom dataset.")
    elif add_clicked and (output.empty or not mapped.get("valid", False)):
        st.error("Resolve the mapping issues above before adding this dataset.")
    elif add_default_clicked or add_clicked:
        save_frame = default_output if add_default_clicked else output
        save_metadata = default_metadata if add_default_clicked else mapped.get("metadata_columns", [])
        st.session_state["_project_pending_dataset_save"] = {
            "prompt_key": prompt_key,
            "default_name": default_name,
            "frame": save_frame.copy(),
            "metadata_columns": list(save_metadata),
            "source": database_name,
        }
        st.session_state.pop("project_database_mapping_target", None)
        st.session_state.pop("_project_database_mapping_open", None)
        request_name_prompt(prompt_key, default_name)

def _dismiss_mapping_dialog() -> None:
    st.session_state.pop("project_database_mapping_target", None)
    st.session_state.pop("_project_database_mapping_open", None)


@st.dialog("Map database level to a project dataset", width="large", on_dismiss=_dismiss_mapping_dialog)
def _show_mapping_dialog(
    path: Path,
    database_name: str,
    level: dict,
    selected: list[dict],
    key: str,
    *,
    record_type: str = "entity",
) -> None:
    _render_mapping(path, database_name, level, selected, key, record_type=record_type)
    if st.button("Cancel", key=f"project_db_cancel_mapping_{key}"):
        st.session_state.pop("project_database_mapping_target", None)
        st.session_state.pop("_project_database_mapping_open", None)
        st.rerun()


def _render_export_controls(frame: pd.DataFrame, label: str, key: str) -> None:
    with st.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center", gap="small"):
        export_format = st.selectbox(
            "Export format", ["CSV", "Excel"], key=f"project_db_export_format_{key}",
            label_visibility="collapsed", width=95,
        )
        export_data, export_ext, export_mime = export_dataset_bytes(frame, export_format)
        st.download_button(
            "Export", export_data, file_name=f"{label.lower().replace(' ', '_')}.{export_ext}",
            mime=export_mime, key=f"project_db_export_{key}", width=85,
        )


def render_project_database_navigation() -> None:
    database_added_notice = st.session_state.pop("_project_database_added_notice", None)
    if database_added_notice:
        st.success(database_added_notice)
    databases = st.session_state.setdefault("relational_database_library", {})
    valid_databases = {
        name: item for name, item in databases.items()
        if isinstance(item, dict) and isinstance(item.get("content"), bytes)
    }
    if not valid_databases:
        st.info("This project has no relational databases yet.")
        st.page_link(
            "pages/11_Relational_Database.py",
            label="Create or open a relational database →",
        )
        return

    names = list(valid_databases)
    selected_name = st.selectbox("Relational database", names, key="project_database_choice")
    item = valid_databases[selected_name]
    path = _database_path(selected_name, item["content"])
    configured_levels = levels(path)
    level_counts, data_count = counts(path)
    if not configured_levels:
        st.info(f"**{selected_name}** has no hierarchy levels. It contains {data_count:,} actual data records.")
        if data_count:
            _render_export_controls(
                data_frame(path, limit=None), "actual_data",
                hashlib.sha1(f"{selected_name}:actual_data".encode()).hexdigest()[:10],
            )
        st.page_link("pages/11_Relational_Database.py", label="Open database structure and import tools →")
        return

    st.caption("Tick one or more records to show their children below. Keep ticking records at each level to continue down the hierarchy; add ticked records to datasets at any level.")
    content_key = hashlib.sha1(item["content"]).hexdigest()
    browser_key = hashlib.sha1(f"{selected_name}:{item.get('filename', '')}:{content_key}".encode()).hexdigest()[:10]
    parents: list[int] | None = None
    selected_level_label: str | None = None
    selected_level_id: int | None = None
    selected_level_position: int | None = None
    for position, level in enumerate(configured_levels):
        records = entity_frame(
            path, level, limit=1000,
            parent_ids=parents if position else None,
            root_only=position == 0,
        )
        st.markdown(f"**Level {position + 1}: {level['label']}** · {level_counts.get(level['id'], 0):,} records")
        if records.empty:
            st.caption("No records at this level under the current selection.")
            break
        widget_key = f"project_db_nav_{browser_key}_{level['id']}_{hashlib.sha1(str(parents).encode()).hexdigest()[:8]}"
        navigation_table = records.drop(
            columns=["id", "uid", "parent_id", "source", "created_at"],
            errors="ignore",
        ).copy()
        if position:
            parent_level = configured_levels[position - 1]
            parent_names = entity_frame(path, parent_level, limit=None).set_index("id")["display_name"]
            navigation_table.insert(0, parent_level["label"], records["parent_id"].map(parent_names))
            navigation_table.insert(1, "Open", False)
        else:
            navigation_table.insert(0, "Open", False)
        full_records = entity_frame(path, level, limit=None, root_only=position == 0)
        add_records = full_records.to_dict(orient="records") if position == 0 else None
        add_label = f"＋ Add full {level['label']} level to datasets" if position == 0 else f"＋ Add selected {level['label']} to datasets"
        table_col, edit_col = st.columns([5, 1.5], gap="small")
        with table_col:
            edited_table = render_data_editor(
                navigation_table,
                width="stretch",
                hide_index=True,
                height=260,
                key=widget_key,
                disabled=[column for column in navigation_table.columns if column != "Open"],
                column_config={
                    "Open": st.column_config.CheckboxColumn(
                        "Open children",
                        help="Tick one or more records to show the next hierarchy level below.",
                    ),
                },
                num_rows="fixed",
            )
        selected_indices = edited_table.index[edited_table["Open"]].tolist()
        selected_records = records.iloc[selected_indices].to_dict(orient="records")
        with edit_col:
            st.markdown(" ")
            if st.button(
                add_label,
                key=f"project_db_add_selection_{browser_key}_{level['id']}",
                disabled=position > 0 and not selected_indices,
                width="stretch",
            ):
                st.session_state["project_database_mapping_target"] = {
                    "database": selected_name,
                    "level_id": level["id"],
                    "level_label": level["label"],
                    "records": add_records if position == 0 else selected_records,
                }
                st.session_state["_project_database_mapping_open"] = True
                st.rerun()
            if st.button(
                f"Edit {level['label']} table",
                key=f"project_db_edit_table_{browser_key}_{level['id']}",
                width="stretch",
            ):
                selected_frame = records.reset_index(drop=True)
                metadata_columns = [
                    column for column in selected_frame.columns
                    if column in {"id", "uid", "parent_id", "parent_entity_id", "display_name", "source", "created_at"}
                    or not pd.api.types.is_numeric_dtype(selected_frame[column])
                ]
                database_name = item.get("filename", selected_name)
                dataset_name = register_dataset(
                    selected_frame, f"{database_name} · {level['label']} selection", database_name,
                    metadata_columns=metadata_columns,
                )
                activate_main_dataset(dataset_name)
                st.session_state.edit_workspace_dataset = dataset_name
                st.session_state.main_dataset_selector = dataset_name
                st.session_state.manage_edit_mode = "Edit"
                st.session_state.relational_edit_context = {
                    "dataset_name": dataset_name,
                    "database_path": str(path),
                    "record_type": "entity",
                    "level_id": level["id"],
                    "record_ids": [int(value) for value in selected_frame["id"].dropna().tolist()],
                }
                st.session_state.setdefault("relational_edit_contexts", {})[dataset_name] = dict(
                    st.session_state.relational_edit_context
                )
                st.switch_page("pages/4_Edit_Datasets.py")
        with edit_col:
            _render_export_controls(
                full_records, f"level_{position + 1}_{level['level_key']}",
                f"{browser_key}_{level['id']}",
            )
        if not selected_indices:
            break
        parents = [int(record["id"]) for record in selected_records]
        selected_level_label = level["label"]
        selected_level_id = level["id"]
        selected_level_position = position

    if parents:
        actual_data_rows = subtree_analysis_frame(path, parents, include_internal=True)
        actual_data = actual_data_rows.drop(columns=["id", "parent_entity_id", "source"], errors="ignore")
        parent_name_column = f"Level {selected_level_position + 1} · {selected_level_label} · record name"
        if parent_name_column in actual_data:
            actual_data.insert(0, selected_level_label, actual_data.pop(parent_name_column))
        st.markdown(f"**Actual data below selected {selected_level_label} records** · {len(actual_data):,} rows")
        if actual_data.empty:
            st.info("No actual data rows are attached below the selected records.")
        else:
            data_table_col, data_actions_col = st.columns([5, 1.5], gap="small")
            with data_table_col:
                render_dataframe(actual_data.head(200), width="stretch", hide_index=True)
            with data_actions_col:
                st.markdown(" ")
                if st.button(
                    "＋ Add actual data to datasets",
                    key=f"project_db_add_actual_data_{browser_key}_{selected_level_id}",
                    width="stretch",
                ):
                    st.session_state["project_database_mapping_target"] = {
                        "database": selected_name,
                        "level_id": selected_level_id,
                        "level_label": selected_level_label,
                        "records": selected_records,
                        "record_type": "data",
                    }
                    st.session_state["_project_database_mapping_open"] = True
                    st.rerun()
                if st.button(
                    "Edit actual data",
                    key=f"project_db_edit_actual_data_{browser_key}_{selected_level_id}",
                    width="stretch",
                ):
                    metadata_columns = [
                        column for column in actual_data_rows.columns
                        if column in {"id", "uid", "parent_id", "parent_entity_id", "display_name", "source", "created_at"}
                        or not pd.api.types.is_numeric_dtype(actual_data_rows[column])
                    ]
                    dataset_name = register_dataset(
                        actual_data_rows, f"{item.get('filename', selected_name)} · Actual data selection",
                        selected_name, metadata_columns=metadata_columns,
                    )
                    activate_main_dataset(dataset_name)
                    st.session_state.edit_workspace_dataset = dataset_name
                    st.session_state.main_dataset_selector = dataset_name
                    st.session_state.manage_edit_mode = "Edit"
                    st.session_state.relational_edit_context = {
                        "dataset_name": dataset_name,
                        "database_path": str(path),
                        "record_type": "data",
                        "level_id": None,
                        "record_ids": [int(value) for value in actual_data_rows["id"].dropna().tolist()],
                    }
                    st.session_state.setdefault("relational_edit_contexts", {})[dataset_name] = dict(
                        st.session_state.relational_edit_context
                    )
                    st.switch_page("pages/4_Edit_Datasets.py")
                _render_export_controls(
                    actual_data, f"actual_data_below_{selected_level_label}",
                    f"{browser_key}_actual_data_{selected_level_id}",
                )
            if len(actual_data) > 200:
                st.caption("Showing the first 200 rows. Add selected records to datasets to map the full selection.")

    pending = st.session_state.get("project_database_mapping_target")
    if pending and pending.get("database") == selected_name:
        level = next((item for item in configured_levels if item["id"] == pending["level_id"]), None)
        if level:
            map_key = hashlib.sha1(repr((
                selected_name, pending["level_id"], pending.get("record_type", "entity"),
                [r["id"] for r in pending["records"]],
            )).encode()).hexdigest()[:10]
            if st.session_state.get("_project_database_mapping_open"):
                _show_mapping_dialog(
                    path, selected_name, level, pending["records"], map_key,
                    record_type=pending.get("record_type", "entity"),
                )

    pending_save = st.session_state.get("_project_pending_dataset_save")
    if isinstance(pending_save, dict):
        def save_project_dataset(name: str) -> str:
            current = st.session_state.get("_project_pending_dataset_save")
            if not isinstance(current, dict):
                raise RuntimeError("The pending dataset is no longer available. Please add it again.")
            saved = register_dataset(
                current["frame"], name, current.get("source", ""),
                metadata_columns=current.get("metadata_columns", []),
            )
            return f"Added **{saved}** to the project datasets. It is now available in Dataset overview and plot selectors."

        notice = render_name_prompt(
            pending_save["prompt_key"],
            title="Add dataset to project",
            label="Dataset name",
            default_name=pending_save["default_name"],
            on_submit=save_project_dataset,
        )
        if notice:
            st.session_state.pop("_project_pending_dataset_save", None)
            st.session_state["_project_workspace_tab_default"] = "Dataset overview"
            st.session_state["_project_workspace_tabs_generation"] = int(
                st.session_state.get("_project_workspace_tabs_generation", 0)
            ) + 1
            st.session_state["_project_dataset_added_notice"] = notice
            st.rerun()

    if st.button("Edit database structure or import records", key=f"project_db_edit_structure_{browser_key}"):
        st.session_state.relational_db_path = str(path)
        st.session_state.relational_db_name = item.get("filename", selected_name)
        st.session_state.project_database_edit_name = selected_name
        st.session_state.project_database_edit_path = str(path)
        st.session_state.relational_active_section = "Structure & import"
        st.switch_page("pages/11_Relational_Database.py")
