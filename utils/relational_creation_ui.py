"""Shared relational database creation workflow for page and project dialog."""

from io import BytesIO
import hashlib
import os
from pathlib import Path
import re
import tempfile

import pandas as pd
import streamlit as st

from .dataset_registry import add_relational_database, register_dataset
from .name_prompt import render_name_prompt, request_name_prompt
from .relational_database import create_database, import_data, import_entities, levels

LEVEL_PRESETS = [
    "Project index", "Region index", "Locality index", "Outcrop / station index",
    "Sample index", "Specimen / subsample index", "Material / aliquot index",
    "Analytical run index", "Custom name…",
]


def _set_database(path: Path, name: str) -> None:
    st.session_state.relational_db_path = str(path)
    st.session_state.relational_db_name = name


def _new_temp_path() -> Path:
    descriptor, filename = tempfile.mkstemp(prefix="datadive_", suffix=".gpkg")
    os.close(descriptor)
    return Path(filename)


def _read_geoscience_csv(uploaded_file) -> pd.DataFrame:
    raw = uploaded_file.getvalue()
    headers = pd.read_csv(BytesIO(raw), nrows=0).columns
    identifier_columns = {
        column: "string" for column in headers
        if re.search(r"(^|[_\s])(id|name|code|igsn|sample|locality|site|field|material|location)([_\s]|$)", str(column), flags=re.IGNORECASE)
    }
    return pd.read_csv(BytesIO(raw), dtype=identifier_columns)


def _read_geoscience_excel(raw: bytes, sheet_name: str) -> pd.DataFrame:
    headers = pd.read_excel(BytesIO(raw), sheet_name=sheet_name, nrows=0).columns
    identifier_columns = {
        column: "string" for column in headers
        if re.search(r"(^|[_\s])(id|name|code|igsn|sample|locality|site|field|material|location)([_\s]|$)", str(column), flags=re.IGNORECASE)
    }
    return pd.read_excel(BytesIO(raw), sheet_name=sheet_name, dtype=identifier_columns)


def _validate_parent_keys(parent_frame: pd.DataFrame, parent_name_column: str, child_frame: pd.DataFrame, child_parent_column: str) -> list[str]:
    def normalize(value):
        if pd.isna(value):
            return ""
        return str(value).strip().casefold()

    parent_names = [normalize(value) for value in parent_frame[parent_name_column]]
    counts_by_name = {}
    for name in parent_names:
        if name:
            counts_by_name[name] = counts_by_name.get(name, 0) + 1
    issues = []
    for row_number, value in enumerate(child_frame[child_parent_column], start=2):
        key = normalize(value)
        if not key:
            issues.append(f"Row {row_number}: parent key is blank.")
        elif counts_by_name.get(key, 0) == 0:
            issues.append(f"Row {row_number}: parent was not found ({value!r}).")
        elif counts_by_name[key] > 1:
            issues.append(f"Row {row_number}: parent name is ambiguous ({value!r}); use a unique parent name.")
    return issues


def render_relational_creation_workflow(*, inline_name_prompt: bool = False) -> None:
    st.session_state.setdefault("relational_level_rows", [])
    st.session_state.setdefault("relational_level_next_id", 1)
    if inline_name_prompt and st.session_state.get("_datadive_active_name_prompt") == "create_relational_database":
        st.session_state.pop("_datadive_active_name_prompt", None)
    creation_notice = st.session_state.pop("_relational_creation_success_notice", None)
    if creation_notice:
        st.success(creation_notice)
    proposed_levels = []
    named_level_specs = []
    creation_sources = []
    creation_uploads_complete = True
    creation_mappings_complete = True
    creation_cycle = int(st.session_state.get("relational_create_cycle", 0))
    preset_options = ["Choose a preset", *LEVEL_PRESETS]

    add_level_col, add_level_note_col = st.columns([1, 3], vertical_alignment="center")
    with add_level_col:
        if st.button("＋ Add a level", key="relational_level_add", width="stretch"):
            next_id = st.session_state.relational_level_next_id
            st.session_state.relational_level_rows.append({"id": next_id, "preset": "Choose a preset"})
            st.session_state.relational_level_next_id = next_id + 1
            st.rerun()
    with add_level_note_col:
        st.caption("Adds a linked relational database alongside the dataset.")

    for position, row_spec in enumerate(st.session_state.relational_level_rows, start=1):
        if position > 1:
            st.divider()
        row_id = row_spec["id"]
        level_panel, source_panel = st.columns([1.05, 2.2], vertical_alignment="top")
        with level_panel:
            st.markdown(f"**Level {position}**")
            preset_key = f"relational_level_preset_{row_id}"
            preset_default = row_spec.get("preset", "Choose a preset")
            selected_preset = st.selectbox(
                f"Level {position} type", preset_options,
                index=preset_options.index(preset_default) if preset_default in preset_options else 0,
                key=preset_key, label_visibility="collapsed",
            )
            if selected_preset == "Custom name…":
                level_name = st.text_input(
                    f"Custom name for level {position}",
                    key=f"relational_level_custom_{row_id}",
                    placeholder="Enter a level name",
                    label_visibility="collapsed",
                ).strip()
            else:
                level_name = "" if selected_preset == "Choose a preset" else selected_preset
            if level_name:
                proposed_levels.append(level_name)
                named_level_specs.append((row_spec, level_name))
            if st.button("Remove level", key=f"relational_level_remove_{row_id}", width="stretch"):
                st.session_state.relational_level_rows = [item for item in st.session_state.relational_level_rows if item["id"] != row_id]
                st.rerun()

        with source_panel:
            upload_label = f"{level_name or f'Level {position}'} source · CSV or Excel"
            uploaded_source = st.file_uploader(
                upload_label, type=["csv", "xlsx", "xls"],
                key=f"relational_create_source_{row_id}_{creation_cycle}",
            )
            if uploaded_source is None:
                creation_uploads_complete = False
                st.caption("Upload this level’s table here.")
                continue
            source_raw = uploaded_source.getvalue()
            source_sig = hashlib.sha1(source_raw).hexdigest()[:10]
            source_name = uploaded_source.name
            try:
                if source_name.casefold().endswith(".csv"):
                    source_frame = _read_geoscience_csv(uploaded_source)
                else:
                    source_book = pd.ExcelFile(BytesIO(source_raw))
                    source_sheet = st.selectbox("Worksheet", source_book.sheet_names, key=f"relational_create_sheet_{row_id}_{source_sig}")
                    source_frame = _read_geoscience_excel(source_raw, source_sheet)
                    source_name = f"{source_name} [{source_sheet}]"
            except Exception as exc:
                creation_uploads_complete = False
                st.error(f"Could not read {uploaded_source.name}: {exc}")
                continue
            st.success(f"✓ {len(source_frame):,} rows ready for {level_name or f'Level {position}'}")
            mapping_panel, preview_panel = st.columns([1.1, 1.2], vertical_alignment="top")
            columns = list(source_frame.columns)
            normalized = {str(column).casefold().replace(" ", "_"): column for column in columns}
            default_name = normalized.get("name") or normalized.get("sample_name") or normalized.get("id")
            with mapping_panel:
                st.markdown("**Column naming each record**")
                name_col = st.selectbox(
                    "Column naming each record", columns,
                    index=columns.index(default_name) if default_name in columns else 0,
                    key=f"relational_create_name_{row_id}_{source_sig}", label_visibility="collapsed",
                )
                parent_col = None
                if position > 1 and len(named_level_specs) >= position:
                    parent_label = named_level_specs[position - 2][1]
                    choices = ["— select parent column —", *columns]
                    aliases = {parent_label.casefold().replace(" ", "_"), "parent", "parent_id", "parent_uid"}
                    default_parent = next((column for column in columns if str(column).casefold().replace(" ", "_") in aliases), None)
                    parent_choice = st.selectbox(
                        f"Parent key column ({parent_label})", choices,
                        index=choices.index(default_parent) if default_parent in choices else 0,
                        key=f"relational_create_parent_{row_id}_{source_sig}",
                    )
                    parent_col = parent_choice if parent_choice != choices[0] else None
                    if parent_col is None:
                        creation_mappings_complete = False
                    else:
                        parent_source = next((item for item in creation_sources if item["kind"] == "entity" and item["position"] == position - 2), None)
                        if parent_source is None:
                            creation_mappings_complete = False
                            st.info("Upload and map the parent level above to check these keys.")
                        else:
                            parent_errors = _validate_parent_keys(
                                parent_source["frame"], parent_source["name_column"],
                                source_frame, parent_col,
                            )
                            if parent_errors:
                                creation_mappings_complete = False
                                shown_errors = parent_errors[:10]
                                if len(parent_errors) > len(shown_errors):
                                    shown_errors.append(f"…and {len(parent_errors) - len(shown_errors)} more rows.")
                                st.error("Parent key column has unresolved values:\n\n" + "\n".join(f"- {issue}" for issue in shown_errors))
                fields = st.multiselect(
                    "Other columns to keep", columns, default=columns,
                    key=f"relational_create_fields_{row_id}_{source_sig}",
                )
            with preview_panel:
                st.caption(f"Preview · {len(source_frame):,} rows × {len(columns):,} columns")
                st.dataframe(source_frame.head(8), width="stretch", hide_index=True)
            creation_sources.append({
                "kind": "entity", "position": position - 1, "frame": source_frame,
                "source_name": source_name, "name_column": name_col,
                "parent_column": parent_col, "selected_columns": fields,
            })

    data_panel, data_source_panel = st.columns([1.05, 2.2], vertical_alignment="top")
    with data_panel:
        data_position = len(st.session_state.relational_level_rows) + 1
        if st.session_state.relational_level_rows:
            st.markdown(f"**Level {data_position} · Data**")
        else:
            st.markdown("**Dataset**")
    with data_source_panel:
        data_source = st.file_uploader(
            "Main data file · CSV or Excel", type=["csv", "xlsx", "xls"],
            key=f"relational_create_data_{creation_cycle}",
        )
        if data_source is None:
            creation_uploads_complete = False
        else:
            data_raw = data_source.getvalue()
            data_sig = hashlib.sha1(data_raw).hexdigest()[:10]
            data_name = data_source.name
            try:
                if data_name.casefold().endswith(".csv"):
                    data_frame = _read_geoscience_csv(data_source)
                else:
                    data_book = pd.ExcelFile(BytesIO(data_raw))
                    data_sheet = st.selectbox("Worksheet", data_book.sheet_names, key=f"relational_create_data_sheet_{data_sig}")
                    data_frame = _read_geoscience_excel(data_raw, data_sheet)
                    data_name = f"{data_name} [{data_sheet}]"
            except Exception as exc:
                data_frame = None
                creation_uploads_complete = False
                st.error(f"Could not read {data_source.name}: {exc}")
            if data_frame is not None:
                destination = "the relational database" if st.session_state.relational_level_rows else "a dataset"
                st.success(f"✓ {len(data_frame):,} rows ready to save as {destination}")
                mapping_panel, preview_panel = st.columns([1.1, 1.2], vertical_alignment="top")
                data_columns = list(data_frame.columns)
                data_parent = None
                with mapping_panel:
                    if named_level_specs:
                        parent_label = named_level_specs[-1][1]
                        choices = ["— select parent column —", *data_columns]
                        aliases = {parent_label.casefold().replace(" ", "_"), "parent", "parent_id", "parent_uid", "uid"}
                        default_parent = next((column for column in data_columns if str(column).casefold().replace(" ", "_") in aliases), None)
                        parent_choice = st.selectbox(
                            f"Parent key column ({parent_label})", choices,
                            index=choices.index(default_parent) if default_parent in choices else 0,
                            key=f"relational_create_data_parent_{data_sig}",
                        )
                        data_parent = parent_choice if parent_choice != choices[0] else None
                        if data_parent is None:
                            creation_mappings_complete = False
                        else:
                            parent_source = next((item for item in creation_sources if item["kind"] == "entity" and item["position"] == len(named_level_specs) - 1), None)
                            if parent_source is None:
                                creation_mappings_complete = False
                                st.info("Upload and map the parent level above to check these keys.")
                            else:
                                parent_errors = _validate_parent_keys(
                                    parent_source["frame"], parent_source["name_column"],
                                    data_frame, data_parent,
                                )
                                if parent_errors:
                                    creation_mappings_complete = False
                                    shown_errors = parent_errors[:10]
                                    if len(parent_errors) > len(shown_errors):
                                        shown_errors.append(f"…and {len(parent_errors) - len(shown_errors)} more rows.")
                                    st.error("Parent key column has unresolved values:\n\n" + "\n".join(f"- {issue}" for issue in shown_errors))
                    data_fields = st.multiselect(
                        "Data columns to store", data_columns,
                        default=[column for column in data_columns if column != data_parent],
                        key=f"relational_create_data_fields_{data_sig}",
                    )
                with preview_panel:
                    st.caption(f"Preview · {len(data_frame):,} rows × {len(data_columns):,} columns")
                    st.dataframe(data_frame.head(8), width="stretch", hide_index=True)
                creation_sources.append({
                    "kind": "data", "frame": data_frame, "source_name": data_name,
                    "parent_column": data_parent, "selected_columns": data_fields,
                })

    duplicate_labels = len({label.casefold() for label in proposed_levels}) != len(proposed_levels)
    if duplicate_labels:
        st.error("Hierarchy level names must be unique.")
    incomplete_levels = any(
        st.session_state.get(f"relational_level_preset_{row['id']}", row.get("preset")) == "Choose a preset"
        or (
            st.session_state.get(f"relational_level_preset_{row['id']}", row.get("preset")) == "Custom name…"
            and not st.session_state.get(f"relational_level_custom_{row['id']}", "").strip()
        )
        for row in st.session_state.relational_level_rows
    )
    name_source = next((item for item in creation_sources if item["kind"] == "data"), None)
    suggested_name = Path(name_source["source_name"].split(" [", 1)[0]).stem if name_source else ""
    suggested_name = suggested_name or ("My dataset" if not proposed_levels else "My relational database")
    create_disabled = duplicate_labels or incomplete_levels or not creation_uploads_complete or not creation_mappings_complete
    create_label = "Add dataset to project" if not proposed_levels else "Add relational database to project"
    create_download_column = None
    if inline_name_prompt:
        name_column, create_button_column = st.columns([1.5, 1], vertical_alignment="bottom")
        with name_column:
            new_title = st.text_input(
                "Dataset name" if not proposed_levels else "Database name",
                value=suggested_name,
                key=f"relational_project_database_name_{creation_cycle}",
            )
        with create_button_column:
            create_clicked = st.button(
                create_label, type="primary", key="relational_db_create",
                disabled=create_disabled or not new_title.strip(), width="stretch",
            )
    else:
        create_button_column, create_download_column = st.columns([1.15, 1])
        with create_button_column:
            st.markdown("&nbsp;", unsafe_allow_html=True)
            create_clicked = st.button(
                "Create dataset" if not proposed_levels else "Create relational database",
                type="primary", key="relational_db_create", disabled=create_disabled,
                width="stretch",
            )
    def create_named_database(new_title):
        if not proposed_levels:
            source = next(item for item in creation_sources if item["kind"] == "data")
            selected_data = source["frame"].loc[:, source["selected_columns"]].copy()
            actual = register_dataset(selected_data, new_title, source["source_name"])
            st.session_state.main_dataset_selector = actual
            st.session_state.edit_workspace_dataset = actual
            st.session_state.relational_create_cycle = creation_cycle + 1
            if inline_name_prompt:
                st.session_state["_show_project_add_choice"] = False
                st.session_state["_project_workspace_tab_default"] = "Dataset overview"
                st.session_state["_project_workspace_tabs_generation"] = int(
                    st.session_state.get("_project_workspace_tabs_generation", 0)
                ) + 1
                st.session_state["_project_dataset_added_notice"] = (
                    f"Created **{actual}** and added it to this project."
                )
            return f"Created dataset **{actual}** and added it to this project."
        path = _new_temp_path()
        try:
            create_database(path, new_title, proposed_levels)
            database_levels = levels(path)
            for source in sorted((item for item in creation_sources if item["kind"] == "entity"), key=lambda item: item["position"]):
                count, problems = import_entities(path, database_levels[source["position"]], source["frame"], name_column=source["name_column"], parent_column=source["parent_column"], selected_columns=source["selected_columns"], source_name=source["source_name"])
                if problems:
                    raise ValueError("; ".join(problems))
            for source in (item for item in creation_sources if item["kind"] == "data"):
                count, problems = import_data(path, source["frame"], parent_column=source["parent_column"], selected_columns=source["selected_columns"], source_name=source["source_name"])
                if problems:
                    raise ValueError("; ".join(problems))
            filename = new_title.removesuffix(".gpkg") + ".gpkg"
            actual_database = add_relational_database(filename.removesuffix(".gpkg"), path.read_bytes(), filename)
            _set_database(path, filename)
            st.session_state.relational_import_notice = "Database created, populated from the uploaded level tables, and added to this project."
            st.session_state.relational_create_cycle = creation_cycle + 1
            if inline_name_prompt:
                st.session_state["_show_project_add_choice"] = False
                st.session_state["project_database_choice"] = actual_database
                st.session_state["_project_workspace_tab_default"] = "Database navigation"
                st.session_state["_project_workspace_tabs_generation"] = int(
                    st.session_state.get("_project_workspace_tabs_generation", 0)
                ) + 1
                st.session_state["_project_database_added_notice"] = (
                    f"Created **{actual_database}** and added it to this project."
                )
            return f"Created **{new_title}** and added it to this project."
        except Exception as exc:
            path.unlink(missing_ok=True)
            raise RuntimeError(f"Could not create the database from these sources: {exc}") from exc
    if inline_name_prompt:
        if create_clicked:
            try:
                st.session_state["_relational_creation_success_notice"] = create_named_database(new_title.strip())
                st.rerun()
            except Exception as exc:
                st.error(str(exc))
    else:
        if create_clicked:
            request_name_prompt("create_relational_database", suggested_name)
        db_notice = render_name_prompt(
            "create_relational_database",
            title="Create dataset" if not proposed_levels else "Create relational database",
            label="Dataset name" if not proposed_levels else "Database name",
            default_name=suggested_name,
            on_submit=create_named_database,
        )
        if db_notice:
            st.success(db_notice)
    if create_download_column is not None:
        with create_download_column:
            current_database_path = Path(st.session_state.get("relational_db_path", ""))
            if proposed_levels and current_database_path.is_file():
                current_database_name = st.session_state.get("relational_db_name", "datadive_relational_database.gpkg")
                st.download_button(
                    "Download .gpkg", current_database_path.read_bytes(),
                    file_name=current_database_name, mime="application/geopackage+sqlite3",
                    key="relational_create_panel_download", width="stretch",
                )
            else:
                st.button("Download .gpkg", key="relational_create_panel_download_disabled", disabled=True, width="stretch")
