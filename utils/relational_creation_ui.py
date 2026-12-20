"""Shared relational database creation workflow for page and project dialog."""

from io import BytesIO
import hashlib
import os
from pathlib import Path
import re
import tempfile

import pandas as pd
import streamlit as st
from utils.plot_formatting import render_dataframe

from .dataset_registry import add_relational_database, register_dataset
from .name_prompt import render_name_prompt, request_name_prompt
from .relational_database import create_database, import_data, import_entities, levels

LEVEL_EXAMPLES = [
    "Project index", "Region index", "Locality index", "Outcrop / station index",
    "Sample index", "Specimen / subsample index", "Material / aliquot index",
    "Analytical run index",
]


def _clean_import_preview(frame: pd.DataFrame) -> pd.DataFrame:
    internal_columns = {"id", "uid", "parent_id", "parent_entity_id", "source", "created_at"}
    visible = frame.drop(
        columns=[
            column for column in frame.columns
            if str(column).removeprefix("Attributes · ").removeprefix("Data · ").casefold() in internal_columns
        ],
        errors="ignore",
    ).copy()
    return visible.rename(columns={
        column: str(column).removeprefix("Attributes · ").removeprefix("Data · ")
        for column in visible.columns
        if str(column).startswith(("Attributes · ", "Data · "))
    })


def _suggest_level_name(column_name: str) -> str:
    text = re.sub(r"[^a-z0-9]+", " ", str(column_name).casefold()).strip()
    if not text:
        return ""
    patterns = (
        (("outcrop", "station"), "Outcrop / station index"),
        (("specimen", "subsample", "sub sample", "aliquot"), "Specimen / subsample index"),
        (("material", "powder", "mineral"), "Material / aliquot index"),
        (("analytical run", "analysis", "lab run", "instrument run"), "Analytical run index"),
        (("locality", "location", "site"), "Locality index"),
        (("sample",), "Sample index"),
        (("region",), "Region index"),
        (("project",), "Project index"),
    )
    for words, label in patterns:
        if any(word in text for word in words):
            return label
    base = re.sub(r"\b(name|id|uid|code|number|no|identifier|key)\b", " ", text)
    base = re.sub(r"\s+", " ", base).strip()
    return f"{base.title()} index" if base else ""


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

    add_level_col, add_level_note_col = st.columns([1.45, 2.55], vertical_alignment="center")
    with add_level_col:
        if not st.session_state.relational_level_rows:
            if st.button("＋ Add a level", key="relational_level_add", use_container_width=True):
                next_id = st.session_state.relational_level_next_id
                st.session_state.relational_level_rows.append({"id": next_id, "name": ""})
                st.session_state.relational_level_next_id = next_id + 1
                st.rerun()
        else:
            upper_col, lower_col = st.columns(2, gap="small")
            with upper_col:
                add_upper = st.button(
                    "＋ Upper level", key="relational_level_add_upper",
                    help="Add a more general level above the current top level.", use_container_width=True,
                )
            with lower_col:
                add_lower = st.button(
                    "＋ Lower level", key="relational_level_add_lower",
                    help="Add a more specific level below the current deepest level.", use_container_width=True,
                )
            if add_upper or add_lower:
                next_id = st.session_state.relational_level_next_id
                new_row = {"id": next_id, "name": ""}
                if add_upper:
                    st.session_state.relational_level_rows.insert(0, new_row)
                else:
                    st.session_state.relational_level_rows.append(new_row)
                st.session_state.relational_level_next_id = next_id + 1
                st.rerun()
    with add_level_note_col:
        st.caption("Example level names: " + ", ".join(LEVEL_EXAMPLES) + ".")

    level_names = {}
    for position, row_spec in enumerate(st.session_state.relational_level_rows, start=1):
        if position > 1:
            st.divider()
        row_id = row_spec["id"]
        level_panel, source_panel = st.columns([1.12, 2.13], vertical_alignment="top")
        with source_panel:
            upload_label = f"Level {position} source · CSV or Excel"
            uploaded_source = st.file_uploader(
                upload_label, type=["csv", "xlsx", "xls"],
                key=f"relational_create_source_{row_id}_{creation_cycle}",
            )
            if uploaded_source is None:
                creation_uploads_complete = False
                st.caption("Upload this level’s table here.")
                source_frame = None
                source_name = ""
                source_sig = ""
            else:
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
                    source_frame = None
                    creation_uploads_complete = False
                    st.error(f"Could not read {uploaded_source.name}: {exc}")

        with level_panel:
            columns = list(source_frame.columns) if source_frame is not None else []
            name_col = None
            if columns:
                normalized = {str(column).casefold().replace(" ", "_"): column for column in columns}
                default_name = normalized.get("name") or normalized.get("sample_name") or normalized.get("id")
                name_key = f"relational_create_name_{row_id}_{source_sig}"
                if name_key not in st.session_state and default_name in columns:
                    st.session_state[name_key] = default_name
                name_col = st.selectbox(
                    "Column naming each record", columns,
                    key=name_key, help="This column provides the displayed name for each record.",
                )
            else:
                st.caption("Upload a table to choose the record-name column.")

            old_preset = st.session_state.get(
                f"relational_level_preset_{row_id}", row_spec.get("preset", "Choose a preset"),
            )
            old_custom = st.session_state.get(f"relational_level_custom_{row_id}", "")
            legacy_name = (
                old_custom if old_preset == "Custom name…"
                else "" if old_preset == "Choose a preset"
                else old_preset
            )
            level_name_key = f"relational_level_name_{row_id}"
            name_suggestion_key = f"relational_level_name_suggestion_{row_id}"
            suggestion = _suggest_level_name(name_col) if name_col is not None else ""
            if level_name_key not in st.session_state:
                st.session_state[level_name_key] = row_spec.get("name") or legacy_name or suggestion
                if suggestion and not (row_spec.get("name") or legacy_name):
                    st.session_state[name_suggestion_key] = suggestion
            elif suggestion:
                previous_suggestion = st.session_state.get(name_suggestion_key)
                if previous_suggestion and st.session_state[level_name_key] == previous_suggestion:
                    st.session_state[level_name_key] = suggestion
                    st.session_state[name_suggestion_key] = suggestion
                elif not st.session_state[level_name_key].strip() and not previous_suggestion:
                    st.session_state[level_name_key] = suggestion
                    st.session_state[name_suggestion_key] = suggestion
            level_name = st.text_input(
                f"Level {position} name", key=level_name_key,
                placeholder="Enter a level name",
                help="Suggested from the record-name column; edit it to suit your project.",
            ).strip()
            level_names[row_id] = level_name
            if level_name:
                proposed_levels.append(level_name)
                named_level_specs.append((row_spec, level_name))
            parent_col = None
            if source_frame is not None and position > 1:
                parent_row_id = st.session_state.relational_level_rows[position - 2]["id"]
                parent_label = level_names.get(parent_row_id, "") or f"Level {position - 1}"
                choices = ["— select parent column —", *columns]
                aliases = {parent_label.casefold().replace(" ", "_"), "parent", "parent_id", "parent_uid"}
                default_parent = next((column for column in columns if str(column).casefold().replace(" ", "_") in aliases), None)
                st.markdown(f"**Link to {parent_label}**")
                parent_choice = st.selectbox(
                    "Parent key column", choices,
                    index=choices.index(default_parent) if default_parent in choices else 0,
                    key=f"relational_create_parent_{row_id}_{source_sig}",
                    help=f"Choose the column whose values match the record-name column in {parent_label}.",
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
            if st.button("Remove level", key=f"relational_level_remove_{row_id}", width="stretch"):
                st.session_state.relational_level_rows = [item for item in st.session_state.relational_level_rows if item["id"] != row_id]
                st.rerun()

        if source_frame is None:
            continue
        with source_panel:
            st.success(f"✓ {len(source_frame):,} rows ready for {level_name or f'Level {position}'}")
        columns = list(source_frame.columns)
        st.markdown("**Columns to store**")
        fields = st.multiselect(
            "Other columns to keep", columns, default=columns,
            key=f"relational_create_fields_{row_id}_{source_sig}",
        )
        source_preview = _clean_import_preview(source_frame)
        st.caption(f"Preview · {len(source_preview):,} rows × {len(source_preview.columns):,} visible columns")
        render_dataframe(source_preview.head(5), width="stretch", height=190, hide_index=True)
        creation_sources.append({
            "kind": "entity", "position": position - 1, "frame": source_frame,
            "source_name": source_name, "name_column": name_col,
            "parent_column": parent_col, "selected_columns": fields,
        })

    data_panel, data_source_panel = st.columns([1.12, 2.13], vertical_alignment="top")
    with data_panel:
        data_position = len(st.session_state.relational_level_rows) + 1
        if st.session_state.relational_level_rows:
            st.markdown(f"**Level {data_position} · Data**")
        else:
            st.markdown("**Dataset**")
    data_frame = None
    data_parent = None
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
                data_columns = list(data_frame.columns)
                if named_level_specs:
                    with data_panel:
                        parent_label = named_level_specs[-1][1]
                        st.markdown(f"**Link to {parent_label}**")
                        choices = ["— select parent column —", *data_columns]
                        aliases = {parent_label.casefold().replace(" ", "_"), "parent", "parent_id", "parent_uid", "uid"}
                        default_parent = next((column for column in data_columns if str(column).casefold().replace(" ", "_") in aliases), None)
                        parent_choice = st.selectbox(
                            "Parent key column", choices,
                            index=choices.index(default_parent) if default_parent in choices else 0,
                            key=f"relational_create_data_parent_{data_sig}",
                            help=f"Choose the column whose values match the record-name column in {parent_label}.",
                        )
                        data_parent = parent_choice if parent_choice != choices[0] else None
                        if data_parent is None:
                            creation_mappings_complete = False
                        else:
                            parent_position = len(st.session_state.relational_level_rows) - 1
                            parent_source = next((item for item in creation_sources if item["kind"] == "entity" and item["position"] == parent_position), None)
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

    if data_frame is not None:
        data_fields = st.multiselect(
            "Data columns to store", data_columns,
            default=[column for column in data_columns if column != data_parent],
            key=f"relational_create_data_fields_{data_sig}",
        )
        data_preview = _clean_import_preview(data_frame)
        st.caption(f"Preview · {len(data_preview):,} rows × {len(data_preview.columns):,} visible columns")
        render_dataframe(data_preview.head(5), width="stretch", height=190, hide_index=True)
        creation_sources.append({
            "kind": "data", "frame": data_frame, "source_name": data_name,
            "parent_column": data_parent, "selected_columns": data_fields,
        })

    duplicate_labels = len({label.casefold() for label in proposed_levels}) != len(proposed_levels)
    if duplicate_labels:
        st.error("Hierarchy level names must be unique.")
    incomplete_levels = any(not level_names.get(row["id"], "").strip() for row in st.session_state.relational_level_rows)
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
