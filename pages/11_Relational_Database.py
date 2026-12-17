from __future__ import annotations

import hashlib
from io import BytesIO
import os
from pathlib import Path
import re
import tempfile

import pandas as pd
import streamlit as st
from streamlit.components.v1 import html as components_html

from utils.dataset_registry import activate_main_dataset, add_relational_database, register_dataset
from utils.dataset_library_ui import export_dataset_bytes
from utils.navigation import render_page_intro, render_powered_badge, render_sidebar_navigation
from utils.relational_database import (
    analysis_field_options,
    add_level,
    counts,
    create_database,
    data_frame,
    entity_frame,
    import_data,
    import_entities,
    levels,
    library_export_frame,
    migrate_v1_database,
    remove_empty_level,
    subtree_analysis_frame,
    update_level,
    validate_database,
)

LEVEL_PRESETS = [
    "Project index",
    "Region index",
    "Locality index",
    "Outcrop / station index",
    "Sample index",
    "Specimen / subsample index",
    "Material / aliquot index",
    "Analytical run index",
    "Custom name…",
]


render_sidebar_navigation()
st.title("🗃️ Relational database")
render_powered_badge("🗃️ GeoPackage powered", "https://www.geopackage.org/", "geopackage")
render_page_intro(
    "Create a relational database with the hierarchy your project needs, import linked CSVs, "
    "and select parent metadata to carry into analysis and plotting."
)
st.caption(
    "GeoPackage (.gpkg) is the portable file format. Configure as many or as few entity levels as needed, "
    "including none; Actual data links to the last configured level or stands alone."
)


def _set_database(path: Path, name: str):
    st.session_state.relational_db_path = str(path)
    st.session_state.relational_db_name = name


def _open_table_in_edit_workflow(frame: pd.DataFrame, table_name: str, *, record_type: str | None = None, level_id: int | None = None):
    metadata_columns = [
        column for column in frame.columns
        if column in {"id", "uid", "parent_id", "parent_entity_id", "display_name", "source", "created_at"}
        or not pd.api.types.is_numeric_dtype(frame[column])
    ]
    database_name = st.session_state.get("relational_db_name", "Relational database")
    saved_name = register_dataset(
        frame, f"{database_name} · {table_name}", database_name,
        metadata_columns=metadata_columns,
    )
    activate_main_dataset(saved_name)
    st.session_state.edit_workspace_dataset = saved_name
    st.session_state.main_dataset_selector = saved_name
    st.session_state.manage_edit_mode = "Edit"
    if record_type in {"entity", "data"}:
        st.session_state.relational_edit_context = {
            "dataset_name": saved_name,
            "database_path": str(st.session_state.get("relational_db_path", "")),
            "record_type": record_type,
            "level_id": level_id,
            "record_ids": [int(value) for value in frame["id"].dropna().tolist()] if "id" in frame else [],
        }
    st.switch_page("pages/4_Edit_Datasets.py")


def _new_temp_path() -> Path:
    descriptor, filename = tempfile.mkstemp(prefix="datadive_", suffix=".gpkg")
    os.close(descriptor)
    return Path(filename)


if st.session_state.get("relational_library_open_content"):
    library_path = _new_temp_path()
    library_path.write_bytes(st.session_state.pop("relational_library_open_content"))
    library_name = st.session_state.pop("relational_library_open_name", library_path.name)
    _set_database(library_path, library_name)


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


def _suggest_import_target(source_label: str, configured_levels: list[dict], target_counts: dict[str, int]) -> str:
    normalized_source = re.sub(r"[^a-z0-9]+", " ", source_label.casefold())
    for level in configured_levels:
        words = [word for word in re.findall(r"[a-z0-9]+", level["label"].casefold()) if word != "index"]
        if any(word in normalized_source.split() for word in words):
            return f"level::{level['id']}"
    return next((target for target, count in target_counts.items() if count == 0), "data")


def _validate_parent_keys(parent_frame: pd.DataFrame, parent_name_column: str, child_frame: pd.DataFrame, child_parent_column: str) -> list[str]:
    """Check child keys against the names that will be created in the parent level."""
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


def _preview_ids_at_end(frame: pd.DataFrame) -> pd.DataFrame:
    identifier_columns = [column for column in frame.columns if str(column).casefold() in {"id", "uid"}]
    other_columns = [column for column in frame.columns if column not in identifier_columns]
    return frame[other_columns + identifier_columns]


st.markdown(
    """<style>
    [class*="st-key-relational-setup-card-"] { background:#fff; border:1px solid #e3e7eb !important; border-radius:.7rem; padding:.75rem 1rem; min-height:8.5rem; }
    [class*="st-key-relational-setup-active-"] { background:#f3f7fb; border:2px solid #527b9f !important; }
    [class*="st-key-relational-section-card-"] { background:#fff; border:1px solid #e3e7eb !important; border-radius:.7rem; padding:.7rem .8rem; min-height:9.2rem; }
    [class*="st-key-relational-section-active-"] { background:#f3f7fb; border:2px solid #527b9f !important; }
    [class*="st-key-relational-section-card-"] h4, [class*="st-key-relational-section-active-"] h4 { min-height:2.6rem; margin:.1rem 0 .35rem; }
    .stTextInput, .stSelectbox, .stMultiSelect { max-width:34rem; }
    </style>""",
    unsafe_allow_html=True,
)
with st.expander("Relational database setup", expanded=not bool(st.session_state.get("relational_db_path"))):
    st.markdown("### Choose how to start")
    setup_options = [
        ("create", "＋ Create a new database", "Choose levels, upload their tables, and build a populated relational database."),
        ("open", "📂 Open an existing database", "Continue with a GeoPackage relational database you already have."),
    ]
    setup_mode = st.session_state.setdefault("relational_setup_mode", "create")
    setup_cards = st.columns(2, gap="medium")
    for column, (mode, title, description) in zip(setup_cards, setup_options):
        with column:
            card_key = f"relational-setup-active-{mode}" if setup_mode == mode else f"relational-setup-card-{mode}"
            with st.container(key=card_key, border=True):
                st.markdown(f"#### {title}")
                st.caption(description)
                if st.button(
                    "Selected" if setup_mode == mode else "Choose",
                    key=f"relational_setup_choose_{mode}",
                    disabled=setup_mode == mode,
                    use_container_width=True,
                ):
                    st.session_state.relational_setup_mode = mode
                    if mode == "create":
                        st.session_state.relational_scroll_to_create = True
                    st.rerun()
                if mode == "open" and setup_mode == "open":
                    uploaded_db = st.file_uploader(
                        "Choose a relational database (.gpkg)", type=["gpkg"],
                        key="relational_db_upload",
                    )
                    if uploaded_db is not None:
                        preview_path = _new_temp_path()
                        preview_path.write_bytes(uploaded_db.getvalue())
                        valid, error = validate_database(preview_path)
                        migrated = False
                        if not valid:
                            migrated_path = _new_temp_path()
                            if migrate_v1_database(preview_path, migrated_path):
                                preview_path.unlink(missing_ok=True)
                                preview_path = migrated_path
                                valid = True
                                migrated = True
                            else:
                                preview_path.unlink(missing_ok=True)
                                migrated_path.unlink(missing_ok=True)
                                st.error(error)
                        if valid:
                            preview_levels = levels(preview_path)
                            preview_counts, preview_data_count = counts(preview_path)
                            st.success("GeoPackage ready to review" if not migrated else "Earlier DataDive GeoPackage ready to review; it will be migrated when opened")
                            st.markdown("**Hierarchy and record counts**")
                            count_rows = [
                                {"Level": level["label"], "Records": preview_counts[level["id"]]}
                                for level in preview_levels
                            ]
                            count_rows.append({"Level": "Actual data", "Records": preview_data_count})
                            st.dataframe(pd.DataFrame(count_rows), use_container_width=True, hide_index=True)
                            if preview_levels:
                                st.markdown(f"**{preview_levels[0]['label']} preview**")
                                entity_preview = entity_frame(preview_path, preview_levels[0], limit=5, root_only=True)
                                st.dataframe(_preview_ids_at_end(entity_preview), use_container_width=True, hide_index=True)
                            st.markdown("**Actual data preview**")
                            preview_data = data_frame(preview_path, limit=5)
                            if preview_data.empty:
                                st.caption("No Actual data rows are stored yet.")
                            else:
                                st.dataframe(_preview_ids_at_end(preview_data), use_container_width=True, hide_index=True)
                            add_col, open_col = st.columns(2)
                            with add_col:
                                add_to_library = st.button(
                                    "Add to library and open", type="primary",
                                    key="relational_db_add_open", use_container_width=True,
                                )
                            with open_col:
                                open_without_adding = st.button(
                                    "Open without adding", key="relational_db_open_only",
                                    use_container_width=True,
                                )
                            if add_to_library or open_without_adding:
                                if add_to_library:
                                    library_name = add_relational_database(
                                        Path(uploaded_db.name).stem, preview_path.read_bytes(), uploaded_db.name,
                                    )
                                    st.session_state.relational_import_notice = f"Added **{library_name}** to the relational database library."
                                _set_database(preview_path, uploaded_db.name)
                                if migrated:
                                    st.session_state.relational_migration_notice = "Migrated your earlier DataDive relational database to the flexible hierarchy format."
                                st.rerun()
                            preview_path.unlink(missing_ok=True)
    if setup_mode == "create":
        st.markdown("**Create new relational database**")
        st.markdown('<div id="relational-create-form-anchor"></div>', unsafe_allow_html=True)
        st.markdown("**Build the hierarchy**")
        st.caption("Add only the levels you need, in parent-to-child order. Actual data is always the final table.")
        st.session_state.setdefault("relational_level_rows", [{"id": 1, "preset": "Sample index"}])
        st.session_state.setdefault("relational_level_next_id", 2)
        proposed_levels = []
        named_level_specs = []
        creation_sources = []
        creation_uploads_complete = True
        creation_mappings_complete = True
        creation_cycle = int(st.session_state.get("relational_create_cycle", 0))
        preset_options = ["Choose a preset", *LEVEL_PRESETS]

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
                if st.button("Remove level", key=f"relational_level_remove_{row_id}", use_container_width=True):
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
                    st.dataframe(source_frame.head(8), use_container_width=True, hide_index=True)
                creation_sources.append({
                    "kind": "entity", "position": position - 1, "frame": source_frame,
                    "source_name": source_name, "name_column": name_col,
                    "parent_column": parent_col, "selected_columns": fields,
                })

        if st.button("＋ Add a level", key="relational_level_add"):
            next_id = st.session_state.relational_level_next_id
            st.session_state.relational_level_rows.append({"id": next_id, "preset": "Choose a preset"})
            st.session_state.relational_level_next_id = next_id + 1
            st.rerun()

        if st.session_state.relational_level_rows:
            st.divider()
        data_panel, data_source_panel = st.columns([1.05, 2.2], vertical_alignment="top")
        with data_panel:
            data_position = len(st.session_state.relational_level_rows) + 1
            st.markdown(f"**Level {data_position} · Actual data**")
            st.caption("Fixed final table")
        with data_source_panel:
            data_source = st.file_uploader(
                "Actual data source · CSV or Excel", type=["csv", "xlsx", "xls"],
                key=f"relational_create_data_{creation_cycle}",
            )
            if data_source is None:
                creation_uploads_complete = False
                st.caption("Upload the measurement or observation table here.")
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
                    st.success(f"✓ {len(data_frame):,} rows ready for Actual data")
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
                        st.dataframe(data_frame.head(8), use_container_width=True, hide_index=True)
                    creation_sources.append({
                        "kind": "data", "frame": data_frame, "source_name": data_name,
                        "parent_column": data_parent, "selected_columns": data_fields,
                    })

        if not st.session_state.relational_level_rows:
            st.caption("No entity levels selected. The relational database will contain a standalone actual-data table.")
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
        create_name_column, create_button_column, create_download_column = st.columns([1.15, 1.15, 1])
        with create_name_column:
            new_title = st.text_input("Database name", value="My relational database", key="relational_db_new_title")
        with create_button_column:
            st.markdown("&nbsp;", unsafe_allow_html=True)
            if st.button("Create database and add it to the library", type="primary", key="relational_db_create", disabled=duplicate_labels or incomplete_levels or not creation_uploads_complete or not creation_mappings_complete, use_container_width=True):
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
                    filename = (new_title.strip() or "DataDive relational database").removesuffix(".gpkg") + ".gpkg"
                    add_relational_database(filename.removesuffix(".gpkg"), path.read_bytes(), filename)
                    _set_database(path, filename)
                    st.session_state.relational_import_notice = "Database created, populated from the uploaded level tables, and added to your library."
                    st.session_state.relational_create_cycle = creation_cycle + 1
                    st.rerun()
                except Exception as exc:
                    path.unlink(missing_ok=True)
                    st.error(f"Could not create the database from these sources: {exc}")
        with create_download_column:
            current_database_path = Path(st.session_state.get("relational_db_path", ""))
            if current_database_path.is_file():
                current_database_name = st.session_state.get("relational_db_name", "datadive_relational_database.gpkg")
                st.download_button(
                    "Download .gpkg", current_database_path.read_bytes(),
                    file_name=current_database_name, mime="application/geopackage+sqlite3",
                    key="relational_create_panel_download", use_container_width=True,
                )
            else:
                st.button("Download .gpkg", key="relational_create_panel_download_disabled", disabled=True, use_container_width=True)
db_path = Path(st.session_state.get("relational_db_path", "")) if st.session_state.get("relational_db_path") else None
if db_path and db_path.is_file():
    valid, validation_error = validate_database(db_path)
    if not valid:
        st.error(validation_error)
        st.session_state.pop("relational_db_path", None)
    else:
        configured_levels = levels(db_path)
        st.subheader(st.session_state.get("relational_db_name", "DataDive relational database"))
        migration_notice = st.session_state.pop("relational_migration_notice", None)
        if migration_notice:
            st.success(migration_notice)
        import_notice = st.session_state.pop("relational_import_notice", None)
        if import_notice:
            st.success(import_notice)
        structure_notice = st.session_state.pop("relational_structure_notice", None)
        if structure_notice:
            st.success(structure_notice)
        level_counts, data_count = counts(db_path)
        metric_columns = st.columns(len(configured_levels) + 1)
        for column, level in zip(metric_columns, configured_levels):
            column.metric(level["label"], f"{level_counts[level['id']]:,}")
        metric_columns[-1].metric("Data rows", f"{data_count:,}")
        current_database_bytes = db_path.read_bytes()
        relational_library = st.session_state.setdefault("relational_database_library", {})
        already_in_library = any(
            item.get("content") == current_database_bytes
            for item in relational_library.values()
        )
        if already_in_library:
            st.download_button(
                "Download relational database (.gpkg)", current_database_bytes,
                file_name=st.session_state.get("relational_db_name", "datadive_relational_database.gpkg"),
                mime="application/geopackage+sqlite3", key="relational_db_download",
            )
        else:
            library_action_col, download_action_col = st.columns(2)
            with library_action_col:
                if st.button("Add this database to the library", type="primary", key="relational_db_add_current", use_container_width=True):
                    current_filename = st.session_state.get("relational_db_name", "datadive_relational_database.gpkg")
                    saved_name = add_relational_database(
                        Path(current_filename).stem, current_database_bytes, current_filename,
                    )
                    st.session_state.relational_import_notice = f"Added **{saved_name}** to the relational database library."
                    st.rerun()
            with download_action_col:
                st.download_button(
                    "Download .gpkg", current_database_bytes,
                    file_name=st.session_state.get("relational_db_name", "datadive_relational_database.gpkg"),
                    mime="application/geopackage+sqlite3", key="relational_db_download",
                    use_container_width=True,
                )

        legacy_section = st.session_state.get("relational_active_section")
        if legacy_section in {"Import data", "Structure"}:
            initial_section = "Structure & import"
        elif legacy_section in {"Browse records", "Maintain records", "Prepare for analysis"}:
            initial_section = "Browse & use data"
        else:
            initial_section = "Browse & use data"
        active_relational_section = st.session_state.setdefault("relational_active_section", initial_section)
        if active_relational_section not in {"Structure & import", "Browse & use data"}:
            active_relational_section = initial_section
            st.session_state.relational_active_section = initial_section
        section_options = [
            ("Structure & import", "🏗️ Structure & import", "Set up levels and load linked records."),
            ("Browse & use data", "🔎 Browse & use data", "Explore, export, and edit tables in the dataset workflow."),
        ]
        section_cards = st.columns(2, gap="medium")
        for card_column, (section, title, description) in zip(section_cards, section_options):
            with card_column:
                is_active = active_relational_section == section
                card_key = f"relational-section-active-{section.replace(' ', '-').lower()}" if is_active else f"relational-section-card-{section.replace(' ', '-').lower()}"
                with st.container(key=card_key, border=True):
                    st.markdown(f"#### {title}")
                    st.caption(description)
                    if not is_active and st.button("Open", key=f"relational_section_{section}", use_container_width=True):
                        st.session_state.relational_active_section = section
                        st.rerun()
        if active_relational_section == "Structure & import":
            structure_tab, import_data_tab = st.tabs(["Structure", "Import data"])
        else:
            explore_tab, table_tab, analysis_tab = st.tabs(["Explore hierarchy", "Browse a table", "Create plotting dataset"])

        if active_relational_section == "Structure & import":
            with import_data_tab:
                st.markdown("#### Import entity records or analysis data")
                import_targets = [f"level::{level['id']}" for level in configured_levels] + ["data"]
                target_counts = {f"level::{level['id']}": level_counts[level["id"]] for level in configured_levels}
                target_counts["data"] = data_count
                def _format_import_target(key):
                    if key == "data":
                        label = "Actual data"
                    else:
                        label = next(level["label"] for level in configured_levels if key == f"level::{level['id']}")
                    tick = "☑" if target_counts[key] else "☐"
                    return f"{tick} {label} · {target_counts[key]:,} records"

                st.caption("Ticked levels already contain records. Select any populated level to add records or update matches.")
                st.markdown("**Levels in this database**")
                st.caption("☑ indicates that a level already has records. Each uploaded source below can be assigned to any level, including populated levels for updates.")
                st.write(" · ".join(_format_import_target(key) for key in import_targets))
                import_cycle = int(st.session_state.get("relational_import_cycle", 0))
                uploaded = st.file_uploader(
                    "Choose one CSV or Excel file", type=["csv", "xlsx", "xls"],
                    key=f"relational_file_upload_{import_cycle}",
                )
                if uploaded is not None:
                    raw = uploaded.getvalue()
                    file_sig = hashlib.sha1(raw).hexdigest()[:10]
                    try:
                        if uploaded.name.casefold().endswith(".csv"):
                            frame = _read_geoscience_csv(uploaded)
                            source_name = uploaded.name
                        else:
                            workbook = pd.ExcelFile(BytesIO(raw))
                            sheet = st.selectbox(
                                "Worksheet", workbook.sheet_names,
                                key=f"relational_sheet_{file_sig}",
                            )
                            frame = _read_geoscience_excel(raw, sheet)
                            source_name = f"{uploaded.name} [{sheet}]"
                    except Exception as exc:
                        frame = None
                        st.error(f"Could not read {uploaded.name}: {exc}")

                    if frame is not None:
                        target_labels = {f"level::{level['id']}": level["label"] for level in configured_levels}
                        target_labels["data"] = "Actual data"
                        proposed = _suggest_import_target(source_name, configured_levels, target_counts)
                        if proposed not in target_labels:
                            proposed = "data"
                        targets = list(target_labels)
                        target = st.radio(
                            "Import this file into", targets,
                            index=targets.index(proposed),
                            format_func=lambda key: _format_import_target(key),
                            horizontal=True,
                            key=f"relational_single_target_{file_sig}",
                        )

                        if target == "data":
                            terminal = configured_levels[-1] if configured_levels else None
                            parent_column = None
                            if terminal:
                                st.markdown(f"**Required parent link · Each data row belongs to a {terminal['label']}** *(column present in the parent level)*")
                                choices = ["— select parent column —", *frame.columns]
                                default = next((c for c in frame.columns if str(c).casefold().replace(" ", "_") in {"parent", "parent_id", "uid", terminal["label"].casefold().replace(" ", "_")}), None)
                                choice = st.selectbox("Column linking each row to its parent", choices, index=choices.index(default) if default in choices else 0, key=f"relational_parent_{file_sig}")
                                parent_column = choice if choice != choices[0] else None
                            defaults = [c for c in frame.columns if c != parent_column]
                            chosen = st.multiselect("Data fields to store", list(frame.columns), default=defaults, key=f"relational_fields_{file_sig}")
                            update = False
                            matches = []
                            if data_count:
                                update = st.radio("Import behavior", ["Add new rows", "Update matching rows and add new rows"], horizontal=True, key=f"relational_mode_{file_sig}") == "Update matching rows and add new rows"
                            if update:
                                matches = st.multiselect("Columns identifying an existing row", chosen, key=f"relational_matches_{file_sig}")
                            import_label = "Import Actual data"
                        else:
                            level = next(l for l in configured_levels if target == f"level::{l['id']}")
                            parent_level = next((l for l in configured_levels if l["position"] == level["position"] - 1), None)
                            normalized = {str(c).casefold().replace(" ", "_"): c for c in frame.columns}
                            default_name = normalized.get("name") or normalized.get("sample_name") or normalized.get("id")
                            columns = list(frame.columns)
                            name_col = st.selectbox(f"Column naming each {level['label']}", columns, index=columns.index(default_name) if default_name in columns else 0, key=f"relational_name_{file_sig}")
                            parent_column = None
                            if parent_level:
                                choices = ["— select parent column —", *columns]
                                aliases = {parent_level["label"].casefold().replace(" ", "_"), "parent", "parent_id", "parent_uid"}
                                default = next((c for c in columns if str(c).casefold().replace(" ", "_") in aliases), None)
                                choice = st.selectbox(f"Column present in parent {parent_level['label']}", choices, index=choices.index(default) if default in choices else 0, key=f"relational_entity_parent_{file_sig}")
                                parent_column = choice if choice != choices[0] else None
                            fields = st.multiselect("Fields to keep on this level", columns, default=columns, key=f"relational_entity_fields_{file_sig}")
                            update = False
                            if level_counts[level["id"]]:
                                update = st.radio("Import behavior", ["Add new records", "Update matching records and add new records"], horizontal=True, key=f"relational_entity_mode_{file_sig}") == "Update matching records and add new records"
                            import_label = f"Import {level['label']}"

                        st.caption(f"Preview · {len(frame):,} rows × {len(frame.columns):,} columns")
                        st.dataframe(frame.head(12), use_container_width=True, hide_index=True)
                        if st.button(import_label, type="primary", use_container_width=True, key=f"relational_import_single_{file_sig}"):
                            if target == "data":
                                imported, errors = import_data(db_path, frame, parent_column=parent_column, selected_columns=chosen, source_name=source_name, update_matching=update, match_columns=matches)
                                record_label = "actual data rows"
                            else:
                                imported, errors = import_entities(db_path, level, frame, name_column=name_col, parent_column=parent_column, selected_columns=fields, source_name=source_name, update_matching=update)
                                record_label = f"{level['label']} records"
                            if errors:
                                for error in errors:
                                    st.error(error)
                            elif imported:
                                st.session_state.relational_import_cycle = import_cycle + 1
                                action = "matched records updated and unmatched records added" if update else "new records added"
                                st.session_state.relational_import_notice = f"Processed {imported:,} {record_label}; {action}. The file and preview have been cleared."
                                st.rerun()
                            else:
                                st.warning("No records were imported.")

        if active_relational_section == "Browse & use data":

            with explore_tab:
                st.markdown("#### Click through the hierarchy")
                st.caption("Select one or more rows to open their children. The data panel combines measurements linked below the selected records.")
                browser_db_key = hashlib.sha1(str(db_path).encode()).hexdigest()[:10]
                generation_key = f"relational_browser_generation_{browser_db_key}"
                st.session_state.setdefault(generation_key, 0)
                browser_generation = st.session_state[generation_key]
                if st.button("Clear selection", key=f"relational_browser_clear_{browser_db_key}"):
                    st.session_state[generation_key] = browser_generation + 1
                    st.rerun()
                selected_parent_ids = None
                selected_entities = []
                selected_level_label = None
                top_level_name_by_entity_id = {}
                top_level_id_by_entity_id = {}
                if not configured_levels:
                    st.info("This database has no entity levels. Browse its standalone data table below.")
                    all_data_keys = [item["key"] for item in analysis_field_options(db_path) if item["scope"] == "data"]
                    branch_data = library_export_frame(db_path, all_data_keys)
                else:
                    branch_data = pd.DataFrame()
                    for position, level in enumerate(configured_levels):
                        if position and not selected_parent_ids:
                            break
                        visible_records = entity_frame(
                            db_path, level, limit=1000,
                            parent_ids=selected_parent_ids if position else None,
                            root_only=position == 0,
                        )
                        if visible_records.empty:
                            st.info(f"No **{level['label']}** records at this level yet.")
                            break
                        if len(visible_records) == 1000:
                            st.caption("Showing the 1,000 most recent rows at this level.")
                        if position:
                            visible_records.insert(
                                0,
                                configured_levels[0]["label"],
                                visible_records["parent_id"].map(top_level_name_by_entity_id),
                            )
                        st.markdown(f"**Level {position + 1}: {level['label']}**")
                        table_col, edit_col = st.columns([5, 1.5], gap="small")
                        with table_col:
                            selection_event = st.dataframe(
                                visible_records, use_container_width=True, hide_index=True,
                                on_select="rerun", selection_mode="multi-row",
                                key=f"relational_browser_{browser_db_key}_{browser_generation}_{level['id']}_{hashlib.sha1(','.join(map(str, selected_parent_ids or [])).encode()).hexdigest()[:10] or 'root'}",
                            )
                        selected_rows = selection_event.selection.rows
                        with edit_col:
                            st.markdown(" ")
                            if st.button(
                                f"Open selected {level['label']} in Edit values",
                                type="secondary", disabled=not selected_rows,
                                key=f"relational_explore_edit_level_{browser_db_key}_{browser_generation}_{level['id']}",
                                use_container_width=True,
                            ):
                                selected_level_frame = visible_records.iloc[selected_rows].reset_index(drop=True)
                                _open_table_in_edit_workflow(
                                    selected_level_frame, f"{level['label']} selection",
                                    record_type="entity", level_id=level["id"],
                                )
                        if not selected_rows:
                            break
                        selected_entities = [visible_records.iloc[row_index] for row_index in selected_rows]
                        selected_parent_ids = [int(entity["id"]) for entity in selected_entities]
                        selected_level_label = level["label"]
                        for entity in selected_entities:
                            entity_id = int(entity["id"])
                            if position == 0:
                                top_level_id_by_entity_id[entity_id] = entity_id
                                top_level_name_by_entity_id[entity_id] = str(entity["display_name"])
                            else:
                                parent_id = int(entity["parent_id"])
                                top_level_id_by_entity_id[entity_id] = top_level_id_by_entity_id[parent_id]
                                top_level_name_by_entity_id[entity_id] = top_level_name_by_entity_id[parent_id]
                    if selected_entities:
                        branch_frames = []
                        for entity in selected_entities:
                            entity_id = int(entity["id"])
                            entity_data = subtree_analysis_frame(db_path, entity_id)
                            if not entity_data.empty:
                                entity_data.insert(
                                    0,
                                    configured_levels[0]["label"],
                                    top_level_name_by_entity_id.get(entity_id),
                                )
                                branch_frames.append(entity_data)
                        branch_data = pd.concat(branch_frames, ignore_index=True, sort=False) if branch_frames else pd.DataFrame()
                if branch_data.empty:
                    st.info("No actual data rows are linked to these records yet." if selected_entities else "No actual data rows are available yet.")
                else:
                    if len(selected_entities) == 1:
                        st.markdown(f"#### Data below **{selected_entities[0]['display_name']}** · {len(branch_data):,} rows")
                    elif selected_entities:
                        st.markdown(f"#### Data below {len(selected_entities):,} selected {selected_level_label} records · {len(branch_data):,} rows")
                    else:
                        st.markdown(f"#### Actual data · {len(branch_data):,} rows")
                    st.dataframe(branch_data.head(500), use_container_width=True, hide_index=True)
                    if len(branch_data) > 500:
                        st.caption("Showing the first 500 rows; exports include all matching rows.")
                    export_col, library_col = st.columns(2)
                    with export_col:
                        export_format = st.selectbox(
                            "Export format", ["CSV", "Excel"],
                            key=f"relational_branch_format_{browser_db_key}_{browser_generation}",
                        )
                        export_data, export_ext, export_mime = export_dataset_bytes(branch_data, export_format)
                        st.download_button(
                            "Export selected data", export_data,
                            file_name=f"selected_relational_data.{export_ext}", mime=export_mime,
                            key=f"relational_branch_export_{browser_db_key}_{browser_generation}",
                            use_container_width=True,
                        )
                    with library_col:
                        default_branch_name = "Relational data selection"
                        if len(selected_entities) == 1:
                            default_branch_name = f"{selected_entities[0]['display_name']} data"
                        elif selected_entities:
                            default_branch_name = f"{len(selected_entities)} {selected_level_label} records data"
                        selected_ids_key = hashlib.sha1(
                            ",".join(str(int(entity["id"])) for entity in selected_entities).encode()
                        ).hexdigest()[:10] if selected_entities else "all"
                        branch_name = st.text_input(
                            "DataDive dataset name", value=default_branch_name,
                            key=f"relational_branch_name_{browser_db_key}_{browser_generation}_{selected_ids_key}",
                        )
                        if st.button(
                            "Add selection to DataDive library", type="primary",
                            disabled=not branch_name.strip(),
                            key=f"relational_branch_add_{browser_db_key}_{browser_generation}_{selected_ids_key}",
                            use_container_width=True,
                        ):
                            inherited_columns = [
                                column for column in branch_data.columns
                                if column.startswith("Level ")
                                or (configured_levels and column == configured_levels[0]["label"])
                            ]
                            saved_name = register_dataset(
                                branch_data, branch_name,
                                st.session_state.get("relational_db_name", "Relational database"),
                                metadata_columns=inherited_columns,
                            )
                            st.success(f"Added **{saved_name}** to the DataDive library. Choose it on Plots & diagrams to plot these records.")

            with table_tab:
                browse_options = [f"level::{level['id']}" for level in configured_levels] + ["data"]
                chosen_table = st.selectbox(
                    "Records to browse", browse_options,
                    format_func=lambda key: "Actual data" if key == "data" else next(level["label"] for level in configured_levels if key == f"level::{level['id']}"),
                    key="relational_browse_table",
                )
                if chosen_table == "data":
                    table = data_frame(db_path, limit=200)
                    full_table = data_frame(db_path, limit=None)
                    export_filename = "data_rows.csv"
                else:
                    level = next(item for item in configured_levels if chosen_table == f"level::{item['id']}")
                    table = entity_frame(db_path, level, limit=200)
                    full_table = entity_frame(db_path, level, limit=None)
                    export_filename = f"{level['level_key']}.csv"
                if table.empty:
                    st.info("No records in this table yet.")
                else:
                    table_col, edit_col = st.columns([5, 1.5], gap="small")
                    with table_col:
                        st.dataframe(table, use_container_width=True, hide_index=True)
                    with edit_col:
                        st.markdown(" ")
                        edit_label = "Open Actual data in Edit values" if chosen_table == "data" else f"Open {level['label']} in Edit values"
                        if st.button(edit_label, type="secondary", key=f"relational_browse_edit_as_dataset_{chosen_table}", use_container_width=True):
                            dataset_name = "Actual data" if chosen_table == "data" else level["label"]
                            _open_table_in_edit_workflow(
                                full_table, dataset_name,
                                record_type="data" if chosen_table == "data" else "entity",
                                level_id=None if chosen_table == "data" else level["id"],
                            )
                    st.caption("Showing up to 200 recent records. The action opens Edit values directly. IDs remain available as dataset columns.")
                    export_col, _ = st.columns([1.5, 5])
                    with export_col:
                        export_format = st.selectbox(
                            "Export format", ["CSV", "Excel"],
                            key=f"relational_table_format_{chosen_table}",
                        )
                        export_data, export_ext, export_mime = export_dataset_bytes(full_table, export_format)
                        st.download_button(
                            "Export these records", export_data,
                            file_name=f"{Path(export_filename).stem}.{export_ext}", mime=export_mime,
                            key=f"relational_browse_export_{chosen_table}",
                            use_container_width=True,
                        )

        if active_relational_section == "Browse & use data":
            with analysis_tab:

                st.markdown("#### Create a plotting dataset")
                st.caption("Choose measurement fields and parent-level metadata, then add the joined table to the DataDive library for plotting or export.")
                field_options = analysis_field_options(db_path)
                data_default = [item["key"] for item in field_options if item["scope"] == "data"]
                if not field_options:
                    st.info("Import data rows first. You can then select fields from any linked parent level.")
                else:
                    selected_fields = st.multiselect(
                        "Fields for the analysis-ready table",
                        [item["key"] for item in field_options], default=data_default,
                        format_func=lambda key: next(item["label"] for item in field_options if item["key"] == key),
                        key=f"relational_analysis_fields_{hashlib.sha1(str(db_path).encode()).hexdigest()[:10]}",
                        help="Choose any data fields and any available fields from each parent level. Parent values are joined onto the data rows for analysis; they are not duplicated in the stored measurements.",
                    )
                    prepared = library_export_frame(db_path, selected_fields)
                    st.caption(f"Joined analysis view · {len(prepared):,} rows × {len(prepared.columns):,} selected fields")
                    st.dataframe(prepared.head(30), use_container_width=True, hide_index=True)
                    export_col, library_col = st.columns(2)
                    with export_col:
                        export_format = st.selectbox(
                            "Export format", ["CSV", "Excel"],
                            key="relational_analysis_export_format",
                        )
                        export_data, export_ext, export_mime = export_dataset_bytes(prepared, export_format)
                        st.download_button(
                            "Export analysis table", export_data,
                            file_name=f"datadive_analysis_view.{export_ext}", mime=export_mime,
                            key="relational_analysis_csv_export", use_container_width=True,
                        )
                    with library_col:
                        dataset_name = st.text_input("DataDive dataset name", value="Relational database analysis", key="relational_analysis_dataset_name")
                        if st.button("Add analysis view to DataDive library", type="primary", key="relational_analysis_add_library", disabled=prepared.empty or not dataset_name.strip(), use_container_width=True):
                            inherited_labels = [item["label"] for item in field_options if item["key"] in selected_fields and item["scope"] != "data"]
                            saved_name = register_dataset(
                                prepared, dataset_name, st.session_state.get("relational_db_name", "Relational database"),
                                metadata_columns=inherited_labels,
                            )
                            st.success(f"Added **{saved_name}** to the DataDive dataset library.")

        if active_relational_section == "Structure & import":
            with structure_tab:

                st.markdown("#### This database’s hierarchy")
                if configured_levels:
                    st.markdown(" → ".join([level["label"] for level in configured_levels] + ["Actual data"]))
                else:
                    st.markdown("Actual data (standalone, with no parent entity level)")
                st.caption("You can edit this hierarchy after creation. Existing records keep their current parent links when a level is added or renamed; new imports follow the updated order. An empty level can be removed safely.")
                db_key = hashlib.sha1(str(db_path).encode()).hexdigest()[:10]
                if configured_levels:
                    st.markdown("**Rename a level**")
                    rename_id = st.selectbox(
                        "Level", [level["id"] for level in configured_levels],
                        format_func=lambda level_id: next(level["label"] for level in configured_levels if level["id"] == level_id),
                        key=f"relational_rename_level_select_{db_key}_{len(configured_levels)}",
                    )
                    rename_level = next(level for level in configured_levels if level["id"] == rename_id)
                    renamed_label = st.text_input(
                        "Level name", value=rename_level["label"],
                        key=f"relational_rename_level_value_{db_key}_{rename_id}_{hashlib.sha1(rename_level['label'].encode()).hexdigest()[:8]}",
                    )
                    if st.button("Save level name", key=f"relational_rename_level_{db_key}"):
                        try:
                            update_level(db_path, rename_id, renamed_label)
                            st.session_state.relational_structure_notice = "Hierarchy level renamed. Existing record links are unchanged."
                            st.rerun()
                        except ValueError as exc:
                            st.error(str(exc))

                    st.markdown("**Remove an unused level**")
                    remove_id = st.selectbox(
                        "Level to remove", [level["id"] for level in configured_levels],
                        format_func=lambda level_id: next(level["label"] for level in configured_levels if level["id"] == level_id),
                        key=f"relational_remove_level_select_{db_key}_{len(configured_levels)}",
                    )
                    remove_level = next(level for level in configured_levels if level["id"] == remove_id)
                    remove_count = level_counts.get(remove_id, 0)
                    if remove_count:
                        st.caption(f"This level contains {remove_count:,} records. Reassign or delete them before removing the level.")
                    if st.button("Remove empty level", disabled=bool(remove_count), key=f"relational_remove_level_{db_key}"):
                        try:
                            remove_empty_level(db_path, remove_id)
                            st.session_state.relational_structure_notice = "Empty hierarchy level removed."
                            st.rerun()
                        except ValueError as exc:
                            st.error(str(exc))

                st.markdown("**Add a level**")
                add_preset_options = ["Choose a preset", *LEVEL_PRESETS]
                add_preset = st.selectbox(
                    "New level preset", add_preset_options,
                    key=f"relational_add_level_preset_{db_key}_{len(configured_levels)}",
                )
                if add_preset == "Custom name…":
                    add_label = st.text_input("Custom level name", key=f"relational_add_level_custom_{db_key}_{len(configured_levels)}")
                elif add_preset == "Choose a preset":
                    add_label = ""
                else:
                    add_label = add_preset
                insert_options = ["At the end", *[f"Before {level['label']}" for level in configured_levels]]
                insert_choice = st.selectbox(
                    "Place new level", insert_options, key=f"relational_add_level_position_{db_key}_{len(configured_levels)}"
                )
                insert_position = len(configured_levels) if insert_choice == "At the end" else next(
                    level["position"] for level in configured_levels if insert_choice == f"Before {level['label']}"
                )
                if st.button(
                    "Add level to this database", type="primary",
                    key=f"relational_add_level_{db_key}_{len(configured_levels)}",
                    disabled=add_preset == "Choose a preset" or (add_preset == "Custom name…" and not add_label.strip()),
                ):
                    try:
                        add_level(db_path, add_label, insert_position)
                        st.session_state.relational_structure_notice = f"Added **{add_label}** to the hierarchy. Existing records retain their current parent links."
                        st.rerun()
                    except ValueError as exc:
                        st.error(str(exc))
                st.info("Locality maps, GPS at multiple scales, linked images, and thin-section coordinates are planned follow-on features.")

if st.session_state.pop("relational_scroll_to_create", False):
    components_html(
        """<script>
        setTimeout(() => {
          const target = window.parent.document.getElementById('relational-create-form-anchor');
          if (target) target.scrollIntoView({behavior: 'smooth', block: 'start'});
        }, 250);
        </script>""",
        height=0,
        scrolling=False,
    )
