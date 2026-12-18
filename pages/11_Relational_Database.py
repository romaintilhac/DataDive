from __future__ import annotations

import hashlib
from io import BytesIO
import os
from pathlib import Path
import re
import tempfile

import pandas as pd
import streamlit as st
from utils.name_prompt import render_name_prompt, request_name_prompt
from utils.relational_creation_ui import render_relational_creation_workflow

from utils.dataset_registry import add_relational_database, register_dataset
from utils.navigation import render_page_intro, render_sidebar_navigation
from utils.relational_database import (
    add_level,
    counts,
    create_database,
    data_frame,
    entity_frame,
    import_data,
    import_entities,
    levels,
    migrate_v1_database,
    remove_empty_level,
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
st.title("🗃️ Database structure & import")
render_page_intro("Create, open, and maintain relational databases. Plottable tables belong in the project’s dataset overview.")


def _set_database(path: Path, name: str):
    st.session_state.relational_db_path = str(path)
    st.session_state.relational_db_name = name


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
with st.expander("Create or open", expanded=not bool(st.session_state.get("relational_db_path"))):
    setup_options = [
        ("create", "＋ Create from data"),
        ("open", "📂 Open an existing database"),
    ]
    setup_mode = st.session_state.setdefault("relational_setup_mode", "create")
    setup_cards = st.columns(2, gap="medium")
    for column, (mode, title) in zip(setup_cards, setup_options):
        with column:
            card_key = f"relational-setup-active-{mode}" if setup_mode == mode else f"relational-setup-card-{mode}"
            with st.container(key=card_key, border=True):
                st.markdown(f"#### {title}")
                if st.button(
                    "Selected" if setup_mode == mode else "Choose",
                    key=f"relational_setup_choose_{mode}",
                    disabled=setup_mode == mode,
                    width="stretch",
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
                            st.dataframe(pd.DataFrame(count_rows), width="stretch", hide_index=True)
                            if preview_levels:
                                st.markdown(f"**{preview_levels[0]['label']} preview**")
                                entity_preview = entity_frame(preview_path, preview_levels[0], limit=5, root_only=True)
                                st.dataframe(_preview_ids_at_end(entity_preview), width="stretch", hide_index=True)
                            st.markdown("**Actual data preview**")
                            preview_data = data_frame(preview_path, limit=5)
                            if preview_data.empty:
                                st.caption("No Actual data rows are stored yet.")
                            else:
                                st.dataframe(_preview_ids_at_end(preview_data), width="stretch", hide_index=True)
                            add_col, open_col = st.columns(2)
                            with add_col:
                                add_to_library = st.button(
                                    "Add to project and open", type="primary",
                                    key="relational_db_add_open", width="stretch",
                                )
                            with open_col:
                                open_without_adding = st.button(
                                    "Open without adding", key="relational_db_open_only",
                                    width="stretch",
                                )
                            if add_to_library or open_without_adding:
                                if add_to_library:
                                    library_name = add_relational_database(
                                        Path(uploaded_db.name).stem, preview_path.read_bytes(), uploaded_db.name,
                                    )
                                    st.session_state.relational_import_notice = f"Added **{library_name}** to this project’s relational databases."
                                _set_database(preview_path, uploaded_db.name)
                                if migrated:
                                    st.session_state.relational_migration_notice = "Migrated your earlier DataDive relational database to the flexible hierarchy format."
                                st.rerun()
                            preview_path.unlink(missing_ok=True)
    if setup_mode == "create":
        render_relational_creation_workflow()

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
        project_database_name = st.session_state.get("project_database_edit_name")
        if (
            project_database_name in relational_library
            and st.session_state.get("project_database_edit_path") == str(db_path)
        ):
            relational_library[project_database_name]["content"] = current_database_bytes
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
                if st.button("Add database to this project", type="primary", key="relational_db_add_current", width="stretch"):
                    current_filename = st.session_state.get("relational_db_name", "datadive_relational_database.gpkg")
                    saved_name = add_relational_database(
                        Path(current_filename).stem, current_database_bytes, current_filename,
                    )
                    st.session_state.relational_import_notice = f"Added **{saved_name}** to this project’s relational databases."
                    st.rerun()
            with download_action_col:
                st.download_button(
                    "Download .gpkg", current_database_bytes,
                    file_name=st.session_state.get("relational_db_name", "datadive_relational_database.gpkg"),
                    mime="application/geopackage+sqlite3", key="relational_db_download",
                    width="stretch",
                )

        active_relational_section = "Structure & import"
        st.session_state.relational_active_section = active_relational_section
        structure_tab, import_data_tab = st.tabs(["Structure", "Import data"])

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
                        st.dataframe(frame.head(12), width="stretch", hide_index=True)
                        if st.button(import_label, type="primary", width="stretch", key=f"relational_import_single_{file_sig}"):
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
    st.html(
        """<script>
        setTimeout(() => {
          const target = window.parent.document.getElementById('relational-create-form-anchor');
          if (target) target.scrollIntoView({behavior: 'smooth', block: 'start'});
        }, 250);
        </script>""",
        unsafe_allow_javascript=True,
    )
