"""M3G database management controls for datasets already in the library."""

from importlib import resources
import hashlib
import json
from pathlib import Path

import pandas as pd
import streamlit as st
from streamlit.components.v1 import declare_component

from m3g import CompositionDatabase, DatabaseManager, DatabaseUpdater
from utils.dataset_registry import register_dataset
from utils.dataset_registry import ensure_dataset_registry
from utils.navigation import render_section_description
from utils.deployment import is_ephemeral_hosted_mode

_role_chips = declare_component(
    "datadive_m3g_mapping_role_chips",
    path=str(Path(__file__).parent / "dataset_role_chips_component"),
)


LOCAL_BUILTIN_NAME = "DataDive_Built_In"
SHIPPED_BUILTIN_LABEL = "Shipped M3G original (read-only)"
LOCAL_BUILTIN_LABEL = "Local built-in database (editable copy)"


def _bundled_database():
    data_dir = Path(str(resources.files("m3g").joinpath("data")))
    return CompositionDatabase(
        data_dir / "reference_compositions.csv",
        data_dir / "variable_definitions.csv",
    )


def _database_for_target(target, manager):
    if target == LOCAL_BUILTIN_LABEL:
        return CompositionDatabase(LOCAL_BUILTIN_NAME)
    return CompositionDatabase(target)


def _target_paths(target, manager):
    if target == LOCAL_BUILTIN_LABEL:
        paths = manager.database_paths(LOCAL_BUILTIN_NAME)
        if paths is None:
            raise FileNotFoundError("The editable local built-in copy does not exist.")
        return paths
    paths = manager.database_paths(target)
    if paths is None:
        raise FileNotFoundError(f"Saved library {target!r} could not be found.")
    return paths


def _use_database(database, label, dataset_name=None):
    analysis_df = database.df.rename(columns={"name": "Sample"}).copy()
    metadata_columns = ["Sample"] + [
        column for column in database.metadata_columns if column in analysis_df.columns
    ]
    actual_name = register_dataset(
        analysis_df, dataset_name or label, metadata_columns=metadata_columns
    )
    st.success(f"Added {len(analysis_df)} records from {label} as dataset **{actual_name}**. Assign its role in the dataset preview below.")


def render_composition_library():
    hosted = is_ephemeral_hosted_mode()
    manager = None if hosted else DatabaseManager()
    st.subheader("🧪 Manage M3G database")
    render_section_description("M3G (Modelling Mantle Magmatism for Geochemists) is the built-in reference database. Browse its data, add it to this session, or create an editable copy.")
    st.warning("Under development: M3G and its database are still under development; available data and features may change.")

    bundled = None
    try:
        bundled = _bundled_database()
    except Exception as exc:
        st.error(f"Could not load the bundled M3G database: {exc}")

    all_saved_names = [] if hosted else manager.list_databases()
    local_builtin_exists = LOCAL_BUILTIN_NAME in all_saved_names
    saved_names = [name for name in all_saved_names if name != LOCAL_BUILTIN_NAME]
    choices = [SHIPPED_BUILTIN_LABEL]
    if local_builtin_exists:
        choices.append(LOCAL_BUILTIN_LABEL)
    choices.extend(saved_names)

    with st.expander("🔎 Browse and add M3G reference data", expanded=True):
        if st.session_state.get("m3g_database_to_inspect") not in choices:
            st.session_state.pop("m3g_database_to_inspect", None)
        selected = st.selectbox("Database to inspect", choices, key="m3g_database_to_inspect")
        selected_db = None
        try:
            if selected == SHIPPED_BUILTIN_LABEL:
                selected_db = bundled
            else:
                selected_db = _database_for_target(selected, manager)
            if selected_db is not None:
                st.write(
                    f"**{len(selected_db):,} records** · "
                    f"**{len(selected_db.composition_columns)} composition variables** · "
                    f"types: {', '.join(selected_db.available_types()) or 'not specified'}"
                )
                st.dataframe(selected_db.df, use_container_width=True, hide_index=True)
                st.download_button(
                    "Download selected database", selected_db.df.to_csv(index=False).encode("utf-8"),
                    file_name=f"{selected.replace(' ', '_').lower()}.csv",
                    mime="text/csv", key="download_m3g_database", use_container_width=True,
                )

                use_col, copy_col = st.columns(2)
                with use_col, st.container(border=True):
                    st.markdown("**📥 Use in this session**")
                    render_section_description("Adds a working dataset for this DataDive session. This does not save a reusable M3G library.")
                    suggested_name = {
                        SHIPPED_BUILTIN_LABEL: "M3G Built-in Reference",
                        LOCAL_BUILTIN_LABEL: "M3G Built-in (local)",
                    }.get(selected, selected)
                    dataset_name = st.text_input(
                        "Session dataset name",
                        value=suggested_name,
                        key=f"m3g_reference_dataset_name_{selected}",
                    )
                    if st.button("Add to session datasets", type="primary", key="load_m3g_database", use_container_width=True):
                        _use_database(selected_db, selected, dataset_name.strip())
                with copy_col, st.container(border=True):
                    if hosted:
                        st.markdown("**Hosted session**")
                        st.caption("Only the bundled read-only M3G reference is available here. Run DataDive locally to create or update a persistent M3G library.")
                    elif bundled is not None:
                        st.markdown("**🧬 Create an editable copy**")
                        render_section_description("Creates a persistent, user-named copy of the shipped M3G references. Maintain or update this copy independently from the read-only original.")
                        clone_name = st.text_input(
                            "Library name", value="M3G_Reference_Copy", key="m3g_clone_name",
                            placeholder="New library name",
                        )
                        if st.button("Create editable M3G copy", type="primary", key="clone_bundled_database", use_container_width=True):
                            try:
                                location = manager.add_database(clone_name, bundled)
                                st.success(f"Created {clone_name} at {location}.")
                            except FileExistsError:
                                st.error("That name already exists. Choose a new name to preserve it.")
                            except Exception as exc:
                                st.error(f"Could not create editable copy: {exc}")
                    else:
                        st.info("The shipped M3G source is unavailable, so an editable copy cannot be created.")
        except Exception as exc:
            st.error(f"Could not open database: {exc}")

    render_section_description("The shipped original is read-only. Editable copies are independent and can be updated after validation.")

def render_m3g_dataset_combination():
    """Map, validate, and append one library dataset to an M3G database."""
    if is_ephemeral_hosted_mode():
        st.info("Persistent M3G library updates are available when DataDive runs locally. The hosted app only uses the bundled M3G reference data.")
        return
    manager = DatabaseManager()
    bundled = None
    try:
        bundled = _bundled_database()
    except Exception as exc:
        st.error(f"Could not load the bundled M3G definitions: {exc}")
    all_saved_names = manager.list_databases()
    local_builtin_exists = LOCAL_BUILTIN_NAME in all_saved_names
    saved_names = [name for name in all_saved_names if name != LOCAL_BUILTIN_NAME]
    st.markdown("#### Map and validate for M3G")
    render_section_description("Select a source dataset, map its identifiers, metadata, and composition columns, validate the mapping, then confirm the append to an editable M3G library. The shipped original remains read-only.")
    dataset_library = ensure_dataset_registry()
    dataset_names = list(dataset_library)
    if not dataset_names:
        st.info("Import a source dataset first. It will be available here for mapping into the selected M3G library.")
        return

    if st.session_state.get("composition_source_dataset") not in dataset_names:
        st.session_state["composition_source_dataset"] = dataset_names[0]
    source_dataset_name = st.selectbox(
        "Source dataset to map into M3G", dataset_names,
        index=dataset_names.index(st.session_state["composition_source_dataset"]),
        key="composition_source_dataset",
    )
    source = dataset_library[source_dataset_name]["data"].copy()
    source_signature = hashlib.sha1((source_dataset_name + source.to_csv(index=False)).encode("utf-8")).hexdigest()

    try:
        file_token = source_signature[:12]
        columns = list(source.columns)
        if not columns:
            st.error("The selected dataset has no columns.")
            return

        metadata_fields = list(bundled.metadata_columns) if bundled is not None else ["lithology", "source"]
        def normalized(value):
            return "".join(character.casefold() for character in str(value) if character.isalnum())

        def choose_source(label, guesses, allow_fixed=False, default=None):
            guess = default or next(
                (column for column in columns if normalized(column) in {normalized(item) for item in guesses}),
                None,
            )
            choices = ["None", *columns]
            if allow_fixed:
                choices.append("Use a fixed value")
            return st.selectbox(
                label, choices, index=choices.index(guess) if guess in choices else 0,
                key=f"m3g_field_map_{file_token}_{normalized(label)}",
            )

        st.caption(f"**{source_dataset_name}** · {len(source):,} rows × {len(columns):,} columns")
        with st.expander("Preview selected dataset", expanded=False):
            st.dataframe(source.head(8), use_container_width=True, hide_index=True)

        st.markdown("#### Map and validate incoming dataset")
        name_col, reference_col, type_col = st.columns(3)
        with name_col:
            name_source = choose_source("Record name", ["name", "Sample", "sample", "Sample_ID", "SampleID"])
        with reference_col:
            reference_source = choose_source("Reference", ["reference", "publication", "citation", "doi"], allow_fixed=True)
        fixed_reference = ""
        if reference_source == "Use a fixed value":
            fixed_reference = st.text_input(
                "Reference value", value=source_dataset_name,
                key=f"m3g_fixed_reference_{file_token}",
            )
        with type_col:
            fixed_type_values = [f"Fixed value: {kind}" for kind in ("bulk", "mineral", "melt", "fluid", "other")]
            guessed_type = next((c for c in columns if normalized(c) in {"type", "material", "materialtype"}), None)
            type_options = ["None", *columns, *fixed_type_values]
            type_choice = st.selectbox(
                "Material type (optional)", type_options,
                index=type_options.index(guessed_type or "Fixed value: bulk"),
                key=f"m3g_field_map_{file_token}_materialtype",
            )
        type_source = type_choice if type_choice in columns else None
        fixed_type_value = type_choice.split(": ", 1)[1] if type_choice in fixed_type_values else "bulk"
        if reference_source == "Use a fixed value":
            render_section_description("All imported records will use the reference value entered above.")

        used_sources = {
            value for value in (name_source, reference_source, type_source)
            if value not in (None, "None", "Use a fixed value")
        }
        metadata_mapping = {}
        with st.expander("Map optional M3G metadata fields", expanded=False):
            render_section_description("These fields use the names already defined in the bundled M3G database.")
            for start in range(0, len(metadata_fields), 2):
                field_columns = st.columns(2)
                for field_col, field in zip(field_columns, metadata_fields[start:start + 2]):
                    with field_col:
                        selected = choose_source(field, [field])
                    if selected != "None":
                        metadata_mapping[field] = selected

        id_and_field_sources = used_sources | set(metadata_mapping.values())
        canonical_identifiers = {"name", "reference", "type"}
        remaining_columns = [
            column for column in columns
            if column not in id_and_field_sources and normalized(column) not in canonical_identifiers
        ]
        registered_metadata = set(dataset_library[source_dataset_name].get("metadata_columns", []))
        metadata_defaults = [
            column for column in remaining_columns
            if column in registered_metadata or not pd.api.types.is_numeric_dtype(source[column])
        ]
        role_token = hashlib.sha1(
            repr((source_signature, tuple(sorted(id_and_field_sources)))).encode("utf-8")
        ).hexdigest()[:10]
        st.markdown("**Columns to keep as metadata**")
        metadata_role_value = _role_chips(
            items=remaining_columns, selected=metadata_defaults, default=metadata_defaults,
            role="metadata", key=f"m3g_metadata_role_{role_token}",
        )
        extra_metadata = (
            [column for column in metadata_role_value if column in remaining_columns]
            if isinstance(metadata_role_value, list) else metadata_defaults
        )
        data_candidates = [column for column in remaining_columns if column not in extra_metadata]
        data_defaults = [column for column in data_candidates if pd.api.types.is_numeric_dtype(source[column])]
        st.markdown("**Columns to keep as data**")
        data_role_value = _role_chips(
            items=data_candidates, selected=data_defaults, default=data_defaults,
            role="data", key=f"m3g_data_role_{role_token}",
        )
        variable_columns = (
            [column for column in data_role_value if column in data_candidates]
            if isinstance(data_role_value, list) else data_defaults
        )

        builtin_variables = list(bundled.composition_columns) if bundled is not None else []
        variable_mapping = {}
        if variable_columns:
            with st.expander("Map selected data columns to M3G variables", expanded=False):
                render_section_description("Detected matches are preselected. Keep the incoming name for a new variable.")
                for start in range(0, len(variable_columns), 2):
                    map_columns = st.columns(2)
                    for map_col, incoming in zip(map_columns, variable_columns[start:start + 2]):
                        matching = next((name for name in builtin_variables if normalized(name) == normalized(incoming)), None)
                        keep_label = f"Keep incoming name: {incoming}"
                        options = [keep_label, *builtin_variables]
                        selected = map_col.selectbox(
                            incoming, options,
                            index=options.index(matching or keep_label),
                            key=f"m3g_variable_map_{file_token}_{normalized(incoming)}",
                        )
                        variable_mapping[incoming] = incoming if selected == keep_label else selected

        mapping = {}
        if name_source != "None":
            mapping["name"] = name_source
        if reference_source == "Use a fixed value":
            reference_source = "__DataDive_reference_value"
        if reference_source != "None":
            mapping["reference"] = reference_source
        if type_source is not None:
            mapping["type"] = type_source
        else:
            mapping["type"] = "__DataDive_material_type"

        fixed_type = type_source is None
        assigned_sources = (
            [value for value in (name_source, reference_source, type_source) if value not in (None, "None", "Use a fixed value")]
            + list(metadata_mapping.values()) + extra_metadata + variable_columns
        )
        selected_sources = list(dict.fromkeys(assigned_sources))
        source_for_editor = source.copy()
        if reference_source == "__DataDive_reference_value":
            source_for_editor[reference_source] = fixed_reference
        if fixed_type:
            source_for_editor["__DataDive_material_type"] = fixed_type_value
            selected_sources.append("__DataDive_material_type")

        with st.expander("Edit dataset", expanded=False):
            render_section_description("Edit only the fields selected above. M3G will check identifiers, metadata, and numeric measurements before updating a library.")
            edited_values = st.data_editor(
                source_for_editor[selected_sources], use_container_width=True,
                hide_index=True, num_rows="fixed",
                key=f"m3g_dataset_editor_{file_token}_{role_token}",
            )
        import_source = edited_values.copy()
        metadata_renames = {source_column: field for field, source_column in metadata_mapping.items()}
        metadata_cols = list(metadata_mapping) + extra_metadata
        import_source = import_source.rename(columns=metadata_renames)
        import_source = import_source.rename(columns=variable_mapping)
        composition_columns = list(variable_mapping.values())
        duplicate_sources = sorted({column for column in assigned_sources if assigned_sources.count(column) > 1})
        duplicate_targets = sorted({
            target for target in composition_columns + metadata_cols + ["name", "reference", "type"]
            if (composition_columns + metadata_cols + ["name", "reference", "type"]).count(target) > 1
        })
        import_signature = hashlib.sha256(
            (source_signature + import_source.to_csv(index=False) + json.dumps({
                "mapping": mapping, "metadata": metadata_mapping,
                "extra_metadata": extra_metadata, "variables": variable_mapping,
                "fixed_reference": fixed_reference,
            }, sort_keys=True)).encode("utf-8")
        ).hexdigest()
        mapping_valid = (
            name_source != "None" and reference_source != "None"
            and (reference_source != "__DataDive_reference_value" or bool(fixed_reference.strip()))
            and not duplicate_sources and not duplicate_targets
        )
        if duplicate_sources:
            st.error(f"A source column is mapped to more than one field: {', '.join(duplicate_sources)}. Choose distinct columns.")
        if duplicate_targets:
            st.error(f"Multiple incoming columns map to the same M3G variable: {', '.join(duplicate_targets)}. Choose distinct targets.")
        if name_source == "None" or reference_source == "None":
            st.warning("Map both Name and Reference before validating the import.")
        if st.button("Validate metadata and composition data", type="primary", key="validate_composition_import", disabled=not variable_columns or not mapping_valid):
            imported = CompositionDatabase.from_csv(
                import_source, mapping=mapping, metadata_columns=metadata_cols,
                variable_columns=composition_columns,
            )
            st.session_state.composition_import_df = imported.df
            st.session_state.composition_import_definitions = imported.variable_definitions
            st.session_state.composition_import_metadata = imported.metadata_columns
            st.session_state.composition_import_report = imported.import_report.to_dict()
            st.session_state.composition_import_mapping = mapping
            st.session_state.composition_import_signature = import_signature

        report = (
            st.session_state.get("composition_import_report")
            if st.session_state.get("composition_import_signature") == import_signature
            else None
        )
        if report:
            if report["is_valid"]:
                st.success("Import is valid. Review the normalized records before saving or updating a library.")
            else:
                st.error("Import has validation errors; it cannot be saved or used to update a library.")
            for warning in report["warnings"]:
                st.warning(warning)
            for error in report["errors"]:
                st.error(error)
            st.json(report["summary"])
            imported_df = st.session_state.composition_import_df
            st.dataframe(imported_df, use_container_width=True, hide_index=True)

            if report["is_valid"]:
                st.markdown("#### 2. Update an existing M3G library")
                render_section_description(
                    "This is the database-maintenance action: choose the library, preview the proposed append, "
                    "then confirm it. New records are appended; matching existing records are rejected as duplicates "
                    "and are not edited in place."
                )
                _render_update_controls(
                    manager, saved_names, local_builtin_exists, import_signature
                )


    except Exception as exc:
        st.error(f"Could not read or validate the selected dataset: {exc}")


def _staged_import_database():
    metadata = st.session_state.composition_import_metadata
    definitions = st.session_state.composition_import_definitions
    definitions = definitions.loc[~definitions["variable"].isin(metadata)]
    return CompositionDatabase(
        st.session_state.composition_import_df,
        variable_definitions=definitions,
        metadata_columns=metadata,
    )


def _render_update_controls(manager, saved_names, local_builtin_exists, import_signature):
    targets = list(saved_names)
    if local_builtin_exists:
        targets.insert(0, LOCAL_BUILTIN_LABEL)
    if not targets:
        st.info("Create an editable copy or named library before updating a database.")
        return

    render_section_description("Select the destination, review the validation report, then confirm the append. Existing records are preserved and backups are made before writing.")
    target = st.selectbox("M3G library to update", targets, key="composition_update_target")
    validation_key = "composition_update_validation"
    if st.button("Check and preview this update", type="primary", key="validate_database_update"):
        try:
            current = _database_for_target(target, manager)
            incoming = _staged_import_database()
            paths = _target_paths(target, manager)
            metadata = list(dict.fromkeys(current.metadata_columns + incoming.metadata_columns))
            updater = DatabaseUpdater(paths[0], paths[1], metadata_columns=metadata)
            existing_variables = set(current.variable_definitions["variable"].dropna().astype(str))
            additions = incoming.variable_definitions.loc[
                incoming.variable_definitions["variable"].astype(str).isin(incoming.composition_columns)
                & ~incoming.variable_definitions["variable"].astype(str).isin(existing_variables)
            ]
            result = updater.stage(incoming.df, new_definitions=additions)
            st.session_state[validation_key] = {
                "target": target,
                "report": result.to_dict(),
                "rows": incoming.df,
                "definitions": additions,
                "metadata": metadata,
                "import_signature": import_signature,
            }
        except Exception as exc:
            st.error(f"Could not validate database update: {exc}")

    staged = st.session_state.get(validation_key)
    if staged and staged["target"] == target and staged.get("import_signature") == import_signature:
        st.write("**Update validation report**")
        st.json(staged["report"])
        if staged["report"]["is_valid"]:
            is_local_builtin = target == LOCAL_BUILTIN_LABEL
            confirmation = ""
            if is_local_builtin:
                st.warning(
                    "This changes the editable built-in database for this user and installation. "
                    "The shipped original is unchanged, and timestamped backups will be created."
                )
                confirmation = st.text_input(
                    "Type UPDATE BUILT-IN to confirm", key="confirm_local_builtin_update"
                )
            if is_local_builtin:
                button_label = "Confirm and update editable built-in copy"
            else:
                button_label = "Confirm and append to selected library"
            if st.button(
                button_label, type="primary", key="commit_database_update",
                disabled=is_local_builtin and confirmation != "UPDATE BUILT-IN",
            ):
                try:
                    paths = _target_paths(target, manager)
                    metadata = staged["metadata"]
                    updater = DatabaseUpdater(paths[0], paths[1], metadata_columns=metadata)
                    updater.stage(staged["rows"], new_definitions=staged["definitions"])
                    backups = updater.commit()
                    st.session_state.pop(validation_key, None)
                    st.success(
                        f"Updated {target} with {len(staged['rows'])} records. "
                        f"Backups: {', '.join(str(path) for path in backups)}"
                    )
                except Exception as exc:
                    st.error(f"Update was not committed: {exc}")
