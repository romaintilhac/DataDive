"""M3G database management controls for datasets already in the library."""

from importlib import resources
import hashlib
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from m3g import CompositionDatabase, DatabaseManager, DatabaseUpdater
from utils.dataset_registry import register_dataset
from utils.dataset_registry import ensure_dataset_registry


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
    if target == "Personal default database":
        return CompositionDatabase(
            manager.default_database_path(), manager.default_definitions_path()
        )
    return CompositionDatabase(target)


def _target_paths(target, manager):
    if target == LOCAL_BUILTIN_LABEL:
        paths = manager.database_paths(LOCAL_BUILTIN_NAME)
        if paths is None:
            raise FileNotFoundError("The editable local built-in copy does not exist.")
        return paths
    if target == "Personal default database":
        return manager.default_database_path(), manager.default_definitions_path()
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
    manager = DatabaseManager()
    st.caption(
        "Browse M3G references, add a reference dataset to your workspace, or manage the local libraries used by this installation."
    )

    bundled = None
    try:
        bundled = _bundled_database()
    except Exception as exc:
        st.error(f"Could not load the bundled M3G database: {exc}")

    default_exists = (
        manager.default_database_path().is_file()
        and manager.default_definitions_path().is_file()
    )
    all_saved_names = manager.list_databases()
    local_builtin_exists = LOCAL_BUILTIN_NAME in all_saved_names
    saved_names = [name for name in all_saved_names if name != LOCAL_BUILTIN_NAME]
    choices = [SHIPPED_BUILTIN_LABEL]
    if local_builtin_exists:
        choices.append(LOCAL_BUILTIN_LABEL)
    if default_exists:
        choices.append("Personal default database")
    choices.extend(saved_names)

    with st.expander("Browse and add M3G reference data", expanded=True):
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
                preview_col, action_col = st.columns([3, 1])
                with preview_col:
                    st.write(
                        f"**{len(selected_db):,} records** · "
                        f"**{len(selected_db.composition_columns)} composition variables** · "
                        f"types: {', '.join(selected_db.available_types()) or 'not specified'}"
                    )
                    st.dataframe(selected_db.df, use_container_width=True, hide_index=True)
                with action_col:
                    st.markdown("**Use in this session**")
                    st.caption("Adds a working dataset for this DataDive session. This does not save a reusable M3G library.")
                    suggested_name = {
                        SHIPPED_BUILTIN_LABEL: "M3G Built-in Reference",
                        LOCAL_BUILTIN_LABEL: "M3G Built-in (local)",
                        "Personal default database": "M3G Personal Default",
                    }.get(selected, selected)
                    dataset_name = st.text_input(
                        "Session dataset name",
                        value=suggested_name,
                        key=f"m3g_reference_dataset_name_{selected}",
                    )
                    if st.button("Add to session datasets", type="primary", key="load_m3g_database", use_container_width=True):
                        _use_database(selected_db, selected, dataset_name.strip())
                    st.download_button(
                        "Download selected database", selected_db.df.to_csv(index=False).encode("utf-8"),
                        file_name=f"{selected.replace(' ', '_').lower()}.csv",
                        mime="text/csv", key="download_m3g_database", use_container_width=True,
                    )
        except Exception as exc:
            st.error(f"Could not open database: {exc}")

    st.subheader("Manage M3G libraries")
    if bundled is not None:
        st.caption("The shipped original is read-only. These controls create local or personal copies; database updates are validated and backed up.")
        built_in_col, personal_col, default_col = st.columns(3)
        with built_in_col:
            with st.container(border=True):
                st.markdown("**Local copy of shipped references**")
                st.caption("A reserved, locally editable counterpart to the shipped M3G reference set. Use this if you want to maintain your own amended version of those references. It never changes the packaged original; updating this copy requires an extra confirmation.")
                if local_builtin_exists:
                    st.success("Local counterpart already exists. Select it in Browse to use it, or choose it as the update target below.")
                elif st.button("Create local M3G copy", type="primary", key="create_local_builtin", use_container_width=True):
                    try:
                        location = manager.add_database(LOCAL_BUILTIN_NAME, bundled)
                        st.success(f"Created the editable copy at {location}.")
                    except FileExistsError:
                        st.error("The local copy already exists. Refresh the page to use it.")
                    except Exception as exc:
                        st.error(f"Could not create editable copy: {exc}")
        with personal_col:
            with st.container(border=True):
                st.markdown("**Create a separate personal library**")
                st.caption("A separate, user-named M3G collection for another project or compilation. It persists between sessions and can be updated independently of the shipped references.")
                clone_name = st.text_input(
                    "New library name", value="M3G_Reference_Copy", key="m3g_clone_name",
                    label_visibility="collapsed", placeholder="New library name",
                )
                if st.button("Save personal M3G library", key="clone_bundled_database", use_container_width=True):
                    try:
                        location = manager.add_database(clone_name, bundled)
                        st.success(f"Created {clone_name} at {location}.")
                    except FileExistsError:
                        st.error("That name already exists. Choose a new name to preserve it.")
                    except Exception as exc:
                        st.error(f"Could not create personal library: {exc}")
        with default_col:
            with st.container(border=True):
                st.markdown("**Personal default database**")
                st.caption("Install the shipped reference as your default, or restore the previous default after an install.")
                if st.button("Install as personal default", key="install_bundled_default", use_container_width=True):
                    try:
                        manager.install(bundled)
                        st.success("Installed as your personal default. Any previous default was backed up.")
                    except Exception as exc:
                        st.error(f"Could not install the personal default: {exc}")
                default_backups = [
                    manager.default_database_path().with_suffix(".csv.bak"),
                    manager.default_definitions_path().with_suffix(".csv.bak"),
                ]
                if all(path.is_file() for path in default_backups):
                    if st.button("Restore previous default", key="restore_personal_default", use_container_width=True):
                        try:
                            manager.restore_backup()
                            st.success("Restored the previous personal default database and definitions.")
                        except Exception as exc:
                            st.error(f"Could not restore the personal default: {exc}")

    st.subheader("Add records to an M3G reference library")
    st.caption(
        "Choose any dataset already in the shared library, map its identifying and composition columns, validate it, "
        "then select the M3G destination and confirm the append. Existing records are preserved; duplicate records are rejected. "
        "Import files in Module 1 first."
    )
    dataset_library = ensure_dataset_registry()
    dataset_names = list(dataset_library)
    if not dataset_names:
        st.info("Import or search for a dataset in Modules 1 or 2 first. It will appear here as a possible M3G update source.")
        _show_saved_libraries(manager)
        return

    if st.session_state.get("composition_source_dataset") not in dataset_names:
        st.session_state["composition_source_dataset"] = dataset_names[0]
    source_dataset_name = st.selectbox(
        "Dataset to add to an M3G library", dataset_names,
        index=dataset_names.index(st.session_state["composition_source_dataset"]),
        key="composition_source_dataset",
    )
    source = dataset_library[source_dataset_name]["data"].copy()
    source_signature = hashlib.sha1((source_dataset_name + source.to_csv(index=False)).encode("utf-8")).hexdigest()

    try:
        file_token = source_signature[:12]
        st.markdown("#### 1. Map identifiers and metadata")
        st.write(f"Incoming reference preview · {len(source)} rows, {len(source.columns)} columns · {source_dataset_name}")
        st.dataframe(source.head(8), use_container_width=True, hide_index=True)
        columns = list(source.columns)
        if not columns:
            st.error("The selected dataset has no columns.")
            _show_saved_libraries(manager)
            return

        metadata_fields = list(bundled.metadata_columns) if bundled is not None else ["lithology", "source"]
        st.markdown("**Map incoming columns to the shipped M3G fields**")
        st.caption("Choose a source column for each field. Select None when a field is absent; name and reference are required, while an absent type defaults to bulk.")
        metadata_candidates = list(columns)

        def choose_source(field, options, guesses):
            guess = next((name for name in options if name.casefold() in {item.casefold() for item in guesses}), None)
            choices = ["None"] + options
            default_index = choices.index(guess) if guess else 0
            return st.selectbox(field, choices, index=default_index, key=f"m3g_field_map_{file_token}_{field}")

        name_source = choose_source(
            "Name", columns, ["name", "Sample", "sample", "Sample_ID", "SampleID"]
        )
        reference_guess = next((name for name in columns if name.casefold() in {"reference", "publication", "citation", "doi"}), None)
        reference_options = ["None"] + columns + ["Fixed value"]
        reference_source = st.selectbox(
            "Reference", reference_options,
            index=reference_options.index(reference_guess) if reference_guess else 0,
            key=f"m3g_field_map_{file_token}_reference",
        )
        if reference_source == "Fixed value":
            fixed_reference = st.text_input(
                "Reference to attach to these records",
                value=source_dataset_name,
                key=f"m3g_fixed_reference_{file_token}",
            )
            source = source.copy()
            source["__DataDive_reference_value"] = fixed_reference
            columns = list(source.columns)
            reference_source = "__DataDive_reference_value"
        type_choices = ["None", *columns, "Fixed value: bulk", "Fixed value: mineral", "Fixed value: melt", "Fixed value: fluid", "Fixed value: other"]
        guessed_type = next((col for col in columns if col.casefold() in {"type", "material", "material type"}), None)
        default_type = guessed_type if guessed_type else "Fixed value: bulk"
        type_choice = st.selectbox(
            "Material type (M3G field: type)", type_choices,
            index=type_choices.index(default_type), key=f"m3g_field_map_{file_token}_type",
        )

        metadata_mapping = {}
        for field in metadata_fields:
            selected = choose_source(field, metadata_candidates, [field])
            if selected != "None":
                metadata_mapping[field] = selected

        mapping = {}
        if name_source != "None":
            mapping["name"] = name_source
        if reference_source != "None":
            mapping["reference"] = reference_source

        fixed_types = {f"Fixed value: {kind}": kind for kind in ("bulk", "mineral", "melt", "fluid", "other")}
        fixed_type = fixed_types.get(type_choice)
        type_source = type_choice if type_choice in columns else None
        if type_source:
            mapping["type"] = type_source

        metadata_source_columns = list(metadata_mapping.values())
        metadata_cols = list(metadata_mapping)
        import_source = source.copy()
        chosen_sources = list(mapping.values()) + metadata_source_columns
        duplicate_sources = sorted({col for col in chosen_sources if chosen_sources.count(col) > 1})
        all_fields = {"name", "reference", "type", *metadata_fields}
        for field in all_fields:
            if field in import_source.columns and field not in chosen_sources:
                import_source = import_source.drop(columns=[field])
        rename_fields = {source_column: field for field, source_column in metadata_mapping.items()}
        import_source = import_source.rename(columns=rename_fields)
        if not type_source:
            import_source["__DataDive_material_type"] = fixed_type or "bulk"
            mapping["type"] = "__DataDive_material_type"

        st.markdown("**Keep additional columns as metadata**")
        extra_metadata_candidates = [
            c for c in import_source.columns
            if c not in chosen_sources and c not in {"name", "reference", "type", *metadata_fields}
        ]
        default_extra_metadata = [
            c for c in extra_metadata_candidates
            if not pd.api.types.is_numeric_dtype(import_source[c])
        ]
        extra_metadata = st.multiselect(
            "Additional columns to preserve as metadata",
            extra_metadata_candidates,
            default=default_extra_metadata,
            help="These columns are kept with each record but are not interpreted as geochemical measurements.",
        )
        metadata_cols = list(dict.fromkeys(metadata_cols + extra_metadata))

        st.markdown("#### 2. Check and map composition data")
        reserved_fields = {"name", "reference", "type", *metadata_fields, "__DataDive_material_type"}
        data_candidates = [
            c for c in import_source.columns
            if c not in reserved_fields and c not in chosen_sources and c not in extra_metadata
        ]
        numeric_defaults = [c for c in data_candidates if pd.api.types.is_numeric_dtype(import_source[c])]
        variable_columns = st.multiselect(
            "Incoming measurement columns",
            data_candidates,
            default=numeric_defaults or data_candidates,
            help="Choose the incoming measurement columns. Next, map each one to a shipped M3G variable or keep its incoming name as a new variable.",
        )
        variable_mapping = {}
        builtin_variables = list(bundled.composition_columns) if bundled is not None else []
        if variable_columns:
            st.markdown("**Incoming column → M3G variable**")
            def normalized_variable(value):
                return "".join(character.casefold() for character in str(value) if character.isalnum())

            for incoming_variable in variable_columns:
                normalized_incoming = normalized_variable(incoming_variable)
                matching_builtin = next(
                    (name for name in builtin_variables if normalized_variable(name) == normalized_incoming),
                    None,
                )
                keep_label = f"Keep incoming name: {incoming_variable}"
                # Keep the built-in choice even when it matches the incoming
                # header; it is a distinct, useful choice from retaining the
                # original header verbatim.
                variable_options = [keep_label] + builtin_variables
                default_variable = matching_builtin or keep_label
                map_col, target_col = st.columns([1, 2])
                with map_col:
                    st.markdown(f"**Incoming**  \n`{incoming_variable}`")
                with target_col:
                    selected_variable = st.selectbox(
                        "M3G variable",
                        variable_options,
                        index=variable_options.index(default_variable),
                        key=f"m3g_variable_map_{file_token}_{incoming_variable}",
                        label_visibility="collapsed",
                    )
                variable_mapping[incoming_variable] = (
                    incoming_variable if selected_variable == keep_label else selected_variable
                )

        if variable_columns:
            st.caption("Review the measurement values below. You can edit cells before validation; values in selected variable columns must be numeric.")
            edited_values = st.data_editor(
                import_source[variable_columns],
                use_container_width=True,
                hide_index=True,
                num_rows="fixed",
                key="composition_data_editor_" + hashlib.sha1(
                    json.dumps({"file": file_token, "metadata": metadata_cols, "variables": variable_columns}, sort_keys=True).encode("utf-8")
                ).hexdigest()[:12],
            )
            import_source = import_source.copy()
            for variable in variable_columns:
                import_source[variable] = edited_values[variable]
            duplicate_targets = sorted({
                target for target in variable_mapping.values()
                if list(variable_mapping.values()).count(target) > 1
            })
            import_source = import_source.rename(columns=variable_mapping)
            composition_columns = list(variable_mapping.values())
        else:
            st.warning("Select at least one geochemical variable to continue.")
            duplicate_targets = []
            composition_columns = []

        import_signature = hashlib.sha256(
            (source_signature
             + import_source.to_csv(index=False)
             + json.dumps({"mapping": mapping, "metadata_mapping": metadata_mapping, "extra_metadata": extra_metadata, "variables": variable_mapping}, sort_keys=True)).encode("utf-8")
        ).hexdigest()
        mapping_valid = name_source != "None" and reference_source != "None" and not duplicate_sources and not duplicate_targets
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
                st.caption(
                    "This is the database-maintenance action: choose the library, preview the proposed append, "
                    "then confirm it. New records are appended; matching existing records are rejected as duplicates "
                    "and are not edited in place."
                )
                _render_update_controls(
                    manager, saved_names, default_exists, local_builtin_exists, import_signature
                )

                st.markdown("#### 3. Other ways to use these valid records")
                save_col, use_col = st.columns(2)
                with save_col:
                    with st.container(border=True):
                        st.markdown("**Save as a new personal M3G library**")
                        new_name = st.text_input(
                            "New library name", value="My_Reference_Data", key="composition_library_name"
                        )
                        if st.button("Save as new M3G library", type="primary", key="save_composition_library", use_container_width=True):
                            try:
                                imported_db = _staged_import_database()
                                location = manager.add_database(new_name, imported_db)
                                st.success(f"Saved {len(imported_db)} records to {location}.")
                            except FileExistsError:
                                st.error("That name already exists. Choose another name or use the update action below.")
                            except Exception as exc:
                                st.error(f"Could not save library: {exc}")
                with use_col:
                    with st.container(border=True):
                        st.markdown("**Add these records to DataDive**")
                        st.caption("Adds the imported compositions as a named dataset. Choose its analysis or comparison role in the dataset library below.")
                        if st.button("Add as analysis/comparison dataset", type="primary", key="send_compositions_to_analysis", use_container_width=True):
                            analysis_df = imported_df.rename(columns={"name": "Sample"}).copy()
                            imported_metadata = [
                                "Sample" if column == "name" else column
                                for column in st.session_state.composition_import_metadata
                            ]
                            dataset_name = register_dataset(
                                analysis_df,
                                "M3G imported compositions",
                                metadata_columns=imported_metadata + ["Sample"],
                            )
                            st.success(f"Added records as dataset **{dataset_name}**.")

    except Exception as exc:
        st.error(f"Could not read or validate the selected dataset: {exc}")

    _show_saved_libraries(manager)


def _staged_import_database():
    metadata = st.session_state.composition_import_metadata
    definitions = st.session_state.composition_import_definitions
    definitions = definitions.loc[~definitions["variable"].isin(metadata)]
    return CompositionDatabase(
        st.session_state.composition_import_df,
        variable_definitions=definitions,
        metadata_columns=metadata,
    )


def _render_update_controls(manager, saved_names, default_exists, local_builtin_exists, import_signature):
    targets = list(saved_names)
    if default_exists:
        targets.insert(0, "Personal default database")
    if local_builtin_exists:
        targets.insert(0, LOCAL_BUILTIN_LABEL)
    if not targets:
        st.info("Create an editable local built-in copy, a named library, or a personal default before updating a database.")
        return

    st.caption("Select the destination, review the validation report, then confirm the append. Existing records are preserved and backups are made before writing.")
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


def _show_saved_libraries(manager):
    saved = [name for name in manager.list_databases() if name != LOCAL_BUILTIN_NAME]
    if saved:
        st.divider()
        st.subheader("Add an existing personal library")
        library_col, action_col = st.columns([3, 1])
        with library_col:
            selected = st.selectbox("Saved M3G library", saved, key="saved_composition_library")
        with action_col:
            st.markdown(" ")
            if st.button("Add as dataset", key="load_saved_composition_library", use_container_width=True):
                try:
                    _use_database(CompositionDatabase(selected), selected)
                except Exception as exc:
                    st.error(f"Could not open library: {exc}")
