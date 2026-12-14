"""M3G-powered, citation-aware composition library."""

import pandas as pd
import streamlit as st

from m3g import CompositionDatabase, DatabaseManager

st.set_page_config(page_title="Composition Library", page_icon="🧪", layout="wide")
if "main_data" not in st.session_state:
    st.session_state.main_data = None
if "processed_data" not in st.session_state:
    st.session_state.processed_data = None
st.title("🧪 Composition Library")
st.caption("A shared DataDive and M3G workspace for reference compositions and your own data.")
st.markdown(
    "Each record keeps its material type, name, reference, geochemical variables, "
    "and any extra metadata together. Imports are validated before they enter the library."
)

manager = DatabaseManager()

try:
    bundled = CompositionDatabase()
    st.subheader("Bundled reference compositions")
    st.dataframe(bundled.df, use_container_width=True, hide_index=True)
    st.caption(
        f"{len(bundled.df)} records · {len(bundled.composition_columns)} composition variables · "
        "source/reference fields are retained with each record"
    )
    if st.button("Use bundled compositions in DataDive analysis", key="use_bundled_compositions"):
        analysis_df = bundled.df.rename(columns={"name": "Sample"}).copy()
        st.session_state.main_data = analysis_df
        st.session_state.processed_data = None
        st.success(f"Loaded {len(analysis_df)} reference records into DataDive analysis.")
except Exception as exc:
    st.error(f"Could not load the bundled composition data: {exc}")

st.divider()
st.subheader("Import a CSV composition table")
uploaded = st.file_uploader("Choose a CSV file", type=["csv"], key="composition_csv")

if uploaded is not None:
    try:
        source = pd.read_csv(uploaded)
        st.write(f"Preview · {len(source)} rows, {len(source.columns)} columns")
        st.dataframe(source.head(8), use_container_width=True, hide_index=True)

        columns = list(source.columns)

        def candidate(options):
            return next((columns.index(c) for c in options if c in columns), 0)

        col1, col2, col3 = st.columns(3)
        with col1:
            name_col = st.selectbox("Sample/composition name", columns, index=candidate(["name", "Name", "Sample", "sample", "Sample_ID"]))
        with col2:
            ref_col = st.selectbox("Reference or source citation", columns, index=candidate(["reference", "Reference", "Publication", "Citation", "source", "Source"]))
        with col3:
            type_options = ["Use a column", "bulk", "mineral", "melt", "fluid", "other"]
            type_choice = st.selectbox("Material type", type_options)

        if type_choice == "Use a column":
            type_col = st.selectbox("Type column", columns, index=candidate(["type", "Type", "Material", "material"]))
        else:
            type_col = None

        metadata_candidates = [c for c in columns if c not in {name_col, ref_col, type_col}]
        metadata_cols = st.multiselect(
            "Metadata columns to preserve (e.g. lithology, locality, database ID)",
            metadata_candidates,
            default=[c for c in metadata_candidates if c.lower() in {"lithology", "locality", "database", "sample_id"}],
        )
        variable_candidates = [c for c in columns if c not in {name_col, ref_col, type_col} and c not in metadata_cols]

        if st.button("Validate import", type="primary", key="validate_composition_import"):
            try:
                mapping = {"name": name_col, "reference": ref_col}
                if type_col:
                    mapping["type"] = type_col
                    import_source = source
                else:
                    import_source = source.copy()
                    import_source["__DataDive_material_type"] = type_choice
                    mapping["type"] = "__DataDive_material_type"
                imported_db = CompositionDatabase.from_csv(
                    import_source,
                    mapping=mapping,
                    metadata_columns=metadata_cols,
                    variable_columns=variable_candidates,
                )
                report = imported_db.import_report
                st.session_state.composition_import_df = imported_db.df
                st.session_state.composition_import_definitions = imported_db.variable_definitions
                st.session_state.composition_import_metadata = imported_db.metadata_columns
                st.session_state.composition_import_report = report.to_dict()
            except Exception as exc:
                st.error(f"Import could not be validated: {exc}")

        if "composition_import_report" in st.session_state:
            report = st.session_state.composition_import_report
            if report["is_valid"]:
                st.success("Import is valid. Review the normalized records below.")
            else:
                st.error("Import has validation errors; it has not been saved.")
            for warning in report["warnings"]:
                st.warning(warning)
            for error in report["errors"]:
                st.error(error)
            st.json(report["summary"])
            st.dataframe(st.session_state.composition_import_df, use_container_width=True, hide_index=True)

            if report["is_valid"]:
                library_name = st.text_input("Save as named library", value="My_Reference_Data", key="composition_library_name")
                if st.button("Save validated library", key="save_composition_library"):
                    try:
                        from m3g import CompositionDatabase

                        ready = CompositionDatabase(
                            st.session_state.composition_import_df,
                            variable_definitions=st.session_state.composition_import_definitions.loc[
                                ~st.session_state.composition_import_definitions["variable"].isin(
                                    st.session_state.composition_import_metadata
                                )
                            ],
                            metadata_columns=st.session_state.composition_import_metadata,
                        )
                        location = manager.add_database(library_name, ready)
                        st.success(f"Saved to {location}")
                    except FileExistsError:
                        st.error("A library with that name already exists. Choose a new name to preserve existing data.")
                    except Exception as exc:
                        st.error(f"Could not save library: {exc}")

                if st.button("Use these records in DataDive analysis", key="send_compositions_to_analysis"):
                    analysis_df = st.session_state.composition_import_df.copy()
                    analysis_df = analysis_df.rename(columns={"name": "Sample"})
                    st.session_state.main_data = analysis_df
                    st.session_state.processed_data = None
                    st.success("Records are now loaded. Open Visualizations or Statistical Analysis to explore them.")
    except Exception as exc:
        st.error(f"Could not read the CSV: {exc}")

saved = manager.list_databases()
if saved:
    st.divider()
    st.subheader("Saved personal libraries")
    st.write(", ".join(saved))
    selected = st.selectbox("Open a saved library", saved, key="saved_composition_library")
    if st.button("Load saved library into analysis"):
        try:
            db = CompositionDatabase(selected)
            analysis_df = db.df.rename(columns={"name": "Sample"})
            st.session_state.main_data = analysis_df
            st.session_state.processed_data = None
            st.success(f"Loaded {len(analysis_df)} records into DataDive analysis.")
        except Exception as exc:
            st.error(f"Could not open library: {exc}")
