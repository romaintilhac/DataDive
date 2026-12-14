import streamlit as st
import pandas as pd
import numpy as np
from io import StringIO
import plotly.express as px
from utils.data_processing import DataProcessor
from utils.multi_file_loader import MultiFileLoader
from utils.global_database import GlobalDatabase
from utils.georoc_connector import DEFAULT_GEOROC_API, GeoRocAPIError, fetch_measurements, search_samples
from utils.dataset_registry import ensure_dataset_registry, register_dataset
from utils.dataset_library_ui import render_dataset_library

st.set_page_config(page_title="1. Data upload and online databases", page_icon="📁", layout="wide")

if "main_data" not in st.session_state:
    st.session_state.main_data = None
if "processed_data" not in st.session_state:
    st.session_state.processed_data = None

st.title("1. Data upload and online databases")

# Initialize processors
if 'data_processor' not in st.session_state:
    st.session_state.data_processor = DataProcessor()

if 'multi_file_loader' not in st.session_state:
    st.session_state.multi_file_loader = MultiFileLoader()

if 'global_database' not in st.session_state:
    st.session_state.global_database = GlobalDatabase()

data_processor = st.session_state.data_processor
multi_file_loader = st.session_state.multi_file_loader
global_database = st.session_state.global_database
dataset_library = ensure_dataset_registry()

online_sources = {
    "PetDB / EarthChem": ("https://earthchem.org/petdb", "Search PetDB 2.0 and export records from its portal. Keep record-level citations included in the export."),
    "EarthChem Library": ("https://portal.earthchem.org/", "Search and download published EarthChem datasets; preserve the dataset DOI and citation metadata."),
    "GEOROC": ("https://georoc.eu/", "Search and export through the GEOROC portal. DIGIS GEOROC 2.0 API access requires a personal key issued by the GEOROC team."),
    "GeoReM": ("https://georem.earth/", "Use the GeoReM web database. Its standalone public API is still under development; preserve reference material IDs and citations."),
}

def prepare_imported_dataframe(df):
    """Normalize common long geochemistry exports to a sample-by-variable table."""
    lower_to_original = {str(c).strip().lower(): c for c in df.columns}
    sample_col = next((lower_to_original[k] for k in ("samplename", "sample_name", "sample", "sampleid", "sample_id") if k in lower_to_original), None)
    variable_col = next((lower_to_original[k] for k in ("itemname", "variable", "analyte", "parameter", "element") if k in lower_to_original), None)
    value_col = next((lower_to_original[k] for k in ("value", "result", "concentration", "measurement") if k in lower_to_original), None)
    if sample_col and variable_col and value_col:
        metadata_cols = [c for c in df.columns if c not in (variable_col, value_col)]
        df = df.copy()
        df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
        df = df.pivot_table(index=metadata_cols, columns=variable_col, values=value_col, aggfunc="first").reset_index()
        df.columns.name = None
    if sample_col and sample_col in df.columns and sample_col != "Sample":
        df = df.rename(columns={sample_col: "Sample"})
    return df

# Single local-file uploader. Multiple files can be combined into one named dataset.
st.header("A. Upload files")
st.caption("Upload one file or a batch of files. Each import is saved as a named dataset; it no longer replaces another dataset automatically.")
upload_dataset_name = st.text_input("Dataset name", value="My dataset", key="upload_dataset_name")
st.caption("To import an online export, give the dataset a descriptive name (for example, ‘GEOROC — Iceland samples’) and upload it here.")
uploaded_files = st.file_uploader(
    "Choose CSV or Excel files",
    accept_multiple_files=True,
    type=['csv', 'xlsx', 'xls'],
    help="Upload one file, or several files to combine by sample name.",
    key="data_files",
)

if uploaded_files and len(uploaded_files) == 1:
    uploaded_file = uploaded_files[0]
    file_type = uploaded_file.name.split('.')[-1].lower()
    import_signature = (uploaded_file.name, uploaded_file.size, upload_dataset_name)
    if st.session_state.get("last_single_upload_signature") != import_signature:
        with st.spinner(f"Loading {uploaded_file.name}..."):
            df = data_processor.load_file(uploaded_file, file_type)
            if df is not None:
                df = prepare_imported_dataframe(df)
                name = register_dataset(df, upload_dataset_name, uploaded_file.name)
                st.session_state.last_single_upload_signature = import_signature
                st.success(f"Saved {uploaded_file.name} as dataset **{name}** ({len(df)} samples).")

if uploaded_files and len(uploaded_files) > 1:
    st.success(f"✅ {len(uploaded_files)} file(s) uploaded successfully!")

    # Load all files
    files_dict = {}
    file_info = []

    for uploaded_file in uploaded_files:
        file_type = uploaded_file.name.split('.')[-1].lower()

        with st.spinner(f"Loading {uploaded_file.name}..."):
            try:
                df = multi_file_loader.load_file(uploaded_file, file_type, file_label=uploaded_file.name)
                files_dict[uploaded_file.name] = df
                file_info.append({
                    'filename': uploaded_file.name,
                    'type': file_type,
                    'rows': len(df),
                    'columns': len(df.columns),
                    'sample_column': 'Sample' if 'Sample' in df.columns else 'Unknown'
                })
            except Exception as e:
                st.error(f"Error loading {uploaded_file.name}: {str(e)}")

    # Display file information
    if file_info:
        st.subheader("📋 Loaded Files")
        info_df = pd.DataFrame(file_info)
        st.dataframe(info_df, use_container_width=True)

    # File combination settings
    if len(files_dict) > 1:
        st.subheader("🔧 Combination Settings")

        col1, col2 = st.columns(2)

        with col1:
            # Sample column selection
            sample_column = st.selectbox(
                "Sample matching column:",
                options=['Sample', 'sample', 'SAMPLE', 'Sample_ID', 'SampleID'],
                help="Column name used for matching samples across files"
            )

            # Catalogue file selection
            catalogue_options = ['Auto-detect'] + list(files_dict.keys())
            catalogue_file = st.selectbox(
                "Catalogue file:",
                options=catalogue_options,
                help="File containing sample metadata (auto-detected if not specified)"
            )

            if catalogue_file == 'Auto-detect':
                catalogue_file = None

        with col2:
            # Conflict resolution
            conflict_resolution = st.selectbox(
                "Conflict resolution:",
                options=['keep_first', 'keep_last', 'average'],
                help="How to handle conflicting values in overlapping columns"
            )

            # Priority order
            priority_order = st.multiselect(
                "File priority order:",
                options=list(files_dict.keys()),
                default=list(files_dict.keys()),
                help="Priority order for conflict resolution"
            )

        # Combine files button
        if st.button("🔄 Combine Files", type="primary"):
            try:
                with st.spinner("Combining files..."):
                    # Validate sample consistency
                    validation_results = multi_file_loader.validate_sample_consistency(sample_column)

                    if 'error' not in validation_results:
                        # Combine files
                        combined_df = multi_file_loader.combine_files_by_sample(
                            files_dict,
                            sample_column=sample_column,
                            catalogue_file=catalogue_file,
                            priority_order=priority_order
                        )

                        # Resolve conflicts
                        if conflict_resolution != 'keep_first':
                            combined_df = multi_file_loader.resolve_conflicts(
                                combined_df,
                                conflict_resolution=conflict_resolution,
                                priority_files=priority_order
                            )

                        # Save the combined batch as one named dataset.
                        combined_df = prepare_imported_dataframe(combined_df)
                        dataset_name = register_dataset(
                            combined_df, upload_dataset_name, ", ".join(files_dict)
                        )
                        st.session_state.combined_data = combined_df
                        st.session_state.multi_file_summary = multi_file_loader.get_merge_summary()

                        st.success(f"✅ Combined files saved as **{dataset_name}**: {len(combined_df)} samples, {len(combined_df.columns)} columns")

                    else:
                        st.error(f"Validation error: {validation_results['error']}")

            except Exception as e:
                st.error(f"Error combining files: {str(e)}")

        # Display validation results
        if st.button("🔍 Validate Sample Consistency"):
            validation_results = multi_file_loader.validate_sample_consistency(sample_column)

            if 'error' not in validation_results:
                st.subheader("📊 Sample Validation Results")

                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Total Files", validation_results['total_files'])
                with col2:
                    st.metric("Common Samples", validation_results['common_samples'])
                with col3:
                    st.metric("Unique Samples", validation_results['unique_samples'])

                # File statistics
                st.subheader("📈 File Statistics")
                file_stats_df = pd.DataFrame(validation_results['file_stats']).T
                st.dataframe(file_stats_df, use_container_width=True)

                # Overlap matrix
                if 'overlap_matrix' in validation_results:
                    st.subheader("🔗 Sample Overlap Matrix")
                    overlap_df = pd.DataFrame(validation_results['overlap_matrix'])
                    st.dataframe(overlap_df, use_container_width=True)

            else:
                st.error(validation_results['error'])


# Online source access and import. The source portals remain authoritative for
# query construction and licensing; files downloaded from them are brought into
# the same analysis workspace with source provenance attached.
st.header("B. Online geochemistry databases")
st.caption("Search a database below, then import records into the analysis workspace. Portal exports use the single dataset uploader at the top of this page; GEOROC also has a direct API search here. Imports do not silently modify the M3G reference library.")

source_columns = st.columns(4)
for (source_name, (source_url, source_help)), source_column in zip(online_sources.items(), source_columns):
    with source_column:
        st.markdown(f"**{source_name}**")
        st.caption(source_help)
        st.link_button(f"Open {source_name}", source_url, use_container_width=True)

if st.checkbox("Show GEOROC 2.0 API search", value=True, key="show_georoc_api_search"):
    st.subheader("Search GEOROC 2.0 API")
    st.caption("Your access key is sent to the DIGIS API in the required request header and is kept only in this Streamlit session. The default endpoint is GEOROC’s documented testing environment.")
    st.markdown("Request a personal key from [DIGIS-Info](mailto:digis-info@uni-goettingen.de). The GEOROC team describes this API as a testing service, so availability may vary.")
    georoc_key = st.text_input("DIGIS GEOROC access key", type="password", key="georoc_access_key")
    api_url = st.text_input("GEOROC API base URL", value=DEFAULT_GEOROC_API, key="georoc_api_base_url")
    with st.form("georoc_search_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            georoc_doi = st.text_input("Publication DOI", help="Optional; e.g. 10.1029/JB094i08p10525")
            georoc_setting = st.text_input("Tectonic setting")
            georoc_rocktype = st.text_input("Rock type")
        with c2:
            georoc_location = st.text_input("Location")
            georoc_element = st.text_input("Element")
            georoc_mineral = st.text_input("Mineral")
        with c3:
            georoc_limit = st.number_input("Maximum sample matches", min_value=1, max_value=500, value=50, step=1)
            georoc_offset = st.number_input("Offset", min_value=0, value=0, step=1)
        run_georoc_search = st.form_submit_button("Search GEOROC", type="primary")

    if run_georoc_search:
        filters = {
            "limit": int(georoc_limit), "offset": int(georoc_offset), "doi": georoc_doi,
            "setting": georoc_setting, "rocktype": georoc_rocktype, "location1": georoc_location,
            "element": georoc_element, "mineral": georoc_mineral,
        }
        try:
            with st.spinner("Searching GEOROC sample records..."):
                result = search_samples(georoc_key, filters, api_url)
            samples = result.get("data", [])
            if not isinstance(samples, list):
                raise GeoRocAPIError("GEOROC returned an unexpected sample list. Check the API version and endpoint.")
            st.session_state.georoc_search_results = samples
            st.session_state.georoc_search_api_url = api_url
            st.session_state.georoc_search_error = None
            if samples:
                st.success(f"Found {len(samples):,} sample matches (API reports {result.get('numItems', 'an unspecified number')}).")
            else:
                st.info("No matching samples were returned. Try broadening the filters.")
        except GeoRocAPIError as exc:
            st.session_state.georoc_search_error = str(exc)
            st.session_state.georoc_search_results = []

    if st.session_state.get("georoc_search_error"):
        st.error(st.session_state.georoc_search_error)

    georoc_samples = st.session_state.get("georoc_search_results", [])
    if georoc_samples:
        sample_table = pd.DataFrame(georoc_samples)
        st.dataframe(sample_table, use_container_width=True, hide_index=True)
        sample_id_col = next((name for name in ("sampleID", "sampleId", "sampleNum", "sample_id") if name in sample_table.columns), None)
        if sample_id_col:
            sample_ids = sample_table[sample_id_col].dropna().tolist()
            selected_georoc_ids = st.multiselect(
                "Choose samples to retrieve full measurements",
                options=sample_ids,
                default=sample_ids[:min(10, len(sample_ids))],
                format_func=lambda value: f"{value} — {sample_table.loc[sample_table[sample_id_col] == value, 'sampleName'].iloc[0]}" if "sampleName" in sample_table.columns and (sample_table[sample_id_col] == value).any() else str(value),
                key="georoc_selected_sample_ids",
            )
            if st.button("Fetch full measurements", key="fetch_georoc_measurements", disabled=not selected_georoc_ids):
                try:
                    with st.spinner(f"Fetching GEOROC measurements for {len(selected_georoc_ids)} samples..."):
                        measurements = fetch_measurements(georoc_key, selected_georoc_ids, st.session_state.georoc_search_api_url)
                    if measurements.empty:
                        st.warning("No measurement rows were returned for those sample IDs.")
                    else:
                        measurements["Database_Source"] = "GEOROC"
                        measurements["Source_File"] = "GEOROC 2.0 API"
                        st.session_state.georoc_api_data = measurements
                except GeoRocAPIError as exc:
                    st.error(str(exc))

    georoc_data = st.session_state.get("georoc_api_data")
    if isinstance(georoc_data, pd.DataFrame) and not georoc_data.empty:
        st.write(f"**Retrieved measurements:** {len(georoc_data):,} samples × {len(georoc_data.columns):,} fields")
        st.dataframe(georoc_data.head(12), use_container_width=True, hide_index=True)
        st.download_button("Download GEOROC results as CSV", georoc_data.to_csv(index=False).encode("utf-8"), "georoc_export.csv", "text/csv", key="download_georoc_results")
        if st.button("Save GEOROC results as a named dataset", type="primary", key="import_georoc_api_results"):
            dataset_name = register_dataset(georoc_data, "GEOROC API results", "GEOROC 2.0 API")
            st.success(f"Imported {len(georoc_data):,} GEOROC samples as dataset **{dataset_name}**. Assign its analysis or comparison role in the preview below.")
            st.rerun()

# Bundled teaching data are shown separately from imported online database records.
if st.session_state.main_data is not None:
    st.header("Teaching example comparison")
    st.info("Compare against bundled teaching examples. These small synthetic tables are separate from the M3G reference database managed above.")

    current_data = st.session_state.main_data

    col1, col2 = st.columns([1, 1])

    with col1:
        st.write("**Synthetic teaching examples:**")
        st.caption("Use the M3G Reference Database Manager above for the shipped original database and persistent personal libraries.")

        # List available databases
        databases = global_database.list_databases()

        for db_name in databases:
            db_info = global_database.get_database_info(db_name)
            with st.expander(f"📊 {db_name}"):
                st.write(f"**Samples:** {db_info['samples']}")
                st.write(f"**Elements:** {len(db_info['elements'])}")
                st.write(f"**Lithologies:** {', '.join(db_info['lithologies'][:3])}..." if len(db_info['lithologies']) > 3 else f"**Lithologies:** {', '.join(db_info['lithologies'])}")

                # Show preview
                if st.button(f"Preview {db_name}", key=f"preview_combo_{db_name}"):
                    preview_df = global_database.get_database(db_name).head()
                    st.dataframe(preview_df, use_container_width=True)

    with col2:
        st.write("**Your Current Data:**")
        st.write(f"📊 **Samples:** {len(current_data)}")
        st.write(f"📊 **Columns:** {len(current_data.columns)}")

        # Database comparison
        selected_database = st.selectbox(
            "Select database for comparison:",
            options=databases,
            help="Choose which reference database to compare your data against",
            key="combo_db_select"
        )

        # Element selection for comparison
        common_elements = []
        if selected_database:
            ref_db = global_database.get_database(selected_database)
            if ref_db is not None:
                user_elements = set(current_data.columns)
                ref_elements = set(ref_db.columns)
                common_elements = list(user_elements.intersection(ref_elements))
                common_elements = [col for col in common_elements
                                 if col not in ['Sample', 'Lithology', 'Tectonic_Setting', 'Database']]

        if common_elements:
            st.write(f"**Common Elements:** {len(common_elements)}")
            selected_elements = st.multiselect(
                "Select elements to compare:",
                options=common_elements,
                default=common_elements[:10] if len(common_elements) > 10 else common_elements,
                help="Choose which elements to include in the comparison",
                key="combo_elements"
            )
        else:
            st.warning("No common elements found with selected database")
            selected_elements = []

        if st.button("🔍 Compare with Database", type="primary", key="combo_compare"):
            if selected_elements:
                try:
                    with st.spinner("Comparing with database..."):
                        comparison_results = global_database.compare_with_database(
                            current_data, selected_database, selected_elements
                        )

                        if 'error' not in comparison_results:
                            st.session_state.comparison_results = comparison_results
                            st.success("✅ Comparison completed!")

                        else:
                            st.error(comparison_results['error'])

                except Exception as e:
                    st.error(f"Error during comparison: {str(e)}")
            else:
                st.error("Please select at least one element for comparison")

    # Display comparison results if available
    if 'comparison_results' in st.session_state:
        comparison_results = st.session_state.comparison_results

        st.subheader("📊 Comparison Results")

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Your Samples", comparison_results['user_samples'])
        with col2:
            st.metric("Reference Samples", comparison_results['reference_samples'])
        with col3:
            st.metric("Compared Elements", len(comparison_results['comparison_elements']))

        # Similarity metrics
        similarity_data = []
        for element, metrics in comparison_results['similarity_metrics'].items():
            similarity_data.append({
                'Element': element,
                'Similarity Score': f"{metrics['similarity_score']:.1f}%",
                'Relative Difference': f"{metrics['relative_difference_percent']:.1f}%",
                'Range Overlap': f"{metrics['range_overlap_percent']:.1f}%"
            })

        if similarity_data:
            st.subheader("📈 Element Similarity Analysis")
            similarity_df = pd.DataFrame(similarity_data)
            st.dataframe(similarity_df, use_container_width=True)

            # Show best and worst matches
            similarity_scores = [float(row['Similarity Score'].replace('%', '')) for row in similarity_data]
            if similarity_scores:
                best_match_idx = similarity_scores.index(max(similarity_scores))
                worst_match_idx = similarity_scores.index(min(similarity_scores))

                col1, col2 = st.columns(2)
                with col1:
                    st.success(f"🎯 **Best Match:** {similarity_data[best_match_idx]['Element']} ({similarity_data[best_match_idx]['Similarity Score']})")
                with col2:
                    st.warning(f"⚠️ **Most Different:** {similarity_data[worst_match_idx]['Element']} ({similarity_data[worst_match_idx]['Similarity Score']})")


# Display combined data summary if available
if 'multi_file_summary' in st.session_state:
    st.header("📋 File Combination Summary")

    summary = st.session_state.multi_file_summary

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Files Combined", summary['files_loaded'])
    with col2:
        if summary['combined_shape']:
            st.metric("Final Samples", summary['combined_shape'][0])
    with col3:
        if summary['combined_shape']:
            st.metric("Final Columns", summary['combined_shape'][1])

    # Merge log
    if summary['merge_log']:
        with st.expander("🔍 Detailed Merge Log"):
            for log_entry in summary['merge_log']:
                st.write(f"• {log_entry}")

# Display current data status
if st.session_state.main_data is not None:
    st.header("📊 Current Data Status")

    df = st.session_state.main_data

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Samples", len(df))
    with col2:
        st.metric("Total Columns", len(df.columns))
    with col3:
        if 'Sample' in df.columns:
            st.metric("Unique Samples", df['Sample'].nunique())
    with col4:
        if 'Lithology' in df.columns:
            st.metric("Lithologies", df['Lithology'].nunique())

render_dataset_library()

st.caption("Next: manage the M3G reference database or query your datasets.")
nav_col, query_col = st.columns(2)
with nav_col:
    if st.button("Open Step 2: M3G database handling", key="continue_to_m3g_handling"):
        st.switch_page("pages/2_M3G_Database_Handling.py")
with query_col:
    if st.button("Open Step 3: Dataset query", key="continue_to_dataset_query"):
        st.switch_page("pages/3_Dataset_Query.py")
