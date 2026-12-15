import streamlit as st
from utils.navigation import render_page_intro, render_sidebar_navigation

render_sidebar_navigation()
import pandas as pd
import hashlib
from utils.data_processing import DataProcessor
from utils.multi_file_loader import MultiFileLoader
from utils.dataset_library_ui import render_dataset_library
from utils.dataset_import_ui import prepare_imported_dataframe, render_raw_dataset_save


if "main_data" not in st.session_state:
    st.session_state.main_data = None
if "processed_data" not in st.session_state:
    st.session_state.processed_data = None

st.title("1. File upload")

# Initialize processors
if 'data_processor' not in st.session_state:
    st.session_state.data_processor = DataProcessor()

if 'multi_file_loader' not in st.session_state:
    st.session_state.multi_file_loader = MultiFileLoader()

data_processor = st.session_state.data_processor
multi_file_loader = st.session_state.multi_file_loader
# Single local-file uploader. Multiple files can be combined into one named dataset.
render_page_intro("Upload one file or a batch of files and save it as a named raw dataset. Use Module 4 to create a separately named mapped copy.")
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
    import_signature = hashlib.sha256(
        (uploaded_file.name + str(uploaded_file.size)
         + hashlib.sha256(uploaded_file.getvalue()).hexdigest()).encode("utf-8")
    ).hexdigest()
    pending = st.session_state.get("pending_dataset_import", {})
    if (pending.get("signature") != import_signature
            and st.session_state.get("last_saved_dataset_import_signature") != import_signature):
        with st.spinner(f"Loading {uploaded_file.name}..."):
            df = data_processor.load_file(uploaded_file, file_type)
            if df is not None:
                raw_df = df.copy()
                st.session_state.pending_dataset_import = {
                    "data": prepare_imported_dataframe(df),
                    "raw_data": raw_df,
                    "name": uploaded_file.name.rsplit(".", 1)[0],
                    "raw_name": uploaded_file.name.rsplit(".", 1)[0],
                    "source": uploaded_file.name,
                    "signature": import_signature,
                }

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

                        raw_combined_df = combined_df.copy()
                        combined_df = prepare_imported_dataframe(combined_df)
                        batch_signature = hashlib.sha256(
                            ("|".join(files_dict)
                             + combined_df.to_csv(index=False)).encode("utf-8")
                        ).hexdigest()
                        st.session_state.pending_dataset_import = {
                            "data": combined_df,
                            "raw_data": raw_combined_df,
                            "name": "Combined dataset",
                            "raw_name": "Combined dataset",
                            "source": ", ".join(files_dict),
                            "signature": batch_signature,
                        }
                        st.session_state.combined_data = combined_df
                        st.session_state.multi_file_summary = multi_file_loader.get_merge_summary()

                        st.success(f"✅ Combined {len(combined_df)} rows. Save the raw version, then map it in stage 3.")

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


render_raw_dataset_save()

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




from utils.dataset_library_ui import render_dataset_library
render_dataset_library()
