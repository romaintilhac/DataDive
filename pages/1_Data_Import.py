import streamlit as st
from utils.navigation import render_page_intro, render_sidebar_navigation, render_workflow_continue

render_sidebar_navigation()
import pandas as pd
import hashlib
from utils.data_processing import DataProcessor
from utils.multi_file_loader import MultiFileLoader
from utils.dataset_library_ui import render_dataset_library
from utils.data_status_ui import render_current_data_status
from utils.dataset_import_ui import make_unique_column_names, prepare_imported_dataframe, render_raw_dataset_save
from utils.dataset_registry import register_dataset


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
render_page_intro("Upload one file or a batch and save it as a named raw dataset.")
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
    if file_type in {"xlsx", "xls"}:
        try:
            sheet_names = pd.ExcelFile(uploaded_file).sheet_names
        except Exception as exc:
            st.error(f"Could not read workbook sheets: {exc}")
            sheet_names = []
        if sheet_names:
            sheet_mode = st.radio(
                "Excel sheet handling", ["Create a dataset per sheet", "Choose a sheet"],
                horizontal=True, key="excel_sheet_mode",
            )
            if sheet_mode == "Create a dataset per sheet":
                st.caption("Each sheet will be saved as filename_sheetname.")
                if st.button("Save all sheets as datasets", type="primary", key="save_excel_sheets"):
                    saved = []
                    for sheet_name in sheet_names:
                        frame = make_unique_column_names(pd.read_excel(uploaded_file, sheet_name=sheet_name))
                        name = f"{uploaded_file.name.rsplit('.', 1)[0]}_{sheet_name}"
                        saved.append(register_dataset(frame, name, uploaded_file.name))
                    st.success("Saved workbook sheets: " + ", ".join(f"**{name}**" for name in saved))
            else:
                chosen_sheet = st.selectbox("Sheet name", sheet_names, key="excel_selected_sheet")
                import_signature = f"{import_signature}:{chosen_sheet}"
                if pending.get("signature") != import_signature:
                    df = make_unique_column_names(pd.read_excel(uploaded_file, sheet_name=chosen_sheet))
                    st.session_state.pending_dataset_import = {
                        "data": prepare_imported_dataframe(df), "raw_data": df.copy(),
                        "name": f"{uploaded_file.name.rsplit('.', 1)[0]}_{chosen_sheet}",
                        "raw_name": f"{uploaded_file.name.rsplit('.', 1)[0]}_{chosen_sheet}",
                        "source": uploaded_file.name, "signature": import_signature,
                    }
    elif (pending.get("signature") != import_signature
          and st.session_state.get("last_saved_dataset_import_signature") != import_signature):
        with st.spinner(f"Loading {uploaded_file.name}..."):
            df = data_processor.load_file(uploaded_file, file_type)
            if df is not None:
                df = make_unique_column_names(df)
                st.session_state.pending_dataset_import = {
                    "data": prepare_imported_dataframe(df), "raw_data": df.copy(),
                    "name": uploaded_file.name.rsplit(".", 1)[0],
                    "raw_name": uploaded_file.name.rsplit(".", 1)[0],
                    "source": uploaded_file.name, "signature": import_signature,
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
                df = make_unique_column_names(df)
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

# Show a compact status for the uploaded dataset, not stale data selected elsewhere.
pending_import = st.session_state.get("pending_dataset_import")
if (
    isinstance(pending_import, dict)
    and isinstance(pending_import.get("raw_data"), pd.DataFrame)
    and not pending_import.get("raw_dataset_saved_name")
):
    render_current_data_status(pending_import["raw_data"])




from utils.dataset_library_ui import render_dataset_library
render_dataset_library()
pending_import = st.session_state.get("pending_dataset_import")
completed_upload = bool(
    1 in st.session_state.get("workflow_completed_steps", [])
    or (isinstance(pending_import, dict) and pending_import.get("raw_dataset_saved_name"))
)
render_workflow_continue(1, completed=completed_upload)
