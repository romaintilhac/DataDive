import streamlit as st
from utils.plot_formatting import render_dataframe
from utils.name_prompt import render_name_prompt, request_name_prompt
import pandas as pd
import hashlib
from io import BytesIO
from utils.navigation import render_page_intro, render_sidebar_navigation

render_sidebar_navigation()
st.markdown(
    "<style>.st-key-dataset-library-panel { background:#f3f5f7;border:1px solid #e3e7eb;"
    "border-radius:.75rem;padding:1.25rem 1.5rem; }"
    ".stApp h1 { color:#123B63 !important; }"
    ".dataset-library-heading { font-size:1.6rem;font-weight:750;line-height:1.2;color:#123B63;margin:.25rem 0 .75rem; }"
    "button[kind='tertiary'],button[data-testid='stBaseButton-tertiary'],"
    "button[kind='tertiary'] p,button[data-testid='stBaseButton-tertiary'] p { font-weight:700 !important; }"
    ".st-key-back_to_dataset_library button { background:transparent !important;color:#4b5563 !important;"
    "border-color:transparent !important; }</style>",
    unsafe_allow_html=True,
)

from utils.dataset_library_ui import render_dataset_combiner, render_dataset_library
from utils.dataset_import_ui import make_unique_column_names
from utils.dataset_registry import (
    ensure_dataset_registry,
    register_dataset,
)


st.title("📊 Datasets")
render_page_intro("Select datasets to set analysis roles, rename, duplicate, combine, delete, or export.")
active_workspace = st.session_state.get("manage_open_section")
if active_workspace == "edit":
    st.session_state.manage_open_section = None
    active_workspace = None
workspace_titles = {"import": "＋ Add dataset or GeoPackage", "combine": "🔀 Combine datasets"}
if active_workspace in workspace_titles:
    with st.container(key="dataset-library-panel"):
        if active_workspace == "import":
            st.markdown('<div class="dataset-library-heading">Datasets</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="dataset-library-heading">Datasets</div>', unsafe_allow_html=True)
        st.markdown(f"#### {workspace_titles[active_workspace]}")
        if st.session_state.get("manage_open_section") == "import":
            import_method = st.session_state.setdefault("manage_import_method", "Load file")
            uploaded_file = None
            import_file_col, online_col, geopackage_col = st.columns([1.2, 1, 1])
            with import_file_col:
                with st.container(border=True):
                    uploaded_file = st.file_uploader(
                        "📁 Load file", type=["csv", "xlsx", "xls"], max_upload_size=200,
                        key="manage_library_upload",
                    )
            with online_col:
                with st.container(border=True):
                    if st.button(
                        "🌐 Online search", type="primary" if import_method == "Online search" else "secondary",
                        key="manage_import_mode_online", width="stretch",
                    ):
                        st.session_state.manage_import_method = "Online search"
                        st.session_state.manage_open_section = "import"
                        st.rerun()
                    st.caption("Search linked sources or retrieve GEOROC measurements.")
            with geopackage_col:
                with st.container(border=True):
                    if st.button(
                        "📊 Create dataset / database", key="manage_add_geopackage",
                        width="stretch",
                    ):
                        st.session_state.relational_active_section = "Import data"
                        st.switch_page("pages/11_Relational_Database.py")
                    st.caption("Upload a table; add hierarchy levels only if you need a relational database.")
            if uploaded_file is not None:
                import_method = "Load file"
                st.session_state.manage_import_method = "Load file"
            if import_method == "Load file":
                if uploaded_file is not None:
                    try:
                        suffix = uploaded_file.name.rsplit(".", 1)[-1].lower()
                        if suffix in {"xlsx", "xls"}:
                            sheets = pd.ExcelFile(uploaded_file).sheet_names
                            st.caption("Repeated column headers are given numeric suffixes (for example, Sample.2) so every column remains distinct.")
                            sheet_mode = st.radio("Excel sheet handling", ["Create a dataset per sheet", "Choose a sheet"], horizontal=True, key="manage_excel_mode")
                            if sheet_mode == "Create a dataset per sheet":
                                st.session_state.pop("manage_upload_frame", None)
                                st.session_state.pop("pending_dataset_import", None)
                                st.caption("DataDive will append each sheet name to the dataset name you choose.")
                                save_sheets_clicked = st.button("Save all sheets", type="primary", key="manage_save_all_sheets")
                                sheet_prompt = "manage_save_all_sheets_name"
                                if save_sheets_clicked:
                                    request_name_prompt(sheet_prompt, uploaded_file.name.rsplit('.', 1)[0])
                                def save_all_sheets(base_name):
                                    for sheet in sheets:
                                        frame = make_unique_column_names(pd.read_excel(uploaded_file, sheet_name=sheet))
                                        saved_name = register_dataset(frame, f"{base_name}_{sheet}", uploaded_file.name)
                                        st.session_state.edit_workspace_dataset = saved_name
                                        st.session_state.main_dataset_selector = saved_name
                                        st.success(f"Saved **{saved_name}** · {len(frame):,} rows × {len(frame.columns):,} columns")
                                    return f"Saved {len(sheets)} sheet datasets using **{base_name}** as the prefix."
                                sheet_notice = render_name_prompt(sheet_prompt, title="Save Excel sheets", label="Dataset name prefix", default_name=uploaded_file.name.rsplit('.', 1)[0], on_submit=save_all_sheets)
                                if sheet_notice:
                                    st.success(sheet_notice)
                            else:
                                sheet = st.selectbox("Sheet name", sheets, key="manage_excel_sheet")
                                frame = make_unique_column_names(pd.read_excel(uploaded_file, sheet_name=sheet))
                                st.session_state.manage_upload_frame = frame
                                st.session_state.manage_upload_name = f"{uploaded_file.name.rsplit('.', 1)[0]}_{sheet}"
                        else:
                            frame = make_unique_column_names(pd.read_csv(uploaded_file))
                            st.session_state.manage_upload_frame = frame
                            st.session_state.manage_upload_name = uploaded_file.name.rsplit(".", 1)[0]
                        if isinstance(st.session_state.get("manage_upload_frame"), pd.DataFrame):
                            import hashlib
                            upload_frame = make_unique_column_names(st.session_state.manage_upload_frame)
                            st.session_state.manage_upload_frame = upload_frame
                            upload_name = st.session_state.get("manage_upload_name", "Imported dataset")
                            signature = hashlib.sha1((uploaded_file.name + upload_name + upload_frame.to_csv(index=False)).encode("utf-8")).hexdigest()
                            current_pending = st.session_state.get("pending_dataset_import", {})
                            if current_pending.get("signature") != signature:
                                st.session_state.pending_dataset_import = {
                                    "data": upload_frame.copy(), "raw_data": upload_frame.copy(),
                                    "name": upload_name, "raw_name": upload_name,
                                    "source": uploaded_file.name, "signature": signature,
                                }
                                st.session_state.edit_workspace_dataset = "Current upload"
                        if isinstance(st.session_state.get("manage_upload_frame"), pd.DataFrame):
                            frame = make_unique_column_names(st.session_state.manage_upload_frame)
                            st.session_state.manage_upload_frame = frame
                            st.caption(f"{len(frame):,} rows × {len(frame.columns):,} columns")
                            render_dataframe(frame.head(20), width="stretch", hide_index=True)
                            upload_name = st.session_state.get("manage_upload_name", "Imported dataset")
                            save_upload_clicked = st.button("Add to project", type="primary", key="manage_save_upload")
                            upload_prompt_id = "manage_uploaded_dataset"
                            if save_upload_clicked:
                                request_name_prompt(upload_prompt_id, upload_name)
                            def save_uploaded_dataset(name):
                                file_bytes = uploaded_file.getvalue()
                                if suffix in {"xlsx", "xls"}:
                                    selected_sheet = st.session_state.get("manage_excel_sheet")
                                    save_frame = make_unique_column_names(pd.read_excel(BytesIO(file_bytes), sheet_name=selected_sheet))
                                else:
                                    save_frame = make_unique_column_names(pd.read_csv(BytesIO(file_bytes)))
                                saved_name = register_dataset(save_frame, name, uploaded_file.name)
                                st.session_state.edit_workspace_dataset = saved_name
                                st.session_state.main_dataset_selector = saved_name
                                saved_frame = ensure_dataset_registry()[saved_name]["data"]
                                if not saved_frame.equals(save_frame):
                                    raise ValueError(f"The saved copy of {saved_name} does not match the uploaded data.")
                                return f"Saved **{saved_name}** · {len(saved_frame):,} rows × {len(saved_frame.columns):,} columns"
                            notice = render_name_prompt(upload_prompt_id, title="Add uploaded dataset", label="Dataset name", default_name=upload_name, on_submit=save_uploaded_dataset)
                            if notice:
                                st.success(notice)
                    except Exception as exc:
                        st.error(f"Could not load this file: {exc}")

            else:
                from utils.online_search_ui import render_online_search
                render_online_search()

        if st.session_state.get("manage_open_section") == "combine":
            render_dataset_combiner()
    back_col, _ = st.columns([1, 5])
    with back_col:
        if st.button("← Back to datasets", key="back_to_dataset_library", type="tertiary", width="stretch"):
            st.session_state.manage_open_section = None
            st.session_state.library_persistence_mode = None
            st.rerun()

else:
    render_dataset_library(show_management_links=True)
