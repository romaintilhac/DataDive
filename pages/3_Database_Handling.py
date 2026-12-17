import streamlit as st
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


st.title("📚 Manage library")
render_page_intro("Select datasets to set analysis roles, rename, duplicate, combine, delete, export, or save and load the library.")
active_workspace = st.session_state.get("manage_open_section")
if active_workspace == "edit":
    st.session_state.manage_open_section = None
    active_workspace = None
workspace_titles = {"import": "＋ Add dataset or GeoPackage", "combine": "🔀 Combine datasets"}
if active_workspace in workspace_titles:
    with st.container(key="dataset-library-panel"):
        if active_workspace == "import":
            st.markdown('<div class="dataset-library-heading">📚 Dataset library</div>', unsafe_allow_html=True)
        else:
            heading_col, save_col, load_col, reset_col = st.columns([3.8, 1.15, 1.15, 1.35], vertical_alignment="center")
            with heading_col:
                st.markdown('<div class="dataset-library-heading">📚 Dataset library</div>', unsafe_allow_html=True)
            with save_col:
                if st.button("💾 Save library", key="workspace_open_library_save", type="tertiary"):
                    st.session_state.library_persistence_mode = "save"
                    st.session_state.manage_open_section = None
                    st.rerun()
            with load_col:
                if st.button("📥 Load library", key="workspace_open_library_load", type="tertiary"):
                    st.session_state.library_persistence_mode = "load"
                    st.session_state.manage_open_section = None
                    st.rerun()
            with reset_col:
                if st.button("↻ Reset library", key="workspace_open_library_reset", type="tertiary"):
                    st.session_state.library_persistence_mode = "reset"
                    st.session_state.manage_open_section = None
                    st.rerun()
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
                        key="manage_import_mode_online", use_container_width=True,
                    ):
                        st.session_state.manage_import_method = "Online search"
                        st.session_state.manage_open_section = "import"
                        st.rerun()
                    st.caption("Search linked sources or retrieve GEOROC measurements.")
            with geopackage_col:
                with st.container(border=True):
                    if st.button(
                        "🗃️ GeoPackage database", key="manage_add_geopackage",
                        use_container_width=True,
                    ):
                        st.session_state.relational_active_section = "Import data"
                        st.switch_page("pages/11_Relational_Database.py")
                    st.caption("Create or open a relational .gpkg database.")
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
                                st.caption("Datasets will be named filename_sheetname.")
                                if st.button("Save all sheets", type="primary", key="manage_save_all_sheets"):
                                    for sheet in sheets:
                                        frame = make_unique_column_names(pd.read_excel(uploaded_file, sheet_name=sheet))
                                        saved_name = register_dataset(frame, f"{uploaded_file.name.rsplit('.', 1)[0]}_{sheet}", uploaded_file.name)
                                        st.session_state.edit_workspace_dataset = saved_name
                                        st.session_state.main_dataset_selector = saved_name
                                        st.success(f"Saved **{saved_name}** · {len(frame):,} rows × {len(frame.columns):,} columns")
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
                            st.dataframe(frame.head(20), use_container_width=True, hide_index=True)
                            upload_name = st.text_input("Name dataset", value=st.session_state.get("manage_upload_name", "Imported dataset"), key="manage_upload_dataset_name")
                            if st.button("Save upload to library", type="primary", key="manage_save_upload"):
                                file_bytes = uploaded_file.getvalue()
                                if suffix in {"xlsx", "xls"}:
                                    selected_sheet = st.session_state.get("manage_excel_sheet")
                                    save_frame = make_unique_column_names(pd.read_excel(BytesIO(file_bytes), sheet_name=selected_sheet))
                                else:
                                    save_frame = make_unique_column_names(pd.read_csv(BytesIO(file_bytes)))
                                saved_name = register_dataset(save_frame, upload_name, uploaded_file.name)
                                st.session_state.edit_workspace_dataset = saved_name
                                st.session_state.main_dataset_selector = saved_name
                                saved_frame = ensure_dataset_registry()[saved_name]["data"]
                                if not saved_frame.equals(save_frame):
                                    st.error(f"The saved copy of **{saved_name}** does not match the uploaded data.")
                                else:
                                    st.success(f"Saved **{saved_name}** · {len(saved_frame):,} rows × {len(saved_frame.columns):,} columns")
                    except Exception as exc:
                        st.error(f"Could not load this file: {exc}")

            else:
                from utils.online_search_ui import render_online_search
                render_online_search()

        if st.session_state.get("manage_open_section") == "combine":
            render_dataset_combiner()
    back_col, _ = st.columns([1, 5])
    with back_col:
        if st.button("← Back to library", key="back_to_dataset_library", type="tertiary", use_container_width=True):
            st.session_state.manage_open_section = None
            st.session_state.library_persistence_mode = None
            st.rerun()

else:
    render_dataset_library(show_management_links=True)
