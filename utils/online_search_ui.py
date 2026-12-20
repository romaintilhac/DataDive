"""Online search interface used by the dataset import workspace."""

import hashlib
import pandas as pd
import streamlit as st
from utils.plot_formatting import render_dataframe

from utils.navigation import render_page_intro, render_section_description
from utils.georoc_connector import DEFAULT_GEOROC_API, GeoRocAPIError, fetch_measurements, search_samples
from utils.dataset_import_ui import render_raw_dataset_save, prepare_imported_dataframe
from utils.dataset_library_ui import export_dataset_bytes


def render_online_search(*, show_raw_save=True):
    online_sources = {
        "PetDB / EarthChem": ("https://earthchem.org/petdb", "Search PetDB 2.0 and export records from its portal. Keep record-level citations included in the export."),
        "EarthChem Library": ("https://portal.earthchem.org/", "Search and download published EarthChem datasets; preserve the dataset DOI and citation metadata."),
        "GEOROC": ("https://georoc.eu/", "Search and export through the GEOROC portal. DIGIS GEOROC 2.0 API access requires a personal key issued by the GEOROC team."),
        "GeoReM": ("https://georem.earth/", "Use the GeoReM web database. Its standalone public API is still under development; preserve reference material IDs and citations."),
    }

    # Online source access and import. The source portals remain authoritative for
    # query construction and licensing; files downloaded from them are brought into
    # the same analysis workspace with source provenance attached.
    st.warning("Under development: online database search and direct GEOROC API access are experimental. Availability and coverage may be limited.")

    source_columns = st.columns(4)
    for (source_name, (source_url, source_help)), source_column in zip(online_sources.items(), source_columns):
        with source_column:
            st.markdown(f"**{source_name}**")
            render_section_description(source_help)
            st.link_button(f"Open {source_name}", source_url, width="stretch")

    if st.checkbox("Show GEOROC 2.0 API search", value=True, key="show_georoc_api_search"):
        st.subheader("Search GEOROC 2.0 API")
        render_section_description("Your access key is sent to the DIGIS API in the required request header and is kept only in this Streamlit session. The default endpoint is GEOROC’s documented testing environment.")
        st.markdown(
            '<div style="font-size:1.28rem;line-height:1.45;font-weight:450;max-width:1450px;'
            'margin:0 0 .9rem;color:#35495b;">Request a personal key from '
            '<a href="mailto:digis-info@uni-goettingen.de">DIGIS-Info</a>. '
            'The GEOROC team describes this API as a testing service, so availability may vary.</div>',
            unsafe_allow_html=True,
        )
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
            render_dataframe(sample_table, width="stretch", hide_index=True)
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
                if st.button("Fetch full measurements", type="primary", key="fetch_georoc_measurements", disabled=not selected_georoc_ids):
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
            render_dataframe(georoc_data.head(12), width="stretch", hide_index=True)
            with st.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center", gap="small"):
                georoc_export_format = st.selectbox(
                    "Export format", ["CSV", "Excel"], key="georoc_export_format",
                    label_visibility="collapsed", width=110,
                )
                georoc_export_data, georoc_export_ext, georoc_export_mime = export_dataset_bytes(
                    georoc_data, georoc_export_format
                )
                st.download_button(
                    "Export", georoc_export_data,
                    f"georoc_export.{georoc_export_ext}", georoc_export_mime,
                    key="download_georoc_results", width=110,
                )
            if st.button("Prepare GEOROC results for mapped import", type="primary", key="import_georoc_api_results"):
                signature = hashlib.sha256(georoc_data.to_csv(index=False).encode("utf-8")).hexdigest()
                st.session_state.pending_dataset_import = {
                    "data": prepare_imported_dataframe(georoc_data),
                    "raw_data": georoc_data.copy(),
                    "name": "GEOROC API results",
                    "raw_name": "GEOROC API results",
                    "source": "GEOROC 2.0 API",
                    "signature": signature,
                }
                st.session_state.edit_workspace_dataset = "Current upload"
                st.success("GEOROC results are ready to save as a named raw dataset.")

    if show_raw_save:
        render_raw_dataset_save(source_label="GEOROC 2.0 API")
