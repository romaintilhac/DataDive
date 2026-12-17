"""Public, read-only browser for bundled reference compositions."""

import pandas as pd
import streamlit as st

from utils.dataset_registry import (
    _shipped_pyrolite_dataset,
)


st.title("Pyrolite reference compositions")
st.markdown(
    "Browse and download the bundled Pyrolite reference compositions. "
    "The full DataDive workflow, including file uploads and dataset libraries, runs locally on your computer."
)


@st.cache_data(show_spinner=False)
def load_reference() -> pd.DataFrame:
    return _shipped_pyrolite_dataset()[0]


dataset_name = "Pyrolite"
data = load_reference()
st.caption(f"{len(data):,} compositions · {len(data.columns):,} fields · read-only reference data")

query = st.text_input("Filter rows", placeholder="Search names, references, or values")
visible_data = data
if query.strip():
    matches = data.astype("string").apply(
        lambda column: column.str.contains(query.strip(), case=False, regex=False, na=False)
    ).any(axis=1)
    visible_data = data.loc[matches]

st.dataframe(visible_data, use_container_width=True, hide_index=True)
st.download_button(
    f"Download {dataset_name} data as CSV",
    data=data.to_csv(index=False).encode("utf-8-sig"),
    file_name="pyrolite_reference_compositions.csv",
    mime="text/csv",
)

st.divider()
st.markdown(
    "For file upload, mapping, processing, plotting, and analysis of your own datasets, "
    "[run DataDive locally](https://github.com/romaintilhac/DataDive)."
)
