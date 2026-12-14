"""Session-scoped named datasets and their analysis/comparison roles."""

from __future__ import annotations

import re

import pandas as pd
import streamlit as st


def ensure_dataset_registry() -> dict:
    """Initialize the library and migrate a pre-existing active dataset once."""
    library = st.session_state.setdefault("dataset_library", {})
    if not library and isinstance(st.session_state.get("main_data"), pd.DataFrame):
        legacy = st.session_state.main_data
        library["Imported dataset"] = {
            "data": legacy.copy(), "source": "Previously loaded dataset", "filename": "",
        }
        st.session_state.setdefault("main_dataset_name", "Imported dataset")
    active_name = st.session_state.get("main_dataset_name")
    active_data = st.session_state.get("main_data")
    if active_name in library and isinstance(active_data, pd.DataFrame):
        # Processing can update the active frame; keep its catalog entry in sync
        # when the user returns to the upload/database workspace.
        library[active_name]["data"] = active_data.copy()
    if "comparison_dataset_names" not in st.session_state:
        st.session_state.comparison_dataset_names = []
    return library


def register_dataset(data: pd.DataFrame, name: str, filename: str = "") -> str:
    """Save a copy under a unique, readable name and return the actual name."""
    library = ensure_dataset_registry()
    base = re.sub(r"\s+", " ", (name or "Imported dataset").strip()) or "Imported dataset"
    actual = base
    suffix = 2
    while actual in library:
        actual = f"{base} ({suffix})"
        suffix += 1
    library[actual] = {"data": data.copy(), "filename": filename}
    if not st.session_state.get("main_dataset_name"):
        st.session_state.main_dataset_name = actual
        activate_main_dataset(actual)
    return actual


def activate_main_dataset(name: str) -> None:
    library = ensure_dataset_registry()
    if name not in library:
        return
    st.session_state.main_dataset_name = name
    st.session_state.main_data = library[name]["data"].copy()
    st.session_state.processed_data = None
    st.session_state.analysis_data = None
    st.session_state.query_dataset_names = []
    st.session_state.pop("_query_result_cache", None)
    st.session_state.pop("_query_scope_cache", None)
    st.session_state.dataset_query_scope = name


def remove_dataset(name: str) -> None:
    library = ensure_dataset_registry()
    library.pop(name, None)
    st.session_state.comparison_dataset_names = [
        item for item in st.session_state.comparison_dataset_names if item != name
    ]
    if st.session_state.get("main_dataset_name") == name:
        st.session_state.pop("main_dataset_name", None)
        st.session_state.main_data = None
        st.session_state.processed_data = None
        st.session_state.analysis_data = None
        if library:
            activate_main_dataset(next(iter(library)))
