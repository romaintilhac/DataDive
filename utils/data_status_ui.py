"""Shared dataset status metrics used across the data workflow."""

import pandas as pd
import streamlit as st


def render_current_data_status(frame: pd.DataFrame, title: str = "Current dataset status"):
    """Show a consistent summary for the current raw, mapped, queried, or processed table."""
    st.subheader(title)
    metrics = st.columns(4)
    metrics[0].metric("Rows", f"{len(frame):,}")
    metrics[1].metric("Columns", f"{len(frame.columns):,}")
    metrics[2].metric("Missing cells", f"{int(frame.isna().sum().sum()):,}")
    metrics[3].metric("Numeric columns", f"{len(frame.select_dtypes(include='number').columns):,}")
