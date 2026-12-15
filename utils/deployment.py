"""Helpers for distinguishing hosted ephemeral sessions from local runs."""

import streamlit as st


def is_ephemeral_hosted_mode() -> bool:
    """Treat the public deployment as ephemeral, including legacy config."""
    try:
        return any(
            st.secrets.get(key, False) is True
            for key in ("DATADIVE_EPHEMERAL_MODE", "DATADIVE_PUBLIC_MODE")
        )
    except Exception:
        return False
