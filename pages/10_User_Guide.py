from pathlib import Path

import streamlit as st
from utils.navigation import render_sidebar_navigation

render_sidebar_navigation()

guide_path = Path(__file__).resolve().parent.parent / "docs" / "USER_GUIDE.md"
st.title("DataDive user guide")
st.markdown(guide_path.read_text(encoding="utf-8"))
