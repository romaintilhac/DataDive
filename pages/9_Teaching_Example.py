import streamlit as st
from utils.navigation import render_page_intro, render_sidebar_navigation

render_sidebar_navigation()
import pandas as pd

from utils.global_database import GlobalDatabase

st.title("Teaching example: compare with reference data")
render_page_intro(
    "Explore the bundled synthetic examples and compare them with your active dataset. "
    "These examples are separate from the M3G reference libraries."
)

if "global_database" not in st.session_state:
    st.session_state.global_database = GlobalDatabase()
database = st.session_state.global_database
main_data = st.session_state.get("main_data")
database_names = database.list_databases()

left, right = st.columns([1, 1])
with left:
    st.subheader("Bundled teaching examples")
    if not database_names:
        st.info("No teaching examples are available.")
    for name in database_names:
        info = database.get_database_info(name)
        with st.expander(name):
            st.write(f"**Samples:** {info['samples']} · **Elements:** {len(info['elements'])}")
            st.write(f"**Lithologies:** {', '.join(info['lithologies']) or 'Not specified'}")
            st.dataframe(database.get_database(name).head(10), use_container_width=True, hide_index=True)

with right:
    st.subheader("Compare with your active dataset")
    if not isinstance(main_data, pd.DataFrame):
        st.info("Choose a main analysis dataset in the Dataset library on Step 1 or Step 2 first.")
    elif not database_names:
        st.info("No teaching databases are available to compare.")
    else:
        selected_database = st.selectbox("Teaching reference", database_names, key="teaching_database")
        reference = database.get_database(selected_database)
        ignored = {"Sample", "Lithology", "Tectonic_Setting", "Database", "type", "name", "reference"}
        common = [
            column for column in main_data.columns
            if column in reference.columns and column not in ignored
            and pd.api.types.is_numeric_dtype(main_data[column])
            and pd.api.types.is_numeric_dtype(reference[column])
        ]
        if common:
            selected_elements = st.multiselect(
                "Variables to compare", common, default=common[:min(10, len(common))],
                key="teaching_comparison_variables",
            )
            if st.button("Compare datasets", type="primary", disabled=not selected_elements):
                result = database.compare_with_database(main_data, selected_database, selected_elements)
                if "error" in result:
                    st.error(result["error"])
                else:
                    st.session_state.teaching_comparison_results = result
        else:
            st.warning("The active dataset and this teaching example have no shared numeric variables.")

results = st.session_state.get("teaching_comparison_results")
if results:
    st.divider()
    st.subheader("Comparison results")
    metrics = results.get("similarity_metrics", {})
    if metrics:
        rows = [{
            "Variable": variable,
            "Similarity": f"{item['similarity_score']:.1f}%",
            "Relative difference": f"{item['relative_difference_percent']:.1f}%",
            "Range overlap": f"{item['range_overlap_percent']:.1f}%",
        } for variable, item in metrics.items()]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
