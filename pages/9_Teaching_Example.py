import pandas as pd
import streamlit as st
from utils.plot_formatting import render_dataframe

from utils.dataset_registry import (
    activate_main_dataset,
    ensure_dataset_registry,
    register_dataset,
)
from utils.global_database import GlobalDatabase
from utils.navigation import render_page_intro, render_sidebar_navigation


render_sidebar_navigation()
st.title("Teaching example")
render_page_intro(
    "Practice adding a bundled example, plotting and linking samples, reviewing optional "
    "quality flags, and following dataset history."
)

if "global_database" not in st.session_state:
    st.session_state.global_database = GlobalDatabase()
database = st.session_state.global_database
example_names = database.list_databases()
if not example_names:
    st.error("The bundled teaching examples could not be loaded.")
    st.stop()

st.info(
    "**Teaching data only:** these small example suites use synthetic, representative values. "
    "They are designed to demonstrate DataDive controls and comparison outputs; they are not "
    "analytical records or authoritative reference compositions. Use cited datasets for scientific interpretation."
)

with st.container(border=True):
    st.subheader("1 · Explore the example suites")
    suite_col, preview_col = st.columns([1, 2])
    with suite_col:
        selected_suite = st.selectbox("Choose a suite to preview", example_names, key="teaching_preview_suite")
        info = database.get_database_info(selected_suite)
        st.caption(
            f"{info['samples']} example rows · {len(info['elements'])} numeric fields · "
            f"{', '.join(info['lithologies']) or 'no lithology labels'}"
        )
    with preview_col:
        preview = database.get_database(selected_suite)
        render_dataframe(preview, width="stretch", hide_index=True)

    with st.expander("What is included?"):
        st.markdown(
            "The bundled set contains illustrative MORB, OIB, arc-basalt, and continental-crust "
            "suites. Major oxides, trace elements, and a few REE values let you try binary, "
            "ternary, and multi-element plotting. Sample counts are intentionally small so the "
            "whole exercise is quick."
        )

with st.container(border=True):
    st.subheader("A guided mini lesson")
    st.markdown(
        "This lesson structure is inspired by the worked, task-oriented examples in "
        "[Pyrolite’s documentation](https://pyrolite.readthedocs.io/en/develop/examples/). "
        "The bundled values here are synthetic teaching data, made for trying the interface."
    )
    lesson_col, prompts_col = st.columns([1, 1.4])
    with lesson_col:
        st.markdown(
            "1. **Inspect:** preview a suite and compare its fields with the others.\n"
            "2. **Add:** use the button below to put all four suites in your session library.\n"
            "3. **Plot and link:** make a binary plot of `SiO2` and `MgO`, color by `Lithology`, "
            "then select one or more points in the plot toolbar. Matching rows appear below the "
            "plot stack; compatible plots can highlight the same `Sample` values. Use the compact "
            "format menu beside **Export** to save a single plot as PNG or PDF.\n"
            "4. **Review flags:** choose the teaching dataset on Data processing and validation. "
            "Select fields that make a meaningful total for this dataset (for example, major oxides reported in compatible units) and set your own bounds. Click **Run selected checks**, then inspect the flags. If you want a file, choose CSV or Excel from the small menu beside **Export quality flags**. This is practice only; the bundled values are synthetic.\n"
            "5. **Trace:** open Manage library, expand the teaching dataset, and view Dataset history.\n"
            "6. **Keep the exercise:** open **Project → Workspace**, choose **Save**, and name the project. Its backup keeps your dataset and saved plots together; hosted sessions offer a ZIP download."
        )
    with prompts_col:
        st.markdown(
            "**Questions to explore**\n"
            "- Which other plot types show the same selected `Sample` values? Use **Clear linked selection** to reset it.\n"
            "- Which fields and bounds did you choose for the total check? A flag asks for review; it is not an automatic correction or a universal acceptance threshold.\n"
            "- What source and library actions are recorded in Dataset history? It records additions and replacements, not every edit."
        )
    with st.expander("Inspiration for this lesson and its tools"):
        st.markdown(
            "The worked-example format follows [Pyrolite’s geochemistry examples](https://pyrolite.readthedocs.io/en/develop/examples/). "
            "Linked selections take inspiration from [Kaligeos](https://kaligeos.com/); optional geochemical review flags from "
            "[GeoChem Studio](https://www.spatialtechsolutions.com/products/geochem-scientist/); and the focus on managing geochemical "
            "datasets from [GCDkit](https://gcdkit.org/). These are DataDive adaptations. The teaching values remain synthetic."
        )

with st.container(border=True):
    st.subheader("2 · Add the complete exercise dataset")
    st.markdown(
        "Add all four suites as one dataset. The `Lithology` and `Tectonic_Setting` columns "
        "give you categories to use when coloring or grouping a plot. This adds a new dataset "
        "to your current library and leaves your other datasets alone."
    )
    all_suites = pd.concat(
        [database.get_database(name) for name in example_names],
        ignore_index=True,
    )
    teaching_source = "Bundled synthetic teaching examples"
    existing_teaching = next(
        (
            name for name, item in ensure_dataset_registry().items()
            if item.get("source") == teaching_source
        ),
        None,
    )
    action_label = "Use the teaching dataset" if existing_teaching else "Add teaching dataset to my library"
    if st.button(action_label, type="primary", key="add_teaching_dataset"):
        if existing_teaching:
            teaching_name = existing_teaching
        else:
            teaching_name = register_dataset(
                all_suites,
                "Teaching example — basalt suites",
                filename="bundled teaching examples",
                metadata_columns=["Sample", "Lithology", "Tectonic_Setting"],
            )
            # Keep provenance explicit so subsequent visits can find this example.
            ensure_dataset_registry()[teaching_name]["source"] = teaching_source
        activate_main_dataset(teaching_name)
        st.session_state["teaching_example_dataset"] = teaching_name
        st.success(f"**{teaching_name}** is ready in your dataset library and selected for analysis.")

teaching_name = st.session_state.get("teaching_example_dataset")
if teaching_name in ensure_dataset_registry():
    st.success(f"Exercise dataset: **{teaching_name}**")
    edit_col, plot_col, batch_col = st.columns(3)
    with edit_col:
        st.page_link("pages/4_Edit_Datasets.py", label="Open the dataset editor →", width="stretch")
    with plot_col:
        st.page_link("pages/7_Visualizations.py", label="Make a plot →", width="stretch")
    with batch_col:
        st.page_link("pages/8_Batch_Plotting.py", label="Build a panel figure →", width="stretch")
    process_col, library_col = st.columns(2)
    with process_col:
        st.page_link("pages/5_Data_Processing_and_Validation.py", label="Review data quality →", width="stretch")
    with library_col:
        st.page_link("pages/3_Database_Handling.py", label="Inspect dataset history →", width="stretch")

    with st.expander("Try these plotting exercises"):
        st.markdown(
            "1. **Binary plot and linked selection:** plot `SiO2` against `MgO`, color by `Lithology`, then select samples with the chart toolbar. The linked table and compatible plots use the `Sample` field.\n"
            "2. **TAS diagram:** use `SiO2`, `Na2O`, and `K2O` to explore a ternary-style "
            "view. Treat the synthetic values as a software demonstration, not a classification result.\n"
            "3. **REE spider plot:** select `La`, `Ce`, `Nd`, `Sm`, `Eu`, and `Yb`; choose a "
            "normalization reference and inspect how the display changes.\n"
            "4. **Batch plot:** create several panels from the same axes across the different "
            "lithology groups.\n"
            "5. **Optional QC review:** on Data processing and validation, select fields and bounds "
            "for the read-only total check, then inspect the row-level flags. Choose CSV or Excel beside the export button if you want to keep a report.\n"
            "6. **Dataset history:** in Manage library, expand the example dataset and inspect its "
            "add/replace history and source details.\n"
            "7. **Save a project:** use **Project → Workspace → Save** to preserve the exercise data and plots in a named project backup."
        )

st.divider()
with st.container(border=True):
    st.subheader("3 · Compare a library dataset with an example suite")
    library = ensure_dataset_registry()
    if not library:
        st.info("Add the teaching dataset above or import a dataset to enable comparisons.")
    else:
        preferred = teaching_name if teaching_name in library else st.session_state.get("main_dataset_name")
        names = list(library)
        default_index = names.index(preferred) if preferred in names else 0
        with st.form("teaching_compare_form"):
            selected_dataset = st.selectbox(
                "Dataset in your library", names, index=default_index,
                key="teaching_comparison_dataset",
            )
            reference_name = st.selectbox(
                "Example suite", example_names, key="teaching_comparison_reference",
            )
            dataset = library[selected_dataset]["data"]
            reference = database.get_database(reference_name)
            ignored = {"Sample", "Lithology", "Tectonic_Setting", "Database", "type", "name", "reference"}
            common = [
                column for column in dataset.columns
                if column in reference.columns and column not in ignored
                and pd.api.types.is_numeric_dtype(dataset[column])
                and pd.api.types.is_numeric_dtype(reference[column])
            ]
            chosen_variables = st.multiselect(
                "Numeric variables to compare",
                common,
                default=common[:min(8, len(common))],
                key="teaching_comparison_variables",
                help="Only fields present as numeric columns in both datasets are available.",
            )
            compare_clicked = st.form_submit_button(
                "Compare means and ranges",
                type="primary",
                disabled=not chosen_variables,
            )
        if not common:
            st.warning("This library dataset and teaching suite have no shared numeric fields. Check column names and data types.")
        elif compare_clicked:
            result = database.compare_with_database(dataset, reference_name, chosen_variables)
            if "error" in result:
                st.error(result["error"])
                st.session_state.pop("teaching_comparison_results", None)
            else:
                st.session_state["teaching_comparison_results"] = {
                    **result,
                    "user_dataset": selected_dataset,
                }

results = st.session_state.get("teaching_comparison_results")
if results:
    st.subheader("Comparison output")
    st.caption(
        f"{results['user_dataset']} ({results['user_samples']} rows) compared with "
        f"{results['database']} ({results['reference_samples']} rows)."
    )
    metric_rows = []
    for variable, metric in results["similarity_metrics"].items():
        metric_rows.append({
            "Variable": variable,
            "Dataset mean": results["user_stats"][variable]["mean"],
            "Example mean": results["reference_stats"][variable]["mean"],
            "Relative mean difference (%)": metric["relative_difference_percent"],
            "Range overlap (%)": metric["range_overlap_percent"],
            "Similarity heuristic (%)": metric["similarity_score"],
        })
    render_dataframe(pd.DataFrame(metric_rows), width="stretch", hide_index=True)
    with st.expander("How to read these metrics"):
        st.markdown(
            "- **Means** summarize each selected numeric field in the two tables.\n"
            "- **Relative mean difference** is the absolute difference between the means divided by the example-suite mean.\n"
            "- **Range overlap** describes overlap between the observed minimum-to-maximum intervals.\n"
            "- **Similarity heuristic** is `max(0, 100 − relative mean difference)`. It is only a simple teaching aid, not a statistical test, probability, or measure of geological equivalence."
        )
        st.caption("The bundled suites are synthetic and small. Use real, cited datasets and an appropriate statistical method for scientific interpretation.")
