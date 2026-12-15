"""Calculation-focused processing for a selected library dataset."""

import hashlib

import pandas as pd
import streamlit as st

from utils.calculations import GeochemicalCalculator
from utils.data_processing import DataProcessor
from utils.dataset_registry import (
    activate_main_dataset,
    ensure_dataset_registry,
    register_dataset,
    replace_dataset,
)
from utils.navigation import render_sidebar_navigation
from utils.pyrolite_integration import PyroliteAnalyzer


render_sidebar_navigation()

st.title("5. Data processing and validation")
st.caption(
    "Choose a dataset, then run only the calculations you need. Each calculation checks "
    "its own input columns when you request it. Use **Data query** to filter or subset records."
)


def numeric_inputs(frame: pd.DataFrame, required: list[str]):
    """Return a numeric working copy or an operation-specific input error."""
    missing = [column for column in required if column not in frame.columns]
    if missing:
        return None, f"Missing required column(s): {', '.join(missing)}."

    result = frame.copy()
    invalid = []
    empty = []
    for column in required:
        converted = pd.to_numeric(result[column], errors="coerce")
        invalid_mask = result[column].notna() & converted.isna()
        if invalid_mask.any():
            invalid.append(f"{column} ({int(invalid_mask.sum())} non-numeric value(s))")
        elif converted.notna().sum() == 0:
            empty.append(column)
        result[column] = converted

    if invalid:
        return None, "Could not interpret numeric input in: " + ", ".join(invalid) + "."
    if empty:
        return None, "No numeric values available in: " + ", ".join(empty) + "."
    return result, None


def report_input_problem(problem: str | None) -> bool:
    if problem:
        st.error(problem)
        return True
    return False


def save_working_result(result: pd.DataFrame, message: str):
    st.session_state.processed_data = result
    st.session_state.processing_source_name = selected_name
    st.session_state.analysis_data = None
    st.success(message)


library = ensure_dataset_registry()
dataset_names = list(library)
if not dataset_names:
    st.warning("No datasets are in the library yet. Add one on **1. File upload** or **3. Manage library**.")
    if st.button("Open File upload", type="primary"):
        st.switch_page("pages/1_Data_Import.py")
    st.stop()

if st.session_state.get("processing_dataset_selector") not in dataset_names:
    st.session_state.processing_dataset_selector = dataset_names[0]
selected_name = st.selectbox("Dataset to process", dataset_names, key="processing_dataset_selector")
if selected_name != st.session_state.get("main_dataset_name"):
    activate_main_dataset(selected_name)

source_dataset = ensure_dataset_registry().get(selected_name, {})
main_df = source_dataset.get("data")
if main_df is None:
    st.error(f"The library entry **{selected_name}** has no data table.")
    st.stop()

if (
    st.session_state.get("processing_source_name") == selected_name
    and st.session_state.get("processed_data") is not None
):
    df = st.session_state.processed_data.copy()
    st.info("Continuing with this dataset’s working result. The library source changes only when you save or replace it.")
else:
    df = main_df.copy()

calculator = st.session_state.setdefault("calculator", GeochemicalCalculator())
data_processor = st.session_state.setdefault("data_processor", DataProcessor())
pyrolite_analyzer = st.session_state.setdefault("pyrolite_analyzer", PyroliteAnalyzer())

with st.expander("Dataset overview", expanded=False):
    overview = st.columns(4)
    overview[0].metric("Rows", f"{len(df):,}")
    overview[1].metric("Columns", f"{len(df.columns):,}")
    overview[2].metric("Missing cells", f"{int(df.isna().sum().sum()):,}")
    overview[3].metric("Numeric columns", f"{len(df.select_dtypes(include=['number']).columns):,}")
    st.dataframe(df.head(8), use_container_width=True, hide_index=True)

with st.expander("Clean this working result", expanded=False):
    st.caption("Cleaning affects the current working result. Save it as a new library dataset or replace the source below when ready.")
    clean_col, fill_col = st.columns(2)
    with clean_col:
        drop_empty_rows = st.checkbox("Drop rows with no values", value=False, key="processing_drop_empty_rows")
        drop_empty_columns = st.checkbox("Drop columns with no values", value=False, key="processing_drop_empty_columns")
        metadata_columns = source_dataset.get("metadata_columns", [])
        duplicate_candidates = [column for column in metadata_columns if column in df.columns]
        sample_key = st.selectbox(
            "Optional identifier for duplicate removal",
            ["Keep all rows", *duplicate_candidates],
            index=0,
            key="processing_duplicate_identifier",
            help="When selected, keeps the first row for each identifier value.",
        )
    with fill_col:
        numeric_columns = df.select_dtypes(include="number").columns.tolist()
        fill_columns = st.multiselect(
            "Numeric columns to fill with their median",
            numeric_columns,
            default=[],
            key="processing_fill_numeric_columns",
        )
        st.caption("Other columns, including metadata, are left unchanged.")
    if st.button("Apply selected cleaning", key="clean_working_result", type="primary"):
        cleaned = df.copy()
        if drop_empty_rows:
            cleaned = cleaned.dropna(how="all")
        if drop_empty_columns:
            cleaned = cleaned.dropna(axis=1, how="all")
        if sample_key != "Keep all rows":
            cleaned = cleaned.drop_duplicates(subset=[sample_key], keep="first")
        for column in fill_columns:
            if column in cleaned.columns and cleaned[column].notna().any():
                cleaned[column] = cleaned[column].fillna(cleaned[column].median())
        save_working_result(cleaned, f"Working result updated: {len(cleaned):,} rows.")
        st.rerun()

basic_tab, isotope_tab, norm_tab = st.tabs(
    ["Basic calculations", "Isotope calculations", "Normalization"]
)

with basic_tab:
    st.subheader("Basic geochemical calculations")
    basic_options = st.columns(4)
    do_mg = basic_options[0].checkbox("Mg#", help="Requires MgO and FeO.")
    do_sum_ree = basic_options[1].checkbox("ΣREE", help="Requires at least one REE measurement.")
    do_eu = basic_options[2].checkbox("Eu anomaly", help="Requires Eu, Sm, and Gd.")
    do_ratios = basic_options[3].checkbox("Element ratios", help="Calculates only ratios whose inputs are present.")

    if st.button("Calculate selected basic parameters", type="primary", key="run_basic_calcs", disabled=not any([do_mg, do_sum_ree, do_eu, do_ratios])):
        result = df.copy()
        failures = []
        completed = []

        if do_mg:
            inputs, problem = numeric_inputs(df, ["MgO", "FeO"])
            if problem:
                failures.append(f"Mg#: {problem}")
            else:
                result["Mg#"] = calculator.calculate_mg_number(inputs)
                completed.append("Mg#")

        ree_columns = [c for c in ["La", "Ce", "Pr", "Nd", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu"] if c in df.columns]
        if do_sum_ree:
            if not ree_columns:
                failures.append("ΣREE: no REE measurement columns are present.")
            else:
                inputs, problem = numeric_inputs(df, ree_columns)
                if problem:
                    failures.append(f"ΣREE: {problem}")
                else:
                    result["ΣREE"] = calculator.calculate_sum_ree(inputs)
                    completed.append("ΣREE")

        if do_eu:
            inputs, problem = numeric_inputs(df, ["Eu", "Sm", "Gd"])
            if problem:
                failures.append(f"Eu anomaly: {problem}")
            else:
                result["Eu/Eu*"] = calculator.calculate_eu_anomaly(inputs)
                completed.append("Eu/Eu*")

        ratio_requirements = {
            "La/Yb": ["La", "Yb"], "La/Sm": ["La", "Sm"], "Gd/Yb": ["Gd", "Yb"],
            "Th/U": ["Th", "U"], "Nb/Ta": ["Nb", "Ta"], "Zr/Hf": ["Zr", "Hf"],
            "(Sr/Nd)PM": ["Sr", "Nd"], "(Ba/La)PM": ["Ba", "La"],
        }
        if do_ratios:
            available_pairs = {
                name: columns for name, columns in ratio_requirements.items()
                if all(column in df.columns for column in columns)
            }
            if not available_pairs:
                failures.append("Element ratios: no supported ratio has all of its input columns.")
            else:
                ratio_columns = sorted({column for cols in available_pairs.values() for column in cols})
                inputs, problem = numeric_inputs(df, ratio_columns)
                if problem:
                    failures.append(f"Element ratios: {problem}")
                else:
                    calculated = calculator.calculate_ratios(inputs)
                    produced = [name for name in available_pairs if name in calculated.columns]
                    result[produced] = calculated[produced]
                    completed.extend(produced)
                    skipped = [name for name in ratio_requirements if name not in available_pairs]
                    if skipped:
                        st.info("Skipped ratios missing their own inputs: " + ", ".join(skipped))

        if completed:
            save_working_result(result, "Calculated: " + ", ".join(completed) + ".")
        if failures:
            for failure in failures:
                st.warning(failure)

with isotope_tab:
    st.subheader("Isotope calculations")
    isotope_options = st.columns(4)
    do_sm_nd = isotope_options[0].checkbox("147Sm/144Nd", help="Requires Sm and Nd.")
    do_lu_hf = isotope_options[1].checkbox("176Lu/177Hf", help="Requires Lu and Hf.")
    do_eps_present = isotope_options[2].checkbox("Present-day εNd / εHf", help="Requires the corresponding measured isotope ratios.")
    do_eps_initial = isotope_options[3].checkbox("Initial εNd(i) / εHf(i)", help="Requires isotope ratios and parent/daughter element measurements.")
    do_delta = st.checkbox("Calculate ΔεHf (and initial ΔεHf(i) when age is set)", help="Requires both Nd and Hf isotope systems.")
    needs_age = do_eps_initial or do_delta
    age_ma = st.number_input("Age (Ma)", min_value=0.0, max_value=4500.0, value=100.0, step=10.0, disabled=not needs_age) if needs_age else None

    if st.button(
        "Calculate selected isotope parameters", type="primary", key="run_isotope_calcs",
        disabled=not any([do_sm_nd, do_lu_hf, do_eps_present, do_eps_initial, do_delta]),
    ):
        result = df.copy()
        failures = []
        completed = []

        if do_sm_nd:
            inputs, problem = numeric_inputs(df, ["Sm", "Nd"])
            if problem:
                failures.append(f"147Sm/144Nd: {problem}")
            else:
                result["147Sm/144Nd"] = calculator.calculate_sm_nd_ratio(inputs)
                completed.append("147Sm/144Nd")
        if do_lu_hf:
            inputs, problem = numeric_inputs(df, ["Lu", "Hf"])
            if problem:
                failures.append(f"176Lu/177Hf: {problem}")
            else:
                result["176Lu/177Hf"] = calculator.calculate_lu_hf_ratio(inputs)
                completed.append("176Lu/177Hf")

        if do_eps_present:
            for label, isotope_column, fn in [
                ("εNd", "143Nd/144Nd", calculator.calculate_epsilon_nd),
                ("εHf", "176Hf/177Hf", calculator.calculate_epsilon_hf),
            ]:
                if isotope_column not in df.columns:
                    failures.append(f"{label}: missing required column {isotope_column}.")
                    continue
                inputs, problem = numeric_inputs(df, [isotope_column])
                if problem:
                    failures.append(f"{label}: {problem}")
                else:
                    result[label] = fn(inputs, initial=False)
                    completed.append(label)

        if do_eps_initial:
            for label, required, fn in [
                ("εNd(i)", ["143Nd/144Nd", "Sm", "Nd"], calculator.calculate_epsilon_nd),
                ("εHf(i)", ["176Hf/177Hf", "Lu", "Hf"], calculator.calculate_epsilon_hf),
            ]:
                inputs, problem = numeric_inputs(df, required)
                if problem:
                    failures.append(f"{label}: {problem}")
                    continue
                ratio_name = "147Sm/144Nd" if label == "εNd(i)" else "176Lu/177Hf"
                ratio_fn = calculator.calculate_sm_nd_ratio if label == "εNd(i)" else calculator.calculate_lu_hf_ratio
                inputs[ratio_name] = ratio_fn(inputs)
                result[label] = fn(inputs, initial=True, age_ma=age_ma)
                completed.append(label)

        if do_delta:
            present_required = ["143Nd/144Nd", "176Hf/177Hf"]
            inputs, problem = numeric_inputs(df, present_required)
            if problem:
                failures.append(f"ΔεHf: {problem}")
            else:
                result["ΔεHf"] = calculator.calculate_delta_epsilon_hf(inputs, initial=False)
                completed.append("ΔεHf")

            initial_required = ["143Nd/144Nd", "176Hf/177Hf", "Sm", "Nd", "Lu", "Hf"]
            inputs, problem = numeric_inputs(df, initial_required)
            if problem:
                st.caption("Initial ΔεHf(i) skipped: " + problem)
            else:
                inputs["147Sm/144Nd"] = calculator.calculate_sm_nd_ratio(inputs)
                inputs["176Lu/177Hf"] = calculator.calculate_lu_hf_ratio(inputs)
                result["ΔεHf(i)"] = calculator.calculate_delta_epsilon_hf(inputs, initial=True, age_ma=age_ma)
                completed.append("ΔεHf(i)")

        if completed:
            save_working_result(result, "Calculated: " + ", ".join(completed) + ".")
        if failures:
            for failure in failures:
                st.warning(failure)

with norm_tab:
    st.subheader("Element normalization")
    st.caption("Normalization creates separate suffixed columns and leaves source measurements intact.")
    ree_elements = ["La", "Ce", "Pr", "Nd", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu"]
    trace_elements = ["Ba", "Th", "U", "Nb", "Ta", "La", "Ce", "Pr", "Nd", "Sr", "Sm", "Zr", "Hf"]
    norm_col1, norm_col2, norm_col3 = st.columns(3)
    normalize_chondrite = norm_col1.checkbox("REE → chondrite", help="Uses available REE columns.")
    normalize_ree_pm = norm_col2.checkbox("REE → primitive mantle", help="Uses available REE columns.")
    normalize_trace_pm = norm_col3.checkbox("Trace elements → primitive mantle", help="Uses available trace element columns.")
    if pyrolite_analyzer.check_availability():
        st.caption("Pyrolite is installed; standard normalization is available for this dataset.")
    else:
        st.caption("Pyrolite is not installed; DataDive’s built-in normalization is available.")

    if st.button(
        "Normalize selected elements", type="primary", key="run_normalization",
        disabled=not any([normalize_chondrite, normalize_ree_pm, normalize_trace_pm]),
    ):
        result = df.copy()
        completed = []
        failures = []
        operations = [
            (normalize_chondrite, "REE → chondrite", ree_elements, calculator.normalize_to_chondrite),
            (normalize_ree_pm, "REE → primitive mantle", ree_elements, calculator.normalize_to_primitive_mantle),
            (normalize_trace_pm, "Trace elements → primitive mantle", trace_elements, calculator.normalize_to_primitive_mantle),
        ]
        for selected, label, candidates, normalize_fn in operations:
            if not selected:
                continue
            present = [column for column in candidates if column in df.columns]
            if not present:
                failures.append(f"{label}: none of its supported element columns are present.")
                continue
            inputs, problem = numeric_inputs(df, present)
            if problem:
                failures.append(f"{label}: {problem}")
                continue
            result = normalize_fn(result, present)
            completed.extend(f"{column} normalized ({label})" for column in present)

        if completed:
            save_working_result(result, f"Normalized {len(completed)} element column(s).")
        if failures:
            for failure in failures:
                st.warning(failure)

if st.session_state.get("processing_source_name") == selected_name and st.session_state.get("processed_data") is not None:
    processed_df = st.session_state.processed_data.copy()
    st.divider()
    st.subheader("Save working result")
    source_token = hashlib.sha1(selected_name.encode("utf-8")).hexdigest()[:10]
    save_mode = st.radio(
        "Save this result as", ["A new dataset", "Replace the selected dataset"],
        horizontal=True, key=f"processing_save_mode_{source_token}",
    )
    if save_mode == "A new dataset":
        output_name = st.text_input(
            "New dataset name", value=f"{selected_name} (processed)",
            key=f"processed_dataset_name_{source_token}",
        )
        confirmed = bool(output_name.strip())
    else:
        st.warning(f"This replaces **{selected_name}** in the shared library.")
        confirmed = st.checkbox(
            f"Replace {selected_name} with this working result",
            key=f"confirm_processed_replace_{source_token}",
        )
        output_name = selected_name

    if st.button("Save result to library", type="primary", key=f"save_processed_dataset_{source_token}", disabled=not confirmed):
        metadata_columns = source_dataset.get("metadata_columns", [])
        if save_mode == "A new dataset":
            saved_name = register_dataset(
                processed_df, output_name.strip(), f"Processed from {selected_name}",
                metadata_columns=metadata_columns,
            )
            st.success(f"Saved **{saved_name}** to the dataset library.")
        else:
            replace_dataset(selected_name, processed_df, metadata_columns=metadata_columns)
            st.session_state.processed_data = processed_df.copy()
            st.success(f"Replaced **{selected_name}** in the dataset library.")

    download_col, _ = st.columns([1, 2])
    with download_col:
        csv = data_processor.export_data(processed_df, "processed_data.csv", "csv")
        st.download_button(
            "Download working result (CSV)", data=csv,
            file_name=f"{selected_name}_processed.csv", mime="text/csv",
        )
    st.dataframe(processed_df.head(12), use_container_width=True, hide_index=True)
else:
    st.info("Run a calculation to create a working result. The selected library dataset remains unchanged until you save or replace it.")
