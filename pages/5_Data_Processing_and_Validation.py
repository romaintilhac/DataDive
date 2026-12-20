"""Calculation-focused processing for a selected library dataset."""

import hashlib

import pandas as pd
import streamlit as st
from utils.plot_formatting import render_dataframe

from utils.calculations import GeochemicalCalculator
from utils.data_processing import DataProcessor
from utils.dataset_registry import (
    activate_main_dataset,
    ensure_dataset_registry,
    register_dataset,
    replace_dataset,
)
from utils.data_status_ui import render_current_data_status
from utils.dataset_library_ui import export_dataset_bytes, render_dataset_library
from utils.navigation import render_page_intro, render_section_description, render_sidebar_navigation
from utils.pyrolite_integration import PyroliteAnalyzer
from utils.quality_checks import build_quality_flags
from utils.name_prompt import render_name_prompt, request_name_prompt


render_sidebar_navigation()

st.title("5. Data processing and validation")
render_page_intro("Clean and curate datasets, perform calculations or normalizations.")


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


def save_working_result(result: pd.DataFrame, message: str):
    st.session_state.processed_data = result
    st.session_state.processing_source_name = selected_name
    st.session_state.analysis_data = None
    st.session_state.pop("quality_review_result", None)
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

with st.expander("Optional data quality review · flags only", expanded=False):
    st.markdown(
        "Inspired by **GeoChem Studio**’s geochemical QA/QC tools and laboratory checks "
        "([source](https://www.spatialtechsolutions.com/products/geochem-scientist/)). "
        "Choose checks that suit this dataset. DataDive only reports flags here; it does not "
        "change, remove, or correct any values."
    )
    numeric_fields = df.select_dtypes(include="number").columns.tolist()
    all_fields = [str(column) for column in df.columns]
    total_fields = st.multiselect(
        "Fields to sum for a configurable total check", numeric_fields, default=[],
        help="Select only analytes that belong in the total. The range is user supplied and is not a universal acceptance threshold.",
    )
    total_bounds = None
    if total_fields:
        low_col, high_col = st.columns(2)
        with low_col:
            total_low = st.number_input("Flag totals below", value=90.0, key="qc_total_low")
        with high_col:
            total_high = st.number_input("or above", value=110.0, key="qc_total_high")
        if total_low < total_high:
            total_bounds = (total_low, total_high)
        else:
            st.warning("The lower bound must be smaller than the upper bound.")
    negative_fields = st.multiselect(
        "Fields where negative values should be reviewed", numeric_fields, default=[],
        help="Negative values may be valid for some derived variables; choose fields deliberately.",
    )
    identifier_options = ["None"] + [column for column in source_dataset.get("metadata_columns", []) if column in df.columns]
    duplicate_id = st.selectbox("Repeated identifier check", identifier_options, key="qc_duplicate_id")
    unit_options = ["None"] + all_fields
    units_field = st.selectbox("Missing unit-label check", unit_options, key="qc_units_field")
    detection_text = st.text_input(
        "Detection-limit tokens to flag (comma separated)", value="<",
        help="Flags cells containing any listed text, for example values reported as <0.1. No substitution is made.",
    )
    if st.button("Run selected checks", key="run_quality_review"):
        tokens = [token.strip() for token in detection_text.split(",") if token.strip()]
        flags = build_quality_flags(
            df,
            total_columns=total_fields,
            total_bounds=total_bounds,
            negative_columns=negative_fields,
            duplicate_column=None if duplicate_id == "None" else duplicate_id,
            unit_column=None if units_field == "None" else units_field,
            detection_tokens=tokens,
        )
        st.session_state["quality_review_result"] = {
            "dataset": selected_name,
            "flags": flags,
            "row_count": len(df),
        }
    report = st.session_state.get("quality_review_result")
    if report and report.get("dataset") == selected_name and report.get("row_count") == len(df):
        flags = report["flags"]
        if flags.empty:
            st.success("No selected checks produced flags. This does not certify the dataset as error-free.")
        else:
            st.warning(f"{len(flags):,} review flag(s) across {flags['Row'].nunique():,} row(s). Original data is unchanged.")
            render_dataframe(flags, width="stretch", hide_index=True)
            with st.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center", gap="small"):
                flags_export_format = st.selectbox(
                    "Export format", ["CSV", "Excel"], key="quality_flags_export_format",
                    label_visibility="collapsed", width=110,
                )
                flags_data, flags_ext, flags_mime = export_dataset_bytes(flags, flags_export_format)
                st.download_button(
                    "Export", flags_data,
                    file_name=f"datadive_quality_flags.{flags_ext}", mime=flags_mime,
                    key="download_qc_flags", width=110,
                )
    elif report and report.get("dataset") == selected_name:
        st.info("The working data row count changed after this report. Run the selected checks again to refresh the flags.")

st.header("Clean working result")
render_section_description("Cleaning affects the current working result. Save it as a new library dataset or replace the source below when ready.")
with st.container(border=True):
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
        fill_numeric = st.checkbox(
            "Fill missing values in selected numeric columns",
            value=False,
            key="processing_fill_numeric_enabled",
        )
        if fill_numeric:
            fill_columns = st.multiselect(
                "Numeric columns to fill",
                numeric_columns,
                default=[],
                key="processing_fill_numeric_columns",
            )
            fill_strategy = st.selectbox(
                "Fill value",
                [
                    "Median", "Mean (average)", "Zero",
                    "Custom value for all selected columns",
                    "Custom value per column", "Leave as NA",
                ],
                key="processing_fill_numeric_strategy",
                help="The fill applies only to selected columns and only where values are missing.",
            )
            custom_fill_values = {}
            custom_fill_all = None
            if fill_strategy == "Custom value for all selected columns":
                custom_fill_all = st.number_input(
                    "Custom fill value for all selected columns",
                    value=0.0,
                    key="processing_custom_fill_all",
                )
            elif fill_strategy == "Custom value per column":
                for column in fill_columns:
                    custom_fill_values[column] = st.number_input(
                        f"Fill value for {column}",
                        value=0.0,
                        key=f"processing_custom_fill_{column}",
                    )
        else:
            fill_columns = []
            fill_strategy = "Leave as NA"
            custom_fill_values = {}
        render_section_description("Text and metadata columns are never changed by this numeric fill task.")
    if st.button("Apply selected cleaning", key="clean_working_result", type="primary"):
        cleaned = df.copy()
        if drop_empty_rows:
            cleaned = cleaned.dropna(how="all")
        if drop_empty_columns:
            cleaned = cleaned.dropna(axis=1, how="all")
        if sample_key != "Keep all rows":
            cleaned = cleaned.drop_duplicates(subset=[sample_key], keep="first")
        if fill_numeric and fill_strategy != "Leave as NA":
            for column in fill_columns:
                if column not in cleaned.columns:
                    continue
                if fill_strategy == "Median":
                    fill_value = cleaned[column].median()
                elif fill_strategy == "Mean (average)":
                    fill_value = cleaned[column].mean()
                elif fill_strategy == "Zero":
                    fill_value = 0
                elif fill_strategy == "Custom value for all selected columns":
                    fill_value = custom_fill_all
                else:
                    fill_value = custom_fill_values[column]
                if pd.notna(fill_value):
                    cleaned[column] = cleaned[column].fillna(fill_value)
        save_working_result(cleaned, f"Working result updated: {len(cleaned):,} rows.")
        st.rerun()

st.header("Calculations and normalization")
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

    ree_columns = [c for c in ["La", "Ce", "Pr", "Nd", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu"] if c in df.columns]
    ratio_requirements = {
        "La/Yb": ["La", "Yb"], "La/Sm": ["La", "Sm"], "Gd/Yb": ["Gd", "Yb"],
        "Th/U": ["Th", "U"], "Nb/Ta": ["Nb", "Ta"], "Zr/Hf": ["Zr", "Hf"],
        "(Sr/Nd)PM": ["Sr", "Nd"], "(Ba/La)PM": ["Ba", "La"],
    }
    available_pairs = {
        name: columns for name, columns in ratio_requirements.items()
        if all(column in df.columns for column in columns)
    }
    requested_outputs = []
    if do_mg and all(column in df.columns for column in ["MgO", "FeO"]):
        requested_outputs.append("Mg#")
    if do_sum_ree and ree_columns:
        requested_outputs.append("ΣREE")
    if do_eu and all(column in df.columns for column in ["Eu", "Sm", "Gd"]):
        requested_outputs.append("Eu/Eu*")
    if do_ratios:
        requested_outputs.extend(available_pairs)
    existing_outputs = [column for column in requested_outputs if column in df.columns]
    collision_action = ""
    if existing_outputs:
        st.warning("These calculated column names already exist: " + ", ".join(existing_outputs) + ".")
        collision_action = st.selectbox(
            "How should this calculation handle the existing columns?",
            ["Choose an action", "Replace existing columns", "Create new columns with (calculated)", "Cancel calculation"],
            key="basic_calculation_collision_action",
            help="Creating new columns preserves the existing values. A numbered suffix is used if the calculated name already exists too.",
        )

    def output_column_name(name):
        if name not in existing_outputs:
            return name
        if collision_action == "Create new columns with (calculated)":
            candidate = f"{name} (calculated)"
            suffix = 2
            while candidate in df.columns:
                candidate = f"{name} (calculated {suffix})"
                suffix += 1
            return candidate
        return name

    def store_calculation(result_frame, name, values):
        output_name = output_column_name(name)
        result_frame[output_name] = values
        return output_name

    collision_unresolved = bool(existing_outputs) and collision_action in ("", "Choose an action", "Cancel calculation")
    if st.button("Calculate selected basic parameters", type="primary", key="run_basic_calcs", disabled=not any([do_mg, do_sum_ree, do_eu, do_ratios]) or collision_unresolved):
        result = df.copy()
        failures = []
        completed = []

        if do_mg:
            inputs, problem = numeric_inputs(df, ["MgO", "FeO"])
            if problem:
                failures.append(f"Mg#: {problem}")
            else:
                completed.append(store_calculation(result, "Mg#", calculator.calculate_mg_number(inputs)))

        if do_sum_ree:
            if not ree_columns:
                failures.append("ΣREE: no REE measurement columns are present.")
            else:
                inputs, problem = numeric_inputs(df, ree_columns)
                if problem:
                    failures.append(f"ΣREE: {problem}")
                else:
                    completed.append(store_calculation(result, "ΣREE", calculator.calculate_sum_ree(inputs)))

        if do_eu:
            inputs, problem = numeric_inputs(df, ["Eu", "Sm", "Gd"])
            if problem:
                failures.append(f"Eu anomaly: {problem}")
            else:
                completed.append(store_calculation(result, "Eu/Eu*", calculator.calculate_eu_anomaly(inputs)))

        if do_ratios:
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
                    completed.extend(store_calculation(result, name, calculated[name]) for name in produced)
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
    render_section_description("Normalization creates separate suffixed columns and leaves source measurements intact.")
    ree_elements = ["La", "Ce", "Pr", "Nd", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu"]
    trace_elements = ["Ba", "Th", "U", "Nb", "Ta", "La", "Ce", "Pr", "Nd", "Sr", "Sm", "Zr", "Hf"]
    norm_col1, norm_col2, norm_col3 = st.columns(3)
    normalize_chondrite = norm_col1.checkbox("REE → chondrite", help="Uses available REE columns.")
    normalize_ree_pm = norm_col2.checkbox("REE → primitive mantle", help="Uses available REE columns.")
    normalize_trace_pm = norm_col3.checkbox("Trace elements → primitive mantle", help="Uses available trace element columns.")
    if pyrolite_analyzer.check_availability():
        render_section_description("Pyrolite is installed; standard normalization is available for this dataset.")
    else:
        render_section_description("Pyrolite is not installed; DataDive’s built-in normalization is available.")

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

has_working_result = (
    st.session_state.get("processing_source_name") == selected_name
    and st.session_state.get("processed_data") is not None
)
processed_df = (
    st.session_state.processed_data.copy()
    if has_working_result else df.copy()
)

st.divider()
render_current_data_status(processed_df)
with st.expander("Preview current working dataset", expanded=True):
    render_dataframe(processed_df.head(30), width="stretch", hide_index=True)

if has_working_result:
    st.subheader("Save working result")
    source_token = hashlib.sha1(selected_name.encode("utf-8")).hexdigest()[:10]
    save_mode = st.radio(
        "Save this result as", ["A new dataset", "Replace the selected dataset"],
        horizontal=True, key=f"processing_save_mode_{source_token}",
    )
    if save_mode == "A new dataset":
        output_name = f"{selected_name} (processed)"
        confirmed = True
    else:
        st.warning(f"This replaces **{selected_name}** in the shared library.")
        confirmed = st.checkbox(
            f"Replace {selected_name} with this working result",
            key=f"confirm_processed_replace_{source_token}",
        )
        output_name = selected_name

    save_col, download_col = st.columns(2)
    with save_col:
        save_clicked = st.button(
            "Save result", type="primary", key=f"save_processed_dataset_{source_token}",
            disabled=not confirmed, width="stretch",
        )
        if save_clicked and save_mode == "A new dataset":
            request_name_prompt(f"processed_{source_token}", output_name)
        elif save_clicked:
            metadata_columns = source_dataset.get("metadata_columns", [])
            replace_dataset(selected_name, processed_df, metadata_columns=metadata_columns)
            st.session_state.processed_data = processed_df.copy()
            st.success(f"Replaced **{selected_name}** in the dataset library.")

        def save_processed(name):
            saved_name = register_dataset(processed_df, name, f"Processed from {selected_name}", metadata_columns=source_dataset.get("metadata_columns", []))
            return f"Saved **{saved_name}** to the dataset library."

        notice = render_name_prompt(f"processed_{source_token}", title="Save processed dataset", label="Dataset name", default_name=output_name, on_submit=save_processed)
        if notice:
            st.success(notice)

    with download_col:
        with st.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center", gap="small"):
            processed_export_format = st.selectbox(
                "Export format", ["CSV", "Excel"],
                key=f"processed_export_format_{hashlib.sha1(selected_name.encode()).hexdigest()[:10]}",
                label_visibility="collapsed", width=110,
            )
            processed_data, processed_ext, processed_mime = export_dataset_bytes(processed_df, processed_export_format)
            st.download_button(
                "Export", data=processed_data,
                file_name=f"{selected_name}_processed.{processed_ext}", mime=processed_mime,
                width=110,
            )
else:
    st.info("Run a calculation to create a working result. The selected library dataset remains unchanged until you save or replace it.")

render_dataset_library()
