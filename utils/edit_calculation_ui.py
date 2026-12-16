"""Broad, data-aware calculation controls for the Edit datasets workspace."""

import ast
import hashlib
import operator

import numpy as np
import pandas as pd
import streamlit as st

from utils.calculations import GeochemicalCalculator
from utils.data_processing import DataProcessor
from utils.constants import (
    ABUNDANCE_144ND,
    ABUNDANCE_147SM,
    ABUNDANCE_176LU,
    ABUNDANCE_177HF,
    ATOMIC_MASSES,
    CHONDRITE_VALUES,
    CHUR_143ND_144ND,
    CHUR_147SM_144ND,
    CHUR_176HF_177HF,
    CHUR_176LU_177HF,
    DM_143ND_144ND,
    DM_147SM_144ND,
    DM_176HF_177HF,
    DM_176LU_177HF,
    HFND_ARRAY_A,
    HFND_ARRAY_B,
    ISOTOPE_ABUNDANCES,
    LAMBDA_147SM,
    LAMBDA_176LU,
    LAMBDA_87RB,
    MOLECULAR_WEIGHTS,
    PRIMITIVE_MANTLE_VALUES,
)
from utils.navigation import render_section_description
from utils.pyrolite_integration import PyroliteAnalyzer


REE_ELEMENTS = ["La", "Ce", "Pr", "Nd", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu"]

# These are concentration or oxide ratios. The output is the direct ratio of
# the supplied values; the input units therefore need to be compatible.
ELEMENT_RATIO_GROUPS = {
    "REE and rare earths": [
        ("La/Yb", "La", "Yb"), ("La/Sm", "La", "Sm"),
        ("La/Lu", "La", "Lu"), ("Ce/Yb", "Ce", "Yb"),
        ("Sm/Nd", "Sm", "Nd"), ("Sm/Yb", "Sm", "Yb"),
        ("Gd/Yb", "Gd", "Yb"), ("Gd/Lu", "Gd", "Lu"),
        ("Dy/Yb", "Dy", "Yb"), ("Tb/Yb", "Tb", "Yb"),
    ],
    "Large ion lithophile and fluid-mobile elements": [
        ("Rb/Sr", "Rb", "Sr"), ("Ba/Rb", "Ba", "Rb"),
        ("Ba/Sr", "Ba", "Sr"), ("Ba/La", "Ba", "La"),
        ("Ba/Nb", "Ba", "Nb"), ("Ba/Th", "Ba", "Th"),
        ("Rb/Cs", "Rb", "Cs"), ("K/Rb", "K", "Rb"),
        ("K/Ba", "K", "Ba"), ("Sr/Nd", "Sr", "Nd"),
        ("Cs/Rb", "Cs", "Rb"), ("Pb/Ce", "Pb", "Ce"),
        ("Ce/Pb", "Ce", "Pb"),
    ],
    "High field strength and other incompatible elements": [
        ("Nb/Ta", "Nb", "Ta"), ("Zr/Hf", "Zr", "Hf"),
        ("Zr/Y", "Zr", "Y"), ("Nb/Y", "Nb", "Y"),
        ("Nb/U", "Nb", "U"), ("Th/U", "Th", "U"),
        ("Th/Nb", "Th", "Nb"), ("U/Nb", "U", "Nb"),
        ("La/Nb", "La", "Nb"), ("Th/Yb", "Th", "Yb"),
        ("Nb/Yb", "Nb", "Yb"), ("Sr/Y", "Sr", "Y"),
        ("Ti/Y", "Ti", "Y"), ("Ti/V", "Ti", "V"),
    ],
    "Transition metals and compatible elements": [
        ("Cr/Ni", "Cr", "Ni"), ("Ni/Co", "Ni", "Co"),
        ("Ni/Cr", "Ni", "Cr"), ("V/Sc", "V", "Sc"),
        ("Sc/Yb", "Sc", "Yb"), ("Co/Ni", "Co", "Ni"),
        ("Cu/Zn", "Cu", "Zn"), ("Ni/MgO", "Ni", "MgO"),
    ],
    "Major oxides and alkalis": [
        ("K2O/Na2O", "K2O", "Na2O"), ("FeO/MgO", "FeO", "MgO"),
        ("FeOt/MgO", "FeOt", "MgO"), ("CaO/Al2O3", "CaO", "Al2O3"),
        ("TiO2/Al2O3", "TiO2", "Al2O3"), ("MgO/SiO2", "MgO", "SiO2"),
    ],
}
ELEMENT_RATIOS = {
    label: (numerator, denominator)
    for group in ELEMENT_RATIO_GROUPS.values()
    for label, numerator, denominator in group
}

PARENT_DAUGHTER_SYSTEMS = {
    "147Sm/144Nd": {
        "parent": "Sm", "daughter": "Nd", "parent_mass": "Sm",
        "daughter_mass": "Nd", "parent_abundance": ABUNDANCE_147SM,
        "daughter_abundance": ABUNDANCE_144ND, "lambda": LAMBDA_147SM,
    },
    "176Lu/177Hf": {
        "parent": "Lu", "daughter": "Hf", "parent_mass": "Lu",
        "daughter_mass": "Hf", "parent_abundance": ABUNDANCE_176LU,
        "daughter_abundance": ABUNDANCE_177HF, "lambda": LAMBDA_176LU,
    },
    "87Rb/86Sr": {
        "parent": "Rb", "daughter": "Sr", "parent_mass": "Rb",
        "daughter_mass": "Sr", "parent_abundance": ISOTOPE_ABUNDANCES["Rb_87"],
        "daughter_abundance": ISOTOPE_ABUNDANCES["Sr_86"], "lambda": LAMBDA_87RB,
    },
}


def _numeric_columns(frame: pd.DataFrame) -> list[str]:
    return [column for column in frame if pd.api.types.is_numeric_dtype(frame[column])]


def _numeric_inputs(frame: pd.DataFrame, required: list[str]):
    missing = [column for column in required if column not in frame.columns]
    if missing:
        return None, f"Missing required input column(s): {', '.join(missing)}."
    result = frame.copy()
    invalid, empty = [], []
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


def _formula_value(formula: str, frame: pd.DataFrame):
    """Evaluate a deliberately small arithmetic language over dataframe columns."""
    binary = {
        ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
    }
    unary = {ast.UAdd: operator.pos, ast.USub: operator.neg}
    functions = {
        "abs": np.abs, "sqrt": np.sqrt, "log": np.log, "ln": np.log,
        "log10": np.log10, "exp": np.exp,
    }

    def visit(node):
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.Name):
            if node.id not in frame.columns:
                raise ValueError(f"Unknown column {node.id!r}. Use col(\"column name\") for names with spaces or symbols.")
            values, problem = _numeric_inputs(frame, [node.id])
            if problem:
                raise ValueError(problem)
            return values[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in binary:
            return binary[type(node.op)](visit(node.left), visit(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in unary:
            return unary[type(node.op)](visit(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            name = node.func.id
            if name == "col" and len(node.args) == 1 and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                column = node.args[0].value
                if column not in frame.columns:
                    raise ValueError(f"Unknown column {column!r}.")
                values, problem = _numeric_inputs(frame, [column])
                if problem:
                    raise ValueError(problem)
                return values[column]
            if name in functions and len(node.args) == 1:
                return functions[name](visit(node.args[0]))
        raise ValueError("Use numeric columns, parentheses, +, −, ×, ÷, powers, and abs/sqrt/log/ln/log10/exp.")

    try:
        tree = ast.parse(formula, mode="eval")
    except SyntaxError as exc:
        raise ValueError("Check the formula syntax and parentheses.") from exc
    value = visit(tree)
    if np.isscalar(value):
        value = pd.Series(value, index=frame.index)
    elif not isinstance(value, pd.Series):
        value = pd.Series(value, index=frame.index)
    value = pd.to_numeric(value, errors="coerce").replace([np.inf, -np.inf], np.nan)
    return value


def _ratio(series_num: pd.Series, series_den: pd.Series) -> pd.Series:
    denominator = pd.to_numeric(series_den, errors="coerce").replace(0, np.nan)
    return pd.to_numeric(series_num, errors="coerce") / denominator


def _parent_daughter_ratio(frame: pd.DataFrame, system: dict) -> pd.Series:
    parent = pd.to_numeric(frame[system["parent"]], errors="coerce")
    daughter = pd.to_numeric(frame[system["daughter"]], errors="coerce")
    parent_atoms = parent / ATOMIC_MASSES[system["parent_mass"]] * system["parent_abundance"]
    daughter_atoms = daughter / ATOMIC_MASSES[system["daughter_mass"]] * system["daughter_abundance"]
    return _ratio(parent_atoms, daughter_atoms)


def _mapping_hint():
    st.info(
        "The measurement may be present under a different column name. Map it to the expected geochemical field before calculating."
    )
    st.page_link("pages/4_Data_Mapping.py", label="Open Data mapping", icon="🧭")


def render_edit_calculations(frame: pd.DataFrame, *, source_name: str, source: str, metadata_columns: list[str]):
    """Render elemental, isotope, normalization, and custom formula calculations."""
    calculator = st.session_state.setdefault("manage_edit_calculator", GeochemicalCalculator())
    pyrolite = st.session_state.setdefault("manage_edit_pyrolite_analyzer", PyroliteAnalyzer())
    numeric = _numeric_columns(frame)
    st.subheader("Calculations")
    st.warning("Under development: calculation and normalization features are still evolving, and available methods and outputs may change.")
    element_tab, isotope_tab, norm_tab, formula_tab = st.tabs(
        ["Elemental calculations", "Isotopic calculations", "Normalizations", "Custom formula"]
    )

    with element_tab:
        iron_bases = []
        if "FeOt" in frame.columns:
            iron_bases.append("FeOt")
        if "FeO" in frame.columns:
            iron_bases.append("FeO")
        if "FeO" in frame.columns and "Fe2O3" in frame.columns:
            iron_bases.append("FeO + Fe2O3")
        selected_ratios_by_group = {}
        do_mg = do_fe = do_sum_ree = do_a_nk = do_a_cnk = do_mali = do_eu = do_ce = False
        iron_basis = iron_bases[0] if iron_bases else "No iron column available"
        for group, definitions in ELEMENT_RATIO_GROUPS.items():
            with st.expander(group, expanded=group == "REE and rare earths"):
                if group == "REE and rare earths":
                    st.markdown("**Whole-rock REE indices**")
                    ree_index_cols = st.columns(3)
                    do_sum_ree = ree_index_cols[0].checkbox(
                        "ΣREE", key="manage_calc_sum_ree",
                        help="Sum of the available rare-earth element concentrations.",
                    )
                    do_eu = ree_index_cols[1].checkbox(
                        "Eu/Eu*", key="manage_calc_eu",
                        help="Chondrite-normalized Eu / √(SmN × GdN).",
                    )
                    do_ce = ree_index_cols[2].checkbox(
                        "Ce/Ce*", key="manage_calc_ce",
                        help="Chondrite-normalized Ce / √(LaN × PrN).",
                    )
                elif group == "Major oxides and alkalis":
                    st.markdown("**Whole-rock indices**")
                    index_cols = st.columns(2)
                    do_mg = index_cols[0].checkbox("Mg#", key="manage_calc_mg", help="Molar Mg/(Mg + Fe) × 100.")
                    do_fe = index_cols[1].checkbox("Fe#", key="manage_calc_fe", help="Molar Fe/(Fe + Mg) × 100.")
                    iron_basis = st.selectbox(
                        "Iron basis for Mg# / Fe#", iron_bases or ["No iron column available"],
                        key="manage_calc_iron_basis", disabled=not iron_bases,
                        help="Fe# and Mg# are calculated from molar proportions. FeO + Fe2O3 counts two Fe cations per Fe2O3 molecule.",
                    )
                    more_index_cols = st.columns(3)
                    do_a_nk = more_index_cols[0].checkbox("A/NK", key="manage_calc_a_nk", help="Molar Al2O3/(Na2O + K2O).")
                    do_a_cnk = more_index_cols[1].checkbox("A/CNK", key="manage_calc_a_cnk", help="Molar Al2O3/(CaO + Na2O + K2O).")
                    do_mali = more_index_cols[2].checkbox("MALI", key="manage_calc_mali", help="Na2O + K2O − CaO by weight.")
                st.markdown("**Element ratios**")
                labels = [label for label, _, _ in definitions]
                selected_ratios_by_group[group] = st.multiselect(
                    "Select ratios", labels, key=f"manage_element_ratios_{hashlib.sha1(group.encode()).hexdigest()[:8]}",
                    help="These are direct concentration or oxide ratios. Check that the input columns use compatible units.",
                    label_visibility="collapsed",
                )
        selected_ratios = [name for values in selected_ratios_by_group.values() for name in values]
        ratio_missing = {
            name: [column for column in ELEMENT_RATIOS[name] if column not in frame.columns]
            for name in selected_ratios
        }
        ratio_missing = {name: columns for name, columns in ratio_missing.items() if columns}
        for name, missing in ratio_missing.items():
            st.error(f"Cannot calculate {name}: missing input column(s) {', '.join(missing)}.")
        index_requirements = {
            "Mg#": ["MgO", *( ["FeOt"] if iron_basis == "FeOt" else ["FeO", "Fe2O3"] if iron_basis == "FeO + Fe2O3" else ["FeO"] )],
            "Fe#": ["MgO", *( ["FeOt"] if iron_basis == "FeOt" else ["FeO", "Fe2O3"] if iron_basis == "FeO + Fe2O3" else ["FeO"] )],
            "ΣREE": [column for column in REE_ELEMENTS if column in frame.columns],
            "A/NK": ["Al2O3", "Na2O", "K2O"],
            "A/CNK": ["Al2O3", "CaO", "Na2O", "K2O"],
            "MALI": ["Na2O", "K2O", "CaO"],
            "Eu/Eu*": ["Eu", "Sm", "Gd"],
            "Ce/Ce*": ["Ce", "La", "Pr"],
        }
        selected_indices = [
            name for name, chosen in [("Mg#", do_mg), ("Fe#", do_fe), ("ΣREE", do_sum_ree),
                                      ("A/NK", do_a_nk), ("A/CNK", do_a_cnk), ("MALI", do_mali),
                                      ("Eu/Eu*", do_eu), ("Ce/Ce*", do_ce)] if chosen
        ]
        index_missing = {
            name: [column for column in index_requirements[name] if column not in frame.columns]
            for name in selected_indices
        }
        if do_sum_ree and not any(column in frame.columns for column in REE_ELEMENTS):
            index_missing["ΣREE"] = ["at least one REE input column"]
        index_missing = {name: columns for name, columns in index_missing.items() if columns}
        for name, missing in index_missing.items():
            st.error(f"Cannot calculate {name}: missing input column(s) {', '.join(missing)}.")
        if ratio_missing or index_missing:
            _mapping_hint()

    with isotope_tab:
        st.markdown("**Parent/daughter ratios from elemental concentrations**")
        selected_parent_ratios = st.multiselect(
            "Select isotope ratios", list(PARENT_DAUGHTER_SYSTEMS), key="manage_parent_daughter_ratios",
            help="Calculates isotope atom ratios from elemental mass concentrations, atomic masses, and natural isotope abundances.",
        )
        parent_missing = {
            label: [column for column in (system["parent"], system["daughter"]) if column not in frame.columns]
            for label, system in PARENT_DAUGHTER_SYSTEMS.items() if label in selected_parent_ratios
        }
        parent_missing = {name: columns for name, columns in parent_missing.items() if columns}
        for name, missing in parent_missing.items():
            st.error(f"Cannot calculate {name}: missing elemental input column(s) {', '.join(missing)}.")
        if parent_missing:
            _mapping_hint()

        with st.expander("Calculate a measured isotope ratio", expanded=False):
            isotope_ratio_on = st.checkbox("Calculate numerator / denominator", key="manage_measured_isotope_ratio")
            isotope_pair_col1, isotope_pair_col2 = st.columns(2)
            isotope_num = isotope_pair_col1.selectbox("Numerator column", numeric or ["No numeric columns"], key="manage_isotope_num", disabled=not numeric)
            isotope_den = isotope_pair_col2.selectbox("Denominator column", numeric or ["No numeric columns"], key="manage_isotope_den", disabled=not numeric)
            isotope_ratio_name = st.text_input("Output name", value="Isotope ratio", key="manage_isotope_ratio_name")
            render_section_description("Use for measured isotope abundances or intensities stored in separate columns. For a known isotope system, label the output with numerator and denominator isotope numbers.")

        with st.expander("Calculate δ or ε notation", expanded=False):
            deviation_on = st.checkbox("Calculate relative isotope deviation", key="manage_isotope_deviation")
            isotope_ratio_columns = [column for column in numeric if "/" in str(column) or "δ" in str(column) or "ε" in str(column)] or numeric
            deviation_col1, deviation_col2 = st.columns(2)
            isotope_value = deviation_col1.selectbox("Measured ratio column", isotope_ratio_columns or ["No numeric columns"], key="manage_isotope_value", disabled=not isotope_ratio_columns)
            deviation_scale = deviation_col2.selectbox("Output scale", ["δ (‰)", "ε (×10,000)"], key="manage_isotope_scale")
            reference_ratio = st.number_input("Reference ratio", min_value=0.0, value=1.0, format="%.10g", key="manage_isotope_reference")
            deviation_name = st.text_input("Output name", value="δ value", key="manage_isotope_deviation_name")
            render_section_description("δ = (Rsample/Rstandard − 1) × 1,000; ε = (Rsample/Rreference − 1) × 10,000. Enter the standard or reference ratio appropriate to the isotope system.")

        with st.expander("Age correction and model ages", expanded=False):
            do_initial_ratio = st.checkbox("Calculate an initial isotope ratio", key="manage_initial_ratio_on")
            age_ratio_col1, age_ratio_col2 = st.columns(2)
            measured_ratio_col = age_ratio_col1.selectbox("Measured daughter isotope ratio", numeric or ["No numeric columns"], key="manage_initial_measured", disabled=not numeric)
            parent_ratio_col = age_ratio_col2.selectbox("Parent/daughter isotope ratio", numeric or ["No numeric columns"], key="manage_initial_parent", disabled=not numeric)
            age_controls = st.columns(3)
            age_lambda = age_controls[0].number_input("Decay constant λ (yr⁻¹)", min_value=0.0, value=float(LAMBDA_147SM), format="%.6g", key="manage_initial_lambda")
            age_ma = age_controls[1].number_input("Age (Ma)", min_value=0.0, max_value=4500.0, value=100.0, step=1.0, key="manage_initial_age")
            initial_name = st.text_input("Initial ratio output name", value="Initial isotope ratio", key="manage_initial_name")
            do_model_age = st.checkbox("Calculate a single-stage model age", key="manage_model_age_on")
            model_cols = st.columns(2)
            model_ratio_col = model_cols[0].selectbox("Sample present-day ratio", numeric or ["No numeric columns"], key="manage_model_ratio", disabled=not numeric)
            model_parent_col = model_cols[1].selectbox("Sample parent/daughter ratio", numeric or ["No numeric columns"], key="manage_model_parent", disabled=not numeric)
            model_params = st.columns(3)
            model_ref_ratio = model_params[0].number_input("Reservoir present-day ratio", value=0.0, format="%.10g", key="manage_model_ref_ratio")
            model_ref_parent = model_params[1].number_input("Reservoir parent/daughter ratio", value=0.0, format="%.10g", key="manage_model_ref_parent")
            model_lambda = model_params[2].number_input("Model λ (yr⁻¹)", min_value=0.0, value=float(LAMBDA_147SM), format="%.6g", key="manage_model_lambda")
            model_name = st.text_input("Model age output name", value="Single-stage model age (Ma)", key="manage_model_name")
            render_section_description("Initial ratios use Ri = Rpresent − P/D × (exp(λt) − 1), with age in Ma and λ in yr⁻¹. A single-stage model age uses the explicitly entered reservoir values.")

        st.markdown("**Common radiogenic-isotope indices**")
        epsilon_cols = st.columns(3)
        do_eps_nd = epsilon_cols[0].checkbox("εNd", key="manage_eps_nd")
        do_eps_hf = epsilon_cols[1].checkbox("εHf", key="manage_eps_hf")
        do_delta_hf = epsilon_cols[2].checkbox("ΔεHf", key="manage_delta_hf")
        do_initial_epsilon = st.checkbox("Also calculate initial εNd(i), εHf(i), and ΔεHf(i)", key="manage_initial_epsilon")
        epsilon_age = st.number_input("Isotope age (Ma)", min_value=0.0, max_value=4500.0, value=100.0, step=1.0, key="manage_epsilon_age", disabled=not do_initial_epsilon)
        isotope_requirements = {}
        if do_eps_nd:
            isotope_requirements["εNd"] = ["143Nd/144Nd"]
        if do_eps_hf or do_delta_hf:
            isotope_requirements["εHf"] = ["176Hf/177Hf"]
        if do_delta_hf:
            isotope_requirements["ΔεHf"] = ["143Nd/144Nd", "176Hf/177Hf"]
        if do_initial_epsilon:
            isotope_requirements.update({
                "εNd(i)": ["143Nd/144Nd", "Sm", "Nd"],
                "εHf(i)": ["176Hf/177Hf", "Lu", "Hf"],
                "ΔεHf(i)": ["143Nd/144Nd", "176Hf/177Hf", "Sm", "Nd", "Lu", "Hf"],
            })
        isotope_missing = {
            name: [column for column in columns if column not in frame.columns]
            for name, columns in isotope_requirements.items()
        }
        isotope_missing = {name: columns for name, columns in isotope_missing.items() if columns}
        for name, missing in isotope_missing.items():
            st.error(f"Cannot calculate {name}: missing input column(s) {', '.join(missing)}.")
        if isotope_missing:
            _mapping_hint()

    with norm_tab:
        st.markdown("**Normalize selected elements to a reference composition**")
        built_in_refs = ["Chondrite (built-in)", "Primitive mantle (built-in)"]
        reference_names = pyrolite.reference_composition_names() if pyrolite.check_availability() else []
        reference_options = list(dict.fromkeys([*built_in_refs, *reference_names]))
        do_normalize = st.checkbox("Apply normalization", key="manage_apply_normalization")
        normalization_reference = st.selectbox("Reference composition", reference_options, key="manage_normalization_reference")
        default_elements = [column for column in [*REE_ELEMENTS, "Ba", "Th", "U", "Nb", "Ta", "Sr", "Zr", "Hf", "Rb", "Cs", "Pb", "Y"] if column in numeric]
        selected_elements = st.multiselect("Elements to normalize", numeric, default=default_elements, key="manage_normalization_elements", disabled=not do_normalize)
        render_section_description("The reference values and sample concentrations must use compatible units. Normalized columns are added while the source columns are preserved.")
        norm_ratio_options = [
            name for name, (num, den) in ELEMENT_RATIOS.items()
            if num in selected_elements and den in selected_elements
        ]
        selected_norm_ratios = st.multiselect(
            "Normalized ratios to calculate", norm_ratio_options,
            key="manage_normalized_ratios",
            disabled=not do_normalize,
            help="Calculates ratios from the normalized element columns for the selected reference.",
        )
        normalization_missing = do_normalize and not selected_elements
        if normalization_missing:
            st.error("Select at least one numeric element column to normalize.")
        if not reference_names and normalization_reference not in built_in_refs:
            st.info("Pyrolite is unavailable; only the built-in chondrite and primitive-mantle references can be used.")

    with formula_tab:
        st.markdown("**Enter a formula for a derived column**")
        formula_name = st.text_input("Output name", value="Custom calculation", key="manage_custom_formula_name")
        formula = st.text_input(
            "Formula", value="", key="manage_custom_formula",
            placeholder='La / Yb  or  col("87Sr/86Sr") / col("86Sr")',
            help="Use column names, arithmetic operators, powers, and abs/sqrt/log/ln/log10/exp. Use col(\"column name\") for columns with spaces or symbols.",
        )
        st.info("Formulas are evaluated row by row. This field does not run Python code; it only accepts arithmetic and the listed functions.")

    selected_options = (
        do_mg, do_fe, iron_basis, do_sum_ree, do_a_nk, do_a_cnk, do_mali, do_eu, do_ce,
        tuple(selected_ratios), tuple(selected_parent_ratios), isotope_ratio_on,
        isotope_num, isotope_den, isotope_ratio_name, deviation_on, isotope_value,
        deviation_scale, reference_ratio, deviation_name, do_initial_ratio,
        measured_ratio_col, parent_ratio_col, age_lambda, age_ma, initial_name,
        do_model_age, model_ratio_col, model_parent_col, model_ref_ratio,
        model_ref_parent, model_lambda, model_name, do_eps_nd, do_eps_hf,
        do_delta_hf, do_initial_epsilon, epsilon_age, normalization_reference,
        do_normalize, tuple(selected_elements), tuple(selected_norm_ratios), formula_name, formula,
    )
    frame_signature = hashlib.sha1(pd.util.hash_pandas_object(frame, index=True).values.tobytes()).hexdigest()
    signature = (source_name, frame_signature, hashlib.sha1(repr(selected_options).encode("utf-8")).hexdigest())

    selected_standard = any((do_mg, do_fe, do_sum_ree, do_a_nk, do_a_cnk, do_mali, do_eu, do_ce,
                             selected_ratios, selected_parent_ratios, isotope_ratio_on, deviation_on,
                             do_initial_ratio, do_model_age, do_eps_nd, do_eps_hf, do_delta_hf,
                             do_initial_epsilon, do_normalize, formula.strip()))
    requested_names = list(selected_ratios) + selected_indices
    requested_names.extend(selected_parent_ratios)
    if isotope_ratio_on and isotope_ratio_name.strip():
        requested_names.append(isotope_ratio_name.strip())
    if deviation_on and deviation_name.strip():
        requested_names.append(deviation_name.strip())
    if do_initial_ratio and initial_name.strip():
        requested_names.append(initial_name.strip())
    if do_model_age and model_name.strip():
        requested_names.append(model_name.strip())
    requested_names.extend(name for name, selected in [("εNd", do_eps_nd), ("εHf", do_eps_hf), ("ΔεHf", do_delta_hf)] if selected)
    if do_initial_epsilon:
        requested_names.extend(["εNd(i)", "εHf(i)", "ΔεHf(i)"])
    if normalization_reference == "Chondrite (built-in)":
        norm_suffix = "N"
    elif normalization_reference == "Primitive mantle (built-in)":
        norm_suffix = "PM"
    else:
        norm_suffix = normalization_reference.split("_")[-1]
    if do_normalize:
        requested_names.extend(f"{element}_{norm_suffix}" for element in selected_elements)
        requested_names.extend(f"{ratio}_{norm_suffix}" for ratio in selected_norm_ratios)
    if formula.strip() and formula_name.strip():
        requested_names.append(formula_name.strip())
    existing_outputs = [name for name in dict.fromkeys(requested_names) if name in frame.columns]
    collision_action = ""
    if existing_outputs:
        st.warning("These output columns already exist: " + ", ".join(existing_outputs) + ".")
        collision_action = st.selectbox(
            "How should the calculations handle existing columns?",
            ["Choose an action", "Replace existing columns", "Create new columns with (calculated)", "Cancel calculations"],
            key="manage_calculation_collision_action",
        )

    blocking_errors = bool(ratio_missing or index_missing or parent_missing or isotope_missing or normalization_missing)
    if st.button(
        "Calculate selected outputs", type="primary", key="manage_calculate_selected",
        disabled=not selected_standard or blocking_errors,
    ):
        result = frame.copy()
        completed, failures = [], []

        def output_name(name):
            if name not in existing_outputs:
                return name
            if collision_action == "Create new columns with (calculated)":
                candidate, suffix = f"{name} (calculated)", 2
                while candidate in result.columns:
                    candidate = f"{name} (calculated {suffix})"
                    suffix += 1
                return candidate
            return name

        def store(name, values):
            target = output_name(name)
            if np.isscalar(values):
                values = pd.Series(values, index=frame.index)
            values = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan)
            result[target] = values
            completed.append(target)

        collision_resolved = not existing_outputs or collision_action in ("Replace existing columns", "Create new columns with (calculated)")
        if not collision_resolved:
            st.warning("Choose how to handle existing output columns before calculating.")
        else:
            if do_mg or do_fe:
                required = ["MgO"] + (["FeOt"] if iron_basis == "FeOt" else ["FeO", "Fe2O3"] if iron_basis == "FeO + Fe2O3" else ["FeO"])
                inputs, problem = _numeric_inputs(frame, required)
                if problem:
                    failures.append(problem)
                else:
                    mg_moles = inputs["MgO"] / MOLECULAR_WEIGHTS["MgO"]
                    if iron_basis == "FeO + Fe2O3":
                        fe_moles = inputs["FeO"] / MOLECULAR_WEIGHTS["FeO"] + 2 * inputs["Fe2O3"] / MOLECULAR_WEIGHTS["Fe2O3"]
                    else:
                        fe_column = iron_basis if iron_basis in inputs else "FeO"
                        fe_moles = inputs[fe_column] / MOLECULAR_WEIGHTS["FeO"]
                    if do_mg:
                        store("Mg#", 100 * mg_moles / (mg_moles + fe_moles))
                    if do_fe:
                        store("Fe#", 100 * fe_moles / (mg_moles + fe_moles))
            if do_sum_ree:
                ree_columns = [column for column in REE_ELEMENTS if column in frame.columns]
                inputs, problem = _numeric_inputs(frame, ree_columns)
                if problem:
                    failures.append(problem)
                else:
                    store("ΣREE", inputs[ree_columns].sum(axis=1, min_count=1))
            if do_a_nk or do_a_cnk:
                required = ["Al2O3", "Na2O", "K2O"] + (["CaO"] if do_a_cnk else [])
                inputs, problem = _numeric_inputs(frame, required)
                if problem:
                    failures.append(problem)
                else:
                    al = inputs["Al2O3"] / MOLECULAR_WEIGHTS["Al2O3"]
                    na = inputs["Na2O"] / MOLECULAR_WEIGHTS["Na2O"]
                    k = inputs["K2O"] / MOLECULAR_WEIGHTS["K2O"]
                    if do_a_nk:
                        store("A/NK", al / (na + k))
                    if do_a_cnk:
                        ca = inputs["CaO"] / MOLECULAR_WEIGHTS["CaO"]
                        store("A/CNK", al / (ca + na + k))
            if do_mali:
                inputs, problem = _numeric_inputs(frame, ["Na2O", "K2O", "CaO"])
                if problem:
                    failures.append(problem)
                else:
                    store("MALI", inputs["Na2O"] + inputs["K2O"] - inputs["CaO"])
            if do_eu:
                inputs, problem = _numeric_inputs(frame, ["Eu", "Sm", "Gd"])
                if problem:
                    failures.append(problem)
                else:
                    eu_n = inputs["Eu"] / CHONDRITE_VALUES["Eu"]
                    sm_n = inputs["Sm"] / CHONDRITE_VALUES["Sm"]
                    gd_n = inputs["Gd"] / CHONDRITE_VALUES["Gd"]
                    store("Eu/Eu*", eu_n / np.sqrt(sm_n * gd_n))
            if do_ce:
                inputs, problem = _numeric_inputs(frame, ["Ce", "La", "Pr"])
                if problem:
                    failures.append(problem)
                else:
                    ce_n = inputs["Ce"] / CHONDRITE_VALUES["Ce"]
                    la_n = inputs["La"] / CHONDRITE_VALUES["La"]
                    pr_n = inputs["Pr"] / CHONDRITE_VALUES["Pr"]
                    store("Ce/Ce*", ce_n / np.sqrt(la_n * pr_n))
            for name in selected_ratios:
                numerator, denominator = ELEMENT_RATIOS[name]
                inputs, problem = _numeric_inputs(frame, [numerator, denominator])
                if problem:
                    failures.append(f"{name}: {problem}")
                else:
                    store(name, _ratio(inputs[numerator], inputs[denominator]))
            for label in selected_parent_ratios:
                system = PARENT_DAUGHTER_SYSTEMS[label]
                store(label, _parent_daughter_ratio(frame, system))

            if isotope_ratio_on:
                inputs, problem = _numeric_inputs(frame, [isotope_num, isotope_den])
                if problem:
                    failures.append(problem)
                elif not isotope_ratio_name.strip():
                    failures.append("Enter a name for the measured isotope ratio.")
                else:
                    store(isotope_ratio_name.strip(), _ratio(inputs[isotope_num], inputs[isotope_den]))
            if deviation_on:
                inputs, problem = _numeric_inputs(frame, [isotope_value])
                if problem:
                    failures.append(problem)
                elif reference_ratio <= 0 or not deviation_name.strip():
                    failures.append("Enter a positive reference ratio and an output name.")
                else:
                    scale = 1000 if deviation_scale == "δ (‰)" else 10000
                    store(deviation_name.strip(), (inputs[isotope_value] / reference_ratio - 1) * scale)
            if do_initial_ratio:
                inputs, problem = _numeric_inputs(frame, [measured_ratio_col, parent_ratio_col])
                if problem:
                    failures.append(problem)
                elif age_lambda <= 0 or not initial_name.strip():
                    failures.append("Enter a positive decay constant and an output name.")
                else:
                    decay = np.exp(age_lambda * age_ma * 1e6) - 1
                    store(initial_name.strip(), inputs[measured_ratio_col] - inputs[parent_ratio_col] * decay)
            if do_model_age:
                inputs, problem = _numeric_inputs(frame, [model_ratio_col, model_parent_col])
                if problem:
                    failures.append(problem)
                elif model_lambda <= 0 or not model_name.strip():
                    failures.append("Enter a positive decay constant and an output name.")
                else:
                    numerator = inputs[model_ratio_col] - model_ref_ratio
                    denominator = inputs[model_parent_col] - model_ref_parent
                    term = 1 + numerator / denominator.replace(0, np.nan)
                    valid = term > 0
                    ages = pd.Series(np.nan, index=frame.index, dtype=float)
                    ages.loc[valid] = np.log(term.loc[valid]) / model_lambda / 1e6
                    store(model_name.strip(), ages)

            epsilon_nd = epsilon_hf = None
            if do_eps_nd or do_delta_hf or do_initial_epsilon:
                inputs, problem = _numeric_inputs(frame, ["143Nd/144Nd"])
                if not problem:
                    epsilon_nd = (inputs["143Nd/144Nd"] / CHUR_143ND_144ND - 1) * 10000
                    if do_eps_nd:
                        store("εNd", epsilon_nd)
                elif do_eps_nd or do_delta_hf:
                    failures.append(f"εNd: {problem}")
            if do_eps_hf or do_delta_hf or do_initial_epsilon:
                inputs, problem = _numeric_inputs(frame, ["176Hf/177Hf"])
                if not problem:
                    epsilon_hf = (inputs["176Hf/177Hf"] / CHUR_176HF_177HF - 1) * 10000
                    if do_eps_hf:
                        store("εHf", epsilon_hf)
                elif do_eps_hf or do_delta_hf:
                    failures.append(f"εHf: {problem}")
            if do_delta_hf and epsilon_hf is not None and epsilon_nd is not None:
                store("ΔεHf", epsilon_hf - (HFND_ARRAY_A * epsilon_nd + HFND_ARRAY_B))
            if do_initial_epsilon:
                age = epsilon_age
                decay_sm = np.exp(LAMBDA_147SM * age * 1e6) - 1
                decay_lu = np.exp(LAMBDA_176LU * age * 1e6) - 1
                nd_inputs, nd_problem = _numeric_inputs(frame, ["143Nd/144Nd", "Sm", "Nd"])
                hf_inputs, hf_problem = _numeric_inputs(frame, ["176Hf/177Hf", "Lu", "Hf"])
                if not nd_problem:
                    smnd = _parent_daughter_ratio(frame, PARENT_DAUGHTER_SYSTEMS["147Sm/144Nd"])
                    nd_initial = nd_inputs["143Nd/144Nd"] - smnd * decay_sm
                    chur_nd_initial = CHUR_143ND_144ND - CHUR_147SM_144ND * decay_sm
                    eps_nd_initial = (nd_initial / chur_nd_initial - 1) * 10000
                    store("εNd(i)", eps_nd_initial)
                else:
                    failures.append("εNd(i): " + nd_problem)
                    eps_nd_initial = None
                if not hf_problem:
                    luhf = _parent_daughter_ratio(frame, PARENT_DAUGHTER_SYSTEMS["176Lu/177Hf"])
                    hf_initial = hf_inputs["176Hf/177Hf"] - luhf * decay_lu
                    chur_hf_initial = CHUR_176HF_177HF - CHUR_176LU_177HF * decay_lu
                    eps_hf_initial = (hf_initial / chur_hf_initial - 1) * 10000
                    store("εHf(i)", eps_hf_initial)
                else:
                    failures.append("εHf(i): " + hf_problem)
                    eps_hf_initial = None
                if eps_nd_initial is not None and eps_hf_initial is not None:
                    store("ΔεHf(i)", eps_hf_initial - (HFND_ARRAY_A * eps_nd_initial + HFND_ARRAY_B))

            if do_normalize and selected_elements:
                if normalization_reference == "Chondrite (built-in)":
                    normalized = calculator.normalize_to_chondrite(result, selected_elements)
                    suffix = "N"
                elif normalization_reference == "Primitive mantle (built-in)":
                    normalized = calculator.normalize_to_primitive_mantle(result, selected_elements)
                    suffix = "PM"
                elif pyrolite.check_availability():
                    normalized = pyrolite.normalize_to_reference(result, normalization_reference, selected_elements)
                    suffix = normalization_reference.split("_")[-1]
                else:
                    normalized = result.copy()
                    suffix = ""
                    failures.append("Pyrolite is required for this reference composition.")
                for element in selected_elements:
                    col = f"{element}_{suffix}"
                    if col in normalized.columns:
                        store(col, normalized[col])
                for ratio_name in selected_norm_ratios:
                    numerator, denominator = ELEMENT_RATIOS[ratio_name]
                    num_col, den_col = f"{numerator}_{suffix}", f"{denominator}_{suffix}"
                    if num_col in normalized and den_col in normalized:
                        store(f"{ratio_name}_{suffix}", _ratio(normalized[num_col], normalized[den_col]))
                    else:
                        failures.append(f"{ratio_name} normalized: the selected reference has no value for both elements.")

            if formula.strip():
                if not formula_name.strip():
                    failures.append("Enter an output name for the custom formula.")
                else:
                    try:
                        store(formula_name.strip(), _formula_value(formula, frame))
                    except (ValueError, TypeError, ZeroDivisionError, FloatingPointError) as exc:
                        failures.append(f"Custom formula: {exc}")
                        if "column" in str(exc).casefold() or "input" in str(exc).casefold():
                            _mapping_hint()

            # Place calculated fields alongside their geochemical families in
            # the result preview and in the dataset saved from this workflow.
            result = DataProcessor().reorder_columns(result)
            applied = {
                "source_name": source_name,
                "signature": signature,
                "result": {
                    "data": result,
                    "metadata_columns": [column for column in metadata_columns if column in result.columns],
                    "source_name": source_name,
                    "source": source,
                    "valid": True,
                    "errors": failures,
                    "operation": "calculated",
                } if completed else None,
                "completed": completed,
                "failures": failures,
            }
            st.session_state.edit_calculation_applied = applied

    applied = st.session_state.get("edit_calculation_applied", {})
    if applied.get("source_name") == source_name and applied.get("signature") == signature:
        if applied.get("completed"):
            st.success("Calculated: " + ", ".join(applied["completed"]) + ".")
        for failure in applied.get("failures", []):
            st.warning(failure)
        return applied.get("result")
    return None
