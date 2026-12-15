import streamlit as st
from utils.navigation import render_page_intro, render_sidebar_navigation

render_sidebar_navigation()
import pandas as pd
import numpy as np
import io
import plotly.express as px
import plotly.graph_objects as go
import hashlib
import json
import re
from utils.visualizations import GeochemicalPlotter
from utils.pyrolite_integration import PyroliteAnalyzer
from utils.plot_styles import (
    add_separate_encoding_legends,
    apply_plot_style,
    render_plot_style_controls,
    render_plot_area_ratio,
    sanitize_plot_dataframe,
)
from utils.dataset_registry import ensure_dataset_registry, activate_main_dataset
from utils.constants import CHONDRITE_VALUES, PRIMITIVE_MANTLE_VALUES


if "main_data" not in st.session_state:
    st.session_state.main_data = None
if "processed_data" not in st.session_state:
    st.session_state.processed_data = None

st.title("7. Plots & diagrams")
render_page_intro("Select a library dataset and build common geochemical plots with editable axes, category colors, and marker styles. Use metadata fields to define groups.")

dataset_library = ensure_dataset_registry()
dataset_names = list(dataset_library)
st.header("Dataset selection")
if dataset_names:
    if st.session_state.get("visualization_dataset_selector") not in dataset_names:
        st.session_state["visualization_dataset_selector"] = dataset_names[0]
    selected_name = st.selectbox(
        "Dataset to visualize", dataset_names,
        index=dataset_names.index(st.session_state["visualization_dataset_selector"]),
        key="visualization_dataset_selector",
    )
    if selected_name != st.session_state.get("main_dataset_name"):
        activate_main_dataset(selected_name)

# Check if data is loaded
if st.session_state.main_data is None:
    st.warning("⚠️ No data loaded. Please upload data first.")
    if st.button("Open Module 1: File upload", type="primary"):
        st.switch_page("pages/1_Data_Import.py")
    st.stop()

# Use processed data if available, otherwise use main data
if st.session_state.get("analysis_data") is not None:
    df = st.session_state.analysis_data.copy()
    st.info(f"Using the filtered dataset from Data query ({len(df)} records).")
elif 'processed_data' in st.session_state and st.session_state.processed_data is not None:
    df = st.session_state.processed_data.copy()
    st.info("📈 Using processed data with calculated parameters")
else:
    df = st.session_state.main_data.copy()
    st.info("📊 Using raw data - consider processing data first for additional plot options")

# Add every dataset explicitly flagged for comparison to this workspace. The
# main analysis dataset may be filtered/processed; comparison datasets remain
# as imported so users can overlay original reference values.
dataset_library = ensure_dataset_registry()
main_dataset_name = st.session_state.get("main_dataset_name", "Main analysis")
df = df.copy()
if "Dataset_Name" not in df.columns:
    df["Dataset_Name"] = main_dataset_name
comparison_frames = []
query_dataset_names = set(st.session_state.get("query_dataset_names", []))
for comparison_name in st.session_state.get("comparison_dataset_names", []):
    if comparison_name in query_dataset_names:
        continue
    comparison_entry = dataset_library.get(comparison_name)
    if comparison_entry and isinstance(comparison_entry.get("data"), pd.DataFrame):
        comparison_df = comparison_entry["data"].copy()
        comparison_df["Dataset_Name"] = comparison_name
        comparison_frames.append(comparison_df)
if comparison_frames:
    df = pd.concat([df, *comparison_frames], ignore_index=True, sort=False)
    st.info(f"Including {len(comparison_frames)} comparison dataset(s). Use **Dataset_Name** as Color by or Style by to distinguish them.")

# Plotly category and hover handling can attempt truth checks on pandas NA.
df = sanitize_plot_dataframe(df)

# Visualization subgroup selection is limited to fields explicitly classified
# as metadata in each dataset's library entry.
metadata_columns = set(
    dataset_library.get(main_dataset_name, {}).get("metadata_columns", [])
)
for comparison_name in st.session_state.get("comparison_dataset_names", []):
    metadata_columns.update(
        dataset_library.get(comparison_name, {}).get("metadata_columns", [])
    )
for query_name in st.session_state.get("query_dataset_names", []):
    metadata_columns.update(
        dataset_library.get(query_name, {}).get("metadata_columns", [])
    )
if "Dataset_Name" in df.columns:
    metadata_columns.add("Dataset_Name")
group_columns = [column for column in df.columns if column in metadata_columns]
encoding_options = ["None"] + group_columns
for encoding_key in ("explore_color_by", "explore_style_by"):
    if st.session_state.get(encoding_key) not in encoding_options:
        st.session_state.pop(encoding_key, None)
color_saved = st.session_state.get("explore_color_by", st.session_state.get("analysis_group_column", "None"))
style_saved = st.session_state.get("explore_style_by", "None")
if color_saved not in encoding_options:
    color_saved = "None"
if style_saved not in encoding_options:
    style_saved = "None"
style_col_col, style_col_col2 = st.columns(2)
with style_col_col:
    color_by = st.selectbox(
        "Color by", encoding_options, index=encoding_options.index(color_saved),
        key="explore_color_by",
    )
with style_col_col2:
    style_by = st.selectbox(
        "Style by (marker shape)", encoding_options, index=encoding_options.index(style_saved),
        key="explore_style_by",
    )
color_col = None if color_by == "None" else color_by
style_col = None if style_by == "None" else style_by
st.session_state.analysis_group_column = color_by

st.header("Styling")
st.caption("Color by and Style by list only columns classified as metadata. Map raw columns as metadata in Module 4 to make them available here.")
marker_symbols = [
    "circle", "square", "diamond", "cross", "x", "triangle-up", "triangle-down",
    "star", "hexagon", "pentagon", "hourglass", "bowtie", "triangle-left", "triangle-right",
]
color_map = {}
symbol_map = {}
def _palette_color_to_hex(color):
    """Normalize Plotly's rgb(...) palette strings for Streamlit color_picker."""
    if color.startswith("#"):
        if len(color) == 4:
            return "#" + "".join(character * 2 for character in color[1:])
        return color
    match = re.fullmatch(r"rgba?\(([^)]+)\)", color.strip())
    if not match:
        raise ValueError(f"Unsupported palette color: {color}")
    channels = match.group(1).split(",")[:3]
    rgb = []
    for channel in channels:
        channel = channel.strip()
        value = float(channel.rstrip("%"))
        if channel.endswith("%"):
            value = value * 2.55
        rgb.append(max(0, min(255, int(round(value)))))
    return "#" + "".join(f"{channel:02X}" for channel in rgb)


palette_names = ["Plotly", "Set1", "Set2", "Dark2", "Bold"]

def _available_palette(name):
    imported = st.session_state.get("imported_color_palettes", {})
    if name in imported:
        return imported[name]
    return getattr(px.colors.qualitative, name)


def _reset_colors_from_palette():
    field = st.session_state.get("explore_color_by")
    if not field or field == "None" or field not in df.columns:
        return
    categories = df[field].dropna().unique().tolist()
    if len(categories) > 100:
        return
    selected_palette = _available_palette(st.session_state.get("explore_color_palette", "Plotly"))
    for i, value in enumerate(categories):
        category_key = hashlib.sha1(str(value).encode("utf-8")).hexdigest()[:10]
        st.session_state[f"appearance_color_{field}_{category_key}"] = _palette_color_to_hex(
            selected_palette[i % len(selected_palette)]
        )

color_map = {}
symbol_map = {}
with st.expander("Category assignments · preview and customize", expanded=True):
    color_panel, style_panel = st.columns(2)
    with color_panel:
        with st.container(border=True):
            st.markdown(f"**Color assignments · {color_col or 'select a field'}**")
            palette_file = st.file_uploader(
                "Import color palette (JSON, CSV, or TXT)",
                type=["json", "csv", "txt"],
                key="import_color_palette_file",
                help="Provide a list of hex colors. JSON may be an array or an object with a 'colors' list; CSV/TXT should contain one color per cell or line.",
            )
            if palette_file is not None:
                try:
                    signature = hashlib.sha1(palette_file.getvalue()).hexdigest()
                    if signature != st.session_state.get("imported_palette_upload_signature"):
                        suffix = palette_file.name.rsplit(".", 1)[-1].lower()
                        raw = palette_file.getvalue().decode("utf-8-sig")
                        if suffix == "json":
                            payload = json.loads(raw)
                            if isinstance(payload, dict):
                                payload = payload.get("colors", list(payload.values()))
                            imported_colors = payload if isinstance(payload, list) else []
                        elif suffix == "csv":
                            imported_colors = pd.read_csv(
                                io.StringIO(raw), header=None, dtype=str
                            ).fillna("").values.flatten().tolist()
                        else:
                            imported_colors = raw.splitlines()
                        imported_colors = [str(color).strip() for color in imported_colors if str(color).strip()]
                        if imported_colors and imported_colors[0].casefold() in {"color", "colour", "hex", "hex color", "hex colour"}:
                            imported_colors = imported_colors[1:]
                        if imported_colors and all(re.fullmatch(r"#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})", color) for color in imported_colors):
                            imported_colors = [_palette_color_to_hex(color) for color in imported_colors]
                            palette_label = f"Imported: {palette_file.name}"
                            st.session_state.setdefault("imported_color_palettes", {})[palette_label] = imported_colors
                            st.session_state["explore_color_palette"] = palette_label
                            st.session_state["imported_palette_upload_signature"] = signature
                            _reset_colors_from_palette()
                            st.success(f"Imported {len(imported_colors)} colors from {palette_file.name}.")
                        else:
                            st.error("Palette import expects one or more #RGB or #RRGGBB color values.")
                except Exception as exc:
                    st.error(f"Could not read the color palette: {exc}")
            palette_options = palette_names + list(st.session_state.get("imported_color_palettes", {}))
            if st.session_state.get("explore_color_palette") not in palette_options:
                st.session_state["explore_color_palette"] = palette_names[0]
            palette_name = st.selectbox(
                "Default palette", palette_options, key="explore_color_palette",
                on_change=_reset_colors_from_palette,
            )
            palette = _available_palette(palette_name)
            if color_col is not None:
                color_values = df[color_col].dropna().unique().tolist()
                if len(color_values) <= 100:
                    for i, value in enumerate(color_values):
                        category_key = hashlib.sha1(str(value).encode("utf-8")).hexdigest()[:10]
                        default_color = _palette_color_to_hex(palette[i % len(palette)])
                        assigned_color = st.color_picker(
                            str(value), value=default_color,
                            key=f"appearance_color_{color_col}_{category_key}",
                        )
                        color_map[str(value)] = assigned_color
                else:
                    st.info(f"{len(color_values):,} categories detected. Individual color editing is hidden; the plot uses automatic palette assignments.")
            else:
                st.caption("Choose a field in Color by to edit its category colors.")

    with style_panel:
        with st.container(border=True):
            st.markdown(f"**Marker shapes · {style_col or 'select a field'}**")
            if style_col is not None:
                style_values = df[style_col].dropna().unique().tolist()
                if len(style_values) <= 100:
                    for i, value in enumerate(style_values):
                        category_key = hashlib.sha1(str(value).encode("utf-8")).hexdigest()[:10]
                        assigned_symbol = st.selectbox(
                            str(value), marker_symbols, index=i % len(marker_symbols),
                            key=f"appearance_symbol_{style_col}_{category_key}",
                        )
                        symbol_map[str(value)] = assigned_symbol
                else:
                    st.info(f"{len(style_values):,} categories detected. Individual marker editing is hidden; plots use automatic marker assignments.")
            else:
                st.caption("Choose a field in Style by to edit its marker shapes.")

# Initialize plotter and pyrolite analyzer
if 'plotter' not in st.session_state:
    st.session_state.plotter = GeochemicalPlotter()

if 'pyrolite_analyzer' not in st.session_state:
    st.session_state.pyrolite_analyzer = PyroliteAnalyzer()

plotter = st.session_state.plotter
pyrolite_analyzer = st.session_state.pyrolite_analyzer

# Check pyrolite availability
pyrolite_available = pyrolite_analyzer.check_availability()
if pyrolite_available:
    st.success("🔬 Pyrolite integration active - Enhanced geochemical analysis available!")
else:
    st.warning("⚠️ Pyrolite not available - Using standard analysis functions")

plot_registry = st.session_state.setdefault("visual_plot_registry", {})
for _key in list(st.session_state.keys()):
    if _key.endswith("_plot"):
        _figure = st.session_state.get(_key)
        if hasattr(_figure, "to_plotly_json"):
            _base_name = _key.removesuffix("_plot").replace("_", " ").title()
            plot_registry.setdefault(_base_name, _figure)

def _record_plot(figure, plot_type, legacy_key):
    """Store a created figure as a new named plot or update the selected one."""
    figure = apply_plot_style(figure, plot_style)
    if st.session_state.get("_pending_plot_action") == "update" and plot_registry:
        name = st.session_state.get("visual_plot_target", next(iter(plot_registry)))
        plot_registry[name] = figure
        st.success(f"Updated plot {name}.")
    else:
        base_name = plot_type
        name = base_name
        index = 2
        while name in plot_registry:
            name = f"{base_name} ({index})"
            index += 1
        plot_registry[name] = figure
        st.session_state["visual_plot_target"] = name
        st.success(f"Created plot {name}.")
    st.session_state[legacy_key] = figure
    st.session_state["current_plot"] = figure


def _plot_action_button(label, *, key):
    action_cols = st.columns([1, 1, 2])
    with action_cols[0]:
        create_clicked = st.button("Create new plot", key=f"{key}_create", use_container_width=True)
    target = None
    with action_cols[1]:
        if plot_registry:
            plot_names = list(plot_registry)
            if st.session_state.get("visual_plot_target") not in plot_names:
                st.session_state["visual_plot_target"] = plot_names[0]
            target = st.selectbox("Selected plot", plot_names, key=f"{key}_target", label_visibility="collapsed")
        update_clicked = st.button(
            "Update selected plot", key=f"{key}_update", use_container_width=True,
            disabled=not plot_registry,
        )
    with action_cols[2]:
        st.caption(f"{label} · creates a new plot or replaces the selected plot.")
    if create_clicked:
        st.session_state["_pending_plot_action"] = "create"
        return True
    if update_clicked and target:
        st.session_state["visual_plot_target"] = target
        st.session_state["_pending_plot_action"] = "update"
        return True
    return False


plot_style = render_plot_style_controls()
for _plot_name, _figure in list(plot_registry.items()):
    plot_registry[_plot_name] = apply_plot_style(_figure, plot_style)


def _render_error_bar_controls(key_prefix, numeric_columns, *, element_plot=False):
    """Render optional per-plot uncertainty controls and return their settings."""
    enabled = st.checkbox("Add error bars to this plot", key=f"{key_prefix}_enabled")
    mode = st.radio(
        "Error values", ["Use axis + suffix", "Choose columns manually"], horizontal=True,
        key=f"{key_prefix}_mode", disabled=not enabled,
    )
    suffix = st.text_input("Error-column suffix", value="_err", key=f"{key_prefix}_suffix", disabled=not enabled) if mode == "Use axis + suffix" else ""
    x_column = y_column = None
    if mode == "Choose columns manually":
        options = ["None"] + numeric_columns
        if element_plot:
            y_choice = st.selectbox("Measurement error column", options, key=f"{key_prefix}_y", disabled=not enabled)
        else:
            cols = st.columns(2)
            x_choice = cols[0].selectbox("X error column", options, key=f"{key_prefix}_x", disabled=not enabled)
            y_choice = cols[1].selectbox("Y error column", options, key=f"{key_prefix}_y", disabled=not enabled)
            x_column = None if x_choice == "None" else x_choice
        y_column = None if y_choice == "None" else y_choice
    return {"enabled": enabled, "mode": mode, "suffix": suffix, "x_column": x_column, "y_column": y_column}


def _apply_error_bars(figure, x_axis, y_axis, source_frame=None, settings=None):
    """Apply error bars to Cartesian point traces whose coordinates match source columns."""
    settings = settings or {"enabled": error_bars_enabled, "mode": error_mode, "suffix": error_suffix, "x_column": x_error_column, "y_column": y_error_column}
    if not settings["enabled"] or not x_axis or not y_axis:
        return figure
    frame = source_frame if source_frame is not None else df
    if settings["mode"] == "Use axis + suffix":
        x_error = x_axis + settings["suffix"]
        y_error = y_axis + settings["suffix"]
        x_error = x_error if x_error in frame.columns else None
        y_error = y_error if y_error in frame.columns else None
    else:
        x_error, y_error = settings["x_column"], settings["y_column"]
    if x_error is None and y_error is None:
        st.info("No matching error columns were found for these axes.")
        return figure

    def coordinate_key(value):
        if value is None or value is pd.NA:
            return None
        try:
            missing = pd.isna(value)
            if isinstance(missing, (bool, np.bool_)) and missing:
                return None
        except (TypeError, ValueError):
            pass
        try:
            return float(value)
        except (TypeError, ValueError):
            return str(value)

    row_lookup = {}
    if x_axis in frame.columns and y_axis in frame.columns:
        for row_index, (x_value, y_value) in enumerate(zip(frame[x_axis], frame[y_axis])):
            row_lookup.setdefault((coordinate_key(x_value), coordinate_key(y_value)), []).append(row_index)
    applied = 0
    for trace in figure.data:
        if not isinstance(trace, go.Scatter) or trace.x is None or trace.y is None:
            continue
        indices = []
        for x_value, y_value in zip(trace.x, trace.y):
            matches = row_lookup.get((coordinate_key(x_value), coordinate_key(y_value)), [])
            indices.append(matches.pop(0) if matches else None)
        if not indices or all(index is None for index in indices):
            continue

        def error_spec(column):
            if not column or column not in frame.columns:
                return None
            values = [
                pd.to_numeric(pd.Series([frame.iloc[index][column]]), errors="coerce").iloc[0]
                if index is not None else np.nan
                for index in indices
            ]
            values = np.asarray(values, dtype=float)
            values[~np.isfinite(values)] = 0
            spec = {"type": "data", "array": values, "color": plot_style["error_color"], "thickness": plot_style["error_thickness"], "width": plot_style["error_cap"]}
            if plot_style["error_direction"] == "Positive only":
                spec.update(symmetric=False, arrayminus=np.zeros(len(values)))
            elif plot_style["error_direction"] == "Negative only":
                spec.update(symmetric=False, array=np.zeros(len(values)), arrayminus=values)
            return spec

        x_spec, y_spec = error_spec(x_error), error_spec(y_error)
        trace_meta = trace.meta if isinstance(trace.meta, dict) else {}
        error_arrays = dict(trace_meta.get("_datadive_error_arrays", {}))
        if x_spec:
            error_arrays["x"] = list(x_spec["array"])
        if y_spec:
            error_arrays["y"] = list(y_spec["array"])
        trace.meta = {**trace_meta, "_datadive_error_arrays": error_arrays}
        if x_spec:
            trace.error_x = x_spec
        if y_spec:
            trace.error_y = y_spec
        if x_spec or y_spec:
            applied += 1
    if not applied:
        st.info("Error bars could not be matched to this plot's points and axes.")
    return figure


def _apply_element_error_bars(figure, source_frame, normalization_values, settings=None):
    """Apply measurement uncertainty to normalized element spider traces."""
    settings = settings or {"enabled": error_bars_enabled, "mode": error_mode, "suffix": error_suffix, "y_column": y_error_column}
    if not settings["enabled"]:
        return figure
    if normalization_values is None:
        layout_meta = figure.layout.meta if isinstance(figure.layout.meta, dict) else {}
        normalization_values = layout_meta.get("datadive_normalization_values", {})
    applied = 0
    for trace in figure.data:
        if not isinstance(trace, go.Scatter) or trace.customdata is None:
            continue
        errors = []
        custom = np.asarray(trace.customdata)
        row_position = int(custom[0][0]) if custom.size else -1
        if row_position < 0 or row_position >= len(source_frame):
            continue
        row = source_frame.iloc[row_position]
        matched = False
        for element in trace.x:
            if settings["mode"] == "Use axis + suffix":
                error_column = f"{element}{settings['suffix']}"
            else:
                error_column = settings.get("y_column")
            if error_column and error_column in source_frame.columns and element in normalization_values:
                error_value = pd.to_numeric(pd.Series([row[error_column]]), errors="coerce").iloc[0]
                divisor = normalization_values[element]
                errors.append(float(error_value) / divisor if pd.notna(error_value) and divisor else 0.0)
                if pd.notna(error_value):
                    matched = True
            else:
                errors.append(0.0)
        if not matched:
            continue
        spec = {"type": "data", "array": np.asarray(errors, dtype=float), "color": plot_style["error_color"], "thickness": plot_style["error_thickness"], "width": plot_style["error_cap"]}
        if plot_style["error_direction"] == "Positive only":
            spec.update(symmetric=False, arrayminus=np.zeros(len(errors)))
        elif plot_style["error_direction"] == "Negative only":
            spec.update(symmetric=False, array=np.zeros(len(errors)), arrayminus=np.asarray(errors, dtype=float))
        trace_meta = trace.meta if isinstance(trace.meta, dict) else {}
        error_arrays = dict(trace_meta.get("_datadive_error_arrays", {}))
        error_arrays["y"] = list(errors)
        trace.meta = {**trace_meta, "_datadive_error_arrays": error_arrays}
        trace.error_y = spec
        applied += 1
    if not applied:
        st.info("Error bars could not be matched to the element traces.")
    return figure

st.header("Plotting")

# Visualization tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs(["Scatter Plots", "Geochemical Plots", "Classification", "Pyrolite Enhanced", "Custom Plots"])

with tab1:
    st.subheader("🔍 Scatter Plots and Correlations")
    
    col1, col2 = st.columns([0.8, 2.2])
    
    with col1:
        st.write("**Plot Settings:**")
        scatter_mode = st.radio(
            "Plot type", ["XY scatter", "Ternary"], horizontal=True,
            key="scatter_plot_mode",
        )
        
        # Get numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

        if scatter_mode == "XY scatter":
            scatter_presets = ["General X–Y"] + (["Harker (Y vs SiO₂)"] if "SiO2" in numeric_cols else [])
            scatter_preset = st.selectbox(
                "Scatter preset", scatter_presets,
                key="scatter_plot_preset",
            )
            x_options = ["SiO2"] if scatter_preset.startswith("Harker") and "SiO2" in numeric_cols else numeric_cols
            default_x_index = x_options.index("SiO2") if "SiO2" in x_options else 0
            x_row = st.columns([1.1, 0.9, 0.8])
            x_axis = x_row[0].selectbox("X-axis", x_options, index=default_x_index, key="scatter_x_axis")
            x_default_unit = "wt%" if x_axis in {"SiO2", "TiO2", "Al2O3", "FeO", "Fe2O3", "MnO", "MgO", "CaO", "Na2O", "K2O", "P2O5"} else ""
            x_unit = x_row[1].text_input("X-axis unit", value=x_default_unit, key="scatter_x_unit")
            log_x = x_row[2].checkbox("Log X-axis", key="scatter_log_x")
            x_label = st.text_input("X-axis label", value=x_axis, key="scatter_x_label")

            y_row = st.columns([1.1, 0.9, 0.8])
            y_axis = y_row[0].selectbox(
                "Y-axis", numeric_cols,
                index=1 if len(numeric_cols) > 1 else 0,
                key="scatter_y_axis",
            )
            y_default_unit = "wt%" if y_axis in {"SiO2", "TiO2", "Al2O3", "FeO", "Fe2O3", "MnO", "MgO", "CaO", "Na2O", "K2O", "P2O5"} else ""
            y_unit = y_row[1].text_input("Y-axis unit", value=y_default_unit, key="scatter_y_unit")
            log_y = y_row[2].checkbox("Log Y-axis", key="scatter_log_y")
            y_label = st.text_input("Y-axis label", value=y_axis, key="scatter_y_label")
            size_by = st.selectbox("Size by", ['None'] + numeric_cols, key="scatter_size_by")
            with st.expander("Error bars · optional", expanded=False):
                scatter_error_settings = _render_error_bar_controls("scatter_error", numeric_cols)
                error_bars_enabled = scatter_error_settings["enabled"]
                error_mode = scatter_error_settings["mode"]
                error_suffix = scatter_error_settings["suffix"]
                x_error_column = scatter_error_settings["x_column"]
                y_error_column = scatter_error_settings["y_column"]
        elif len(numeric_cols) >= 3:
            scatter_error_settings = {"enabled": False, "mode": "Use axis + suffix", "suffix": "_err", "x_column": None, "y_column": None}
            error_bars_enabled = False
            error_mode = "Use axis + suffix"
            error_suffix = "_err"
            x_error_column = y_error_column = None
            preferred = [column for column in ["Na2O", "K2O", "CaO"] if column in numeric_cols]
            preferred.extend(column for column in numeric_cols if column not in preferred)
            component_cols = st.columns(3)
            a_variable = component_cols[0].selectbox(
                "A component", numeric_cols, index=numeric_cols.index(preferred[0]), key="scatter_ternary_a",
            )
            b_options = [column for column in numeric_cols if column != a_variable]
            b_default = preferred[1] if preferred[1] in b_options else b_options[0]
            b_variable = component_cols[1].selectbox(
                "B component", b_options, index=b_options.index(b_default), key="scatter_ternary_b",
            )
            c_options = [column for column in numeric_cols if column not in {a_variable, b_variable}]
            c_default = preferred[2] if preferred[2] in c_options else c_options[0]
            c_variable = component_cols[2].selectbox(
                "C component", c_options, index=c_options.index(c_default), key="scatter_ternary_c",
            )
            ternary_label_cols = st.columns(3)
            a_label = ternary_label_cols[0].text_input("A-axis label", value=a_variable, key="scatter_ternary_a_label")
            b_label = ternary_label_cols[1].text_input("B-axis label", value=b_variable, key="scatter_ternary_b_label")
            c_label = ternary_label_cols[2].text_input("C-axis label", value=c_variable, key="scatter_ternary_c_label")
            st.caption("Rows are normalized to 100%; negative or incomplete compositions are omitted.")
        else:
            scatter_error_settings = {"enabled": False, "mode": "Use axis + suffix", "suffix": "_err", "x_column": None, "y_column": None}
            error_bars_enabled = False
            error_mode = "Use axis + suffix"
            error_suffix = "_err"
            x_error_column = y_error_column = None
            st.info("A ternary plot needs at least three numeric columns.")
        
        # Create plot button
        if _plot_action_button("Create Ternary Plot" if scatter_mode == "Ternary" else "Create Scatter Plot", key="create_scatter_or_ternary"):
            if scatter_mode == "XY scatter":
                size_col = None if size_by == 'None' else size_by
                fig = plotter.create_scatter_plot(
                    df, x_axis, y_axis,
                    color_col=color_col, size_col=size_col,
                    log_x=log_x, log_y=log_y,
                    color_map=color_map, style_col=style_col, symbol_map=symbol_map,
                    x_label=f"{x_label} ({x_unit})" if x_unit.strip() else x_label,
                    y_label=f"{y_label} ({y_unit})" if y_unit.strip() else y_label,
                    color_sequence=palette
                )
                st.session_state.current_plot = _apply_error_bars(fig, x_axis, y_axis, settings=scatter_error_settings)
                _record_plot(st.session_state.current_plot, "Scatter plot", "current_plot")
            elif len(numeric_cols) >= 3:
                ternary_data = df[[a_variable, b_variable, c_variable]].apply(pd.to_numeric, errors="coerce")
                valid = ternary_data.notna().all(axis=1) & ternary_data.ge(0).all(axis=1) & ternary_data.sum(axis=1).gt(0)
                if valid.any():
                    ternary_data = ternary_data.loc[valid].div(ternary_data.loc[valid].sum(axis=1), axis=0) * 100
                    if color_col is not None:
                        ternary_data[color_col] = df.loc[valid, color_col].astype(str)
                    if style_col is not None:
                        ternary_data[style_col] = df.loc[valid, style_col].astype(str)
                    fig = px.scatter_ternary(
                        ternary_data, a=a_variable, b=b_variable, c=c_variable,
                        color=color_col, symbol=style_col,
                        hover_name=df.loc[valid, "Sample"] if "Sample" in df.columns else None,
                        color_discrete_map=color_map, symbol_map=symbol_map,
                        color_discrete_sequence=palette,
                    )
                    fig.update_layout(
                        ternary={"aaxis": {"title": a_label}, "baxis": {"title": b_label}, "caxis": {"title": c_label}},
                        title=f"{a_label} – {b_label} – {c_label}", template="plotly_white", height=650,
                    )
                    add_separate_encoding_legends(
                        fig, ternary_data, color_col=color_col, style_col=style_col,
                        color_map=color_map, symbol_map=symbol_map, ternary=True,
                    )
                    st.session_state.current_plot = fig
                    if error_bars_enabled:
                        st.info("Error bars are not available for ternary axes.")
                    _record_plot(fig, "Ternary plot", "current_plot")
                else:
                    st.warning("No rows have three non-negative numeric components available for a ternary plot.")
    
    with col2:
        if 'current_plot' in st.session_state:
            st.session_state.current_plot = render_plot_area_ratio(st.session_state.current_plot, "visual_current")
            st.plotly_chart(st.session_state.current_plot, use_container_width=False, key="visual_current_scatter")
        else:
            st.info("Configure plot settings and click 'Create Scatter Plot'")
    
with tab2:
    st.subheader("🧪 Geochemical Plots")
    # REE Spider Plot
    st.subheader("🕷️ REE Spider Diagram")
    
    col1, col2 = st.columns([0.8, 2.2])
    
    with col1:
        st.write("**REE Spider Settings:**")
        
        # Normalization
        normalize_to = st.selectbox("Normalize to", ["chondrite", "primitive_mantle"])
        with st.expander("Error bars · optional", expanded=False):
            ree_error_settings = _render_error_bar_controls("ree_error", numeric_cols, element_plot=True)
        
        if _plot_action_button("Create REE Spider Plot", key="create_ree_plot"):
            fig = plotter.create_ree_spider_plot(df, normalize_to, color_col, style_col, color_map, symbol_map)
            reference_values = CHONDRITE_VALUES if normalize_to == "chondrite" else PRIMITIVE_MANTLE_VALUES
            fig = _apply_element_error_bars(fig, df, reference_values, ree_error_settings)
            _record_plot(fig, "REE spider plot", "ree_plot")
    
    with col2:
        if 'ree_plot' in st.session_state:
            st.session_state.ree_plot = render_plot_area_ratio(st.session_state.ree_plot, "visual_ree")
            st.plotly_chart(st.session_state.ree_plot, use_container_width=False, key="visual_ree_spider")
        else:
            st.info("Configure REE spider settings and click 'Create REE Spider Plot'")
    
    # Multi-element Plot
    st.subheader("🌐 Multi-element Plot")
    
    col1, col2 = st.columns([0.8, 2.2])
    
    with col1:
        st.write("**Multi-element Settings:**")
        
        # Element selection
        trace_elements = ['Ba', 'Th', 'U', 'Nb', 'Ta', 'La', 'Ce', 'Pr', 'Nd', 'Sr', 'Sm', 'Zr', 'Hf', 'Eu', 'Gd', 'Tb', 'Dy', 'Ho', 'Er', 'Tm', 'Yb', 'Lu']
        available_trace = [elem for elem in trace_elements if elem in df.columns]
        
        selected_elements = st.multiselect(
            "Select elements",
            available_trace,
            default=available_trace[:10] if len(available_trace) > 10 else available_trace
        )
        with st.expander("Error bars · optional", expanded=False):
            multi_error_settings = _render_error_bar_controls("multi_error", numeric_cols, element_plot=True)
        
        if _plot_action_button("Create Multi-element Plot", key="create_multi_element_plot"):
            if selected_elements:
                fig = plotter.create_multi_element_plot(df, selected_elements, color_col, style_col, color_map, symbol_map)
                fig = _apply_element_error_bars(fig, df, PRIMITIVE_MANTLE_VALUES, multi_error_settings)
                _record_plot(fig, "Multi-element plot", "multi_plot")
            else:
                st.error("Please select at least one element")
    
    with col2:
        if 'multi_plot' in st.session_state:
            st.session_state.multi_plot = render_plot_area_ratio(st.session_state.multi_plot, "visual_multi_element")
            st.plotly_chart(st.session_state.multi_plot, use_container_width=False, key="visual_multi_element")
        else:
            st.info("Configure multi-element settings and click 'Create Multi-element Plot'")

with tab3:
    st.subheader("🎯 Classification Diagrams")
    
    # TAS diagram
    st.subheader("🌋 TAS Diagram")
    
    col1, col2 = st.columns([0.8, 2.2])
    
    with col1:
        st.write("**TAS Diagram Settings:**")
        with st.expander("Error bars · optional", expanded=False):
            tas_error_settings = _render_error_bar_controls("tas_error", numeric_cols)
        
        if all(col in df.columns for col in ['SiO2', 'Na2O', 'K2O']):
            st.success("✅ Required columns available: SiO2, Na2O, K2O")
            
            if _plot_action_button("Create TAS Diagram", key="create_tas_plot"):
                fig = plotter.create_classification_plot(df, 'TAS', color_col, style_col, color_map, symbol_map)
                tas_frame = df.copy()
                tas_frame["Total_Alkali"] = pd.to_numeric(df["Na2O"], errors="coerce") + pd.to_numeric(df["K2O"], errors="coerce")
                if "SiO2_err" in df.columns:
                    tas_frame["SiO2_err"] = pd.to_numeric(df["SiO2_err"], errors="coerce")
                alkali_errors = [column for column in ("Na2O_err", "K2O_err") if column in df.columns]
                if alkali_errors:
                    tas_frame["Total_Alkali_err"] = np.sqrt(sum(pd.to_numeric(df[column], errors="coerce").fillna(0) ** 2 for column in alkali_errors))
                fig = _apply_error_bars(fig, "SiO2", "Total_Alkali", source_frame=tas_frame, settings=tas_error_settings)
                _record_plot(fig, "TAS diagram", "tas_plot")
        else:
            st.error("❌ Required columns missing: SiO2, Na2O, K2O")
    
    with col2:
        if 'tas_plot' in st.session_state:
            st.session_state.tas_plot = render_plot_area_ratio(st.session_state.tas_plot, "visual_tas")
            st.plotly_chart(st.session_state.tas_plot, use_container_width=False, key="visual_tas")
        else:
            st.info("Configure TAS diagram settings and click 'Create TAS Diagram'")
    
    # AFM diagram
    st.subheader("🔺 AFM Diagram")
    
    col1, col2 = st.columns([0.8, 2.2])
    
    with col1:
        st.write("**AFM Diagram Settings:**")
        with st.expander("Error bars · optional", expanded=False):
            afm_error_settings = _render_error_bar_controls("afm_error", numeric_cols)
        
        if all(col in df.columns for col in ['Na2O', 'K2O', 'FeO', 'MgO']):
            st.success("✅ Required columns available: Na2O, K2O, FeO, MgO")
            
            if _plot_action_button("Create AFM Diagram", key="create_afm_plot"):
                fig = plotter.create_classification_plot(df, 'AFM', color_col, style_col, color_map, symbol_map)
                afm_frame = df.copy()
                alkali = pd.to_numeric(df["Na2O"], errors="coerce") + pd.to_numeric(df["K2O"], errors="coerce")
                iron = pd.to_numeric(df["FeO"], errors="coerce")
                magnesium = pd.to_numeric(df["MgO"], errors="coerce")
                total = alkali + iron + magnesium
                afm_frame["Alkali_norm"] = alkali / total
                afm_frame["FeO_norm"] = iron / total
                if afm_error_settings["mode"] == "Use axis + suffix":
                    suffix = afm_error_settings["suffix"]
                    def uncertainty(oxide):
                        column = f"{oxide}{suffix}"
                        return pd.to_numeric(df[column], errors="coerce").fillna(0) if column in df else pd.Series(0.0, index=df.index)
                    alkali_error = np.sqrt(uncertainty("Na2O") ** 2 + uncertainty("K2O") ** 2)
                    iron_error, magnesium_error = uncertainty("FeO"), uncertainty("MgO")
                    total_sq = total.pow(2).replace(0, np.nan)
                    afm_frame["FeO_norm_err"] = np.sqrt((((total - iron) / total_sq) * iron_error) ** 2 + ((iron / total_sq) ** 2) * (alkali_error ** 2 + magnesium_error ** 2))
                    afm_frame["Alkali_norm_err"] = np.sqrt((((total - alkali) / total_sq) * alkali_error) ** 2 + ((alkali / total_sq) ** 2) * (iron_error ** 2 + magnesium_error ** 2))
                fig = _apply_error_bars(fig, "FeO_norm", "Alkali_norm", source_frame=afm_frame, settings=afm_error_settings)
                _record_plot(fig, "AFM diagram", "afm_plot")
        else:
            st.error("❌ Required columns missing: Na2O, K2O, FeO, MgO")
    
    with col2:
        if 'afm_plot' in st.session_state:
            st.session_state.afm_plot = render_plot_area_ratio(st.session_state.afm_plot, "visual_afm")
            st.plotly_chart(st.session_state.afm_plot, use_container_width=False, key="visual_afm")
        else:
            st.info("Configure AFM diagram settings and click 'Create AFM Diagram'")

with tab4:
    st.subheader("🔬 Pyrolite Enhanced Analysis")
    
    if not pyrolite_available:
        st.error("🚫 Pyrolite is not available. Please install pyrolite to use these advanced features.")
        st.stop()
    
    # Enhanced REE Spider Plot
    st.subheader("🕷️ Enhanced REE Spider Plot")
    
    col1, col2 = st.columns([0.8, 2.2])
    
    with col1:
        st.write("**Enhanced REE Settings:**")
        
        # Reference selection
        reference_options = ['Chondrite_PON', 'PrimitiveMantle_PM', 'MORB_SM89', 'OIB_SM89']
        reference = st.selectbox("Reference for normalization", reference_options, key="pyro_ref")
        
        # Sample identification
        sample_col = st.selectbox("Sample column", df.columns, 
                                 index=df.columns.get_loc('Sample') if 'Sample' in df.columns else 0,
                                 key="pyro_sample")
        with st.expander("Error bars · optional", expanded=False):
            pyro_ree_error_settings = _render_error_bar_controls("pyro_ree_error", numeric_cols, element_plot=True)
        
        # Color coding
        
        if _plot_action_button("Create Enhanced REE Plot", key="create_pyro_ree_plot"):
            try:
                fig = pyrolite_analyzer.create_ree_spider_plot(
                    df, reference, sample_col, color_col, style_col=style_col,
                    color_map=color_map, symbol_map=symbol_map,
                )
                fig = _apply_element_error_bars(fig, df, None, pyro_ree_error_settings)
                _record_plot(fig, "Pyrolite REE plot", "pyro_ree_plot")
            except Exception as e:
                st.error(f"Error creating enhanced REE plot: {str(e)}")
    
    with col2:
        if 'pyro_ree_plot' in st.session_state:
            st.session_state.pyro_ree_plot = render_plot_area_ratio(st.session_state.pyro_ree_plot, "visual_pyro_ree")
            st.plotly_chart(st.session_state.pyro_ree_plot, use_container_width=False, key="visual_pyro_ree")
        else:
            st.info("Configure enhanced REE settings and click 'Create Enhanced REE Plot'")
    
    # Enhanced TAS Diagram
    st.subheader("🌋 Enhanced TAS Diagram")
    
    col1, col2 = st.columns([0.8, 2.2])
    
    with col1:
        st.write("**Enhanced TAS Settings:**")
        with st.expander("Error bars · optional", expanded=False):
            pyro_tas_error_settings = _render_error_bar_controls("pyro_tas_error", numeric_cols)
        
        if all(col in df.columns for col in ['SiO2', 'Na2O', 'K2O']):
            st.success("✅ Required columns available: SiO2, Na2O, K2O")
            
            if _plot_action_button("Create Enhanced TAS Diagram", key="create_pyro_tas_plot"):
                try:
                    fig = pyrolite_analyzer.create_tas_diagram(
                        df, color_col, style_col=style_col,
                        color_map=color_map, symbol_map=symbol_map,
                    )
                    pyro_tas_frame = df.copy()
                    pyro_tas_frame["Total_Alkalis"] = pd.to_numeric(df["Na2O"], errors="coerce") + pd.to_numeric(df["K2O"], errors="coerce")
                    if "SiO2_err" in df.columns:
                        pyro_tas_frame["SiO2_err"] = pd.to_numeric(df["SiO2_err"], errors="coerce")
                    alkali_errors = [column for column in ("Na2O_err", "K2O_err") if column in df.columns]
                    if alkali_errors:
                        pyro_tas_frame["Total_Alkalis_err"] = np.sqrt(sum(pd.to_numeric(df[column], errors="coerce").fillna(0) ** 2 for column in alkali_errors))
                    fig = _apply_error_bars(fig, "SiO2", "Total_Alkalis", source_frame=pyro_tas_frame, settings=pyro_tas_error_settings)
                    _record_plot(fig, "Pyrolite TAS diagram", "pyro_tas_plot")
                except Exception as e:
                    st.error(f"Error creating enhanced TAS diagram: {str(e)}")
        else:
            st.error("❌ Required columns missing: SiO2, Na2O, K2O")
    
    with col2:
        if 'pyro_tas_plot' in st.session_state:
            st.session_state.pyro_tas_plot = render_plot_area_ratio(st.session_state.pyro_tas_plot, "visual_pyro_tas")
            st.plotly_chart(st.session_state.pyro_tas_plot, use_container_width=False, key="visual_pyro_tas")
        else:
            st.info("Configure enhanced TAS settings and click 'Create Enhanced TAS Diagram'")
    
    # Mineral Chemistry Analysis
    st.subheader("💎 Mineral Chemistry Analysis")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.write("**Mineral Chemistry Settings:**")
        
        mineral_types = ['olivine', 'plagioclase', 'orthopyroxene', 'clinopyroxene']
        selected_mineral = st.selectbox("Mineral type", mineral_types, key="pyro_mineral")
        
        if st.button("Calculate Mineral Chemistry", type="primary"):
            try:
                df_mineral = pyrolite_analyzer.calculate_mineral_chemistry(df, selected_mineral)
                st.session_state.mineral_data = df_mineral
                st.session_state.selected_mineral = selected_mineral
                st.success(f"✅ {selected_mineral.title()} chemistry calculated!")
            except Exception as e:
                st.error(f"Error calculating mineral chemistry: {str(e)}")
    
    with col2:
        if 'mineral_data' in st.session_state:
            mineral_data = st.session_state.mineral_data
            selected_mineral = st.session_state.selected_mineral
            
            # Display mineral-specific parameters
            if selected_mineral == 'olivine' and 'Fo' in mineral_data.columns:
                st.write("**Olivine Forsterite Content (Fo):**")
                st.dataframe(mineral_data[['Sample', 'Fo']].head(10))
            elif selected_mineral == 'plagioclase' and 'An' in mineral_data.columns:
                st.write("**Plagioclase Composition:**")
                plag_cols = ['Sample', 'An', 'Ab', 'Or']
                available_plag_cols = [col for col in plag_cols if col in mineral_data.columns]
                st.dataframe(mineral_data[available_plag_cols].head(10))
            else:
                st.info("No mineral chemistry data available for display")
        else:
            st.info("Calculate mineral chemistry to see results")
    
    # Advanced Normalization
    st.subheader("📊 Advanced Normalization")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.write("**Advanced Normalization Settings:**")
        
        # Reference compositions
        ref_options = ['Chondrite_PON', 'PrimitiveMantle_PM', 'MORB_SM89', 'OIB_SM89', 'UCC_RR', 'BCC_RR']
        norm_reference = st.selectbox("Reference composition", ref_options, key="pyro_norm_ref")
        
        # Element selection
        all_elements = ['La', 'Ce', 'Pr', 'Nd', 'Sm', 'Eu', 'Gd', 'Tb', 'Dy', 'Ho', 'Er', 'Tm', 'Yb', 'Lu',
                       'Ba', 'Th', 'U', 'Nb', 'Ta', 'Sr', 'Zr', 'Hf', 'Y']
        available_elements = [elem for elem in all_elements if elem in df.columns]
        
        selected_elements = st.multiselect(
            "Select elements to normalize",
            available_elements,
            default=available_elements[:10] if len(available_elements) > 10 else available_elements,
            key="pyro_norm_elements"
        )
        
        if st.button("Apply Advanced Normalization", type="primary"):
            try:
                df_normalized = pyrolite_analyzer.normalize_to_reference(df, norm_reference, selected_elements)
                st.session_state.normalized_data = df_normalized
                st.session_state.norm_reference = norm_reference
                st.success(f"✅ Normalization to {norm_reference} completed!")
            except Exception as e:
                st.error(f"Error applying normalization: {str(e)}")
    
    with col2:
        if 'normalized_data' in st.session_state:
            normalized_data = st.session_state.normalized_data
            norm_reference = st.session_state.norm_reference
            
            # Show normalized columns
            norm_cols = [col for col in normalized_data.columns if norm_reference.split('_')[-1] in col]
            
            if norm_cols:
                st.write(f"**Normalized Data ({norm_reference}):**")
                display_cols = ['Sample'] + norm_cols[:5]  # Show first 5 normalized columns
                st.dataframe(normalized_data[display_cols].head(10))
            else:
                st.info("No normalized data available for display")
        else:
            st.info("Apply advanced normalization to see results")

with tab5:
    st.subheader("🎨 Custom Plots")
    
    # Epsilon plots
    st.subheader("📐 Epsilon Plots")
    
    col1, col2 = st.columns([0.8, 2.2])
    
    with col1:
        st.write("**Epsilon Plot Settings:**")
        
        # Find epsilon columns
        epsilon_cols = [col for col in df.columns if col.startswith('ε')]
        
        if len(epsilon_cols) >= 2:
            epsilon_x = st.selectbox("X-axis epsilon", epsilon_cols, key="eps_x")
            epsilon_y = st.selectbox("Y-axis epsilon", epsilon_cols, index=1, key="eps_y")
            
            if _plot_action_button("Create Epsilon Plot", key="create_epsilon_plot"):
                fig = plotter.create_epsilon_plot(df, epsilon_x, epsilon_y, color_col, style_col, color_map, symbol_map)
                fig = _apply_error_bars(fig, epsilon_x, epsilon_y)
                _record_plot(fig, "Epsilon plot", "epsilon_plot")
        else:
            st.warning("⚠️ Epsilon values not found. Process data first to calculate epsilon values.")
    
    with col2:
        if 'epsilon_plot' in st.session_state:
            st.session_state.epsilon_plot = render_plot_area_ratio(st.session_state.epsilon_plot, "visual_epsilon")
            st.plotly_chart(st.session_state.epsilon_plot, use_container_width=False, key="visual_epsilon")
        else:
            st.info("Configure epsilon plot settings and click 'Create Epsilon Plot'")
    
    # Custom ratio plots
    st.subheader("📊 Custom Ratio Plots")
    
    col1, col2 = st.columns([0.8, 2.2])
    
    with col1:
        st.write("**Custom Ratio Settings:**")
        
        # Create custom ratios
        numerator = st.selectbox("Numerator", numeric_cols, key="ratio_num")
        denominator = st.selectbox("Denominator", numeric_cols, key="ratio_den")
        
        y_axis_custom = st.selectbox("Y-axis", numeric_cols, key="custom_y")
        
        if _plot_action_button("Create Custom Ratio Plot", key="create_custom_ratio_plot"):
            if numerator != denominator:
                # Calculate ratio
                df_custom = df.copy()
                ratio_name = f"{numerator}/{denominator}"
                df_custom[ratio_name] = df_custom[numerator] / df_custom[denominator]
                
                fig = plotter.create_scatter_plot(
                    df_custom, ratio_name, y_axis_custom, color_col=color_col,
                    color_map=color_map, style_col=style_col, symbol_map=symbol_map,
                    color_sequence=palette,
                )
                fig = _apply_error_bars(fig, ratio_name, y_axis_custom, source_frame=df_custom)
                _record_plot(fig, "Custom ratio plot", "custom_plot")
            else:
                st.error("Numerator and denominator must be different")
    
    with col2:
        if 'custom_plot' in st.session_state:
            st.session_state.custom_plot = render_plot_area_ratio(st.session_state.custom_plot, "visual_custom_ratio")
            st.plotly_chart(st.session_state.custom_plot, use_container_width=False, key="visual_custom_ratio")
        else:
            st.info("Configure custom ratio settings and click 'Create Custom Ratio Plot'")

# Export plots
st.header("Save and export")

col1, col2, col3 = st.columns(3)

with col1:
    if st.button("Export Current Plot as PNG", use_container_width=True):
        if 'current_plot' in st.session_state:
            # Note: In a real deployment, you would implement plot export functionality
            st.info("Plot export functionality would be implemented here")
        else:
            st.error("No current plot to export")

    if st.button("Export Current Plot as PDF", use_container_width=True):
        if 'current_plot' in st.session_state:
            st.info("PDF export functionality would be implemented here")
        else:
            st.error("No current plot to export")

with col3:
    if st.button("Export Current Plot as SVG", use_container_width=True):
        if 'current_plot' in st.session_state:
            st.info("SVG export functionality would be implemented here")
        else:
            st.error("No current plot to export")

# Plot gallery
st.subheader("Plot gallery")
if plot_registry:
    plot_names = list(plot_registry)
    if st.session_state.get("visual_plot_gallery_selection") not in plot_names:
        st.session_state["visual_plot_gallery_selection"] = plot_names[0]
    selected_plot = st.selectbox("Select plot to view", plot_names, key="visual_plot_gallery_selection")
    st.plotly_chart(plot_registry[selected_plot], use_container_width=False, key=f"visual_plot_gallery_{hashlib.sha1(selected_plot.encode()).hexdigest()[:12]}")
else:
    st.info("No plots created yet. Create some plots using the tabs above!")
