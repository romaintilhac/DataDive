import streamlit as st
from utils.navigation import render_page_intro, render_section_description, render_sidebar_navigation, render_workflow_continue

render_sidebar_navigation()
import pandas as pd
import numpy as np
import io
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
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


@st.cache_data(show_spinner=False, scope="session")
def _export_plot_image(figure_json, image_format, scale=2):
    """Render a plot to bytes before handing it to Streamlit's download widget."""
    return pio.from_json(figure_json).to_image(format=image_format, scale=scale)

st.title("7. Plots & diagrams")

# Initialize plotter and pyrolite analyzer
if 'plotter' not in st.session_state:
    st.session_state.plotter = GeochemicalPlotter()

if 'pyrolite_analyzer' not in st.session_state:
    st.session_state.pyrolite_analyzer = PyroliteAnalyzer()

plotter = st.session_state.plotter
pyrolite_analyzer = st.session_state.pyrolite_analyzer

# Check pyrolite availability
pyrolite_available = pyrolite_analyzer.check_availability()
pyrolite_reference_names = pyrolite_analyzer.reference_composition_names() if pyrolite_available else []

render_page_intro("Build diagrams with customizable axes, groups, colors, marker styles, and error bars.")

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
    if st.button("Open File upload", type="primary"):
        st.switch_page("pages/1_Data_Import.py")
    render_workflow_continue(7, completed=False)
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
render_section_description("Color by and Style by list only columns classified as metadata. Map raw columns as metadata in Module 4 to make them available here.")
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
                render_section_description("Choose a field in Color by to edit its category colors.")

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
                render_section_description("Choose a field in Style by to edit its marker shapes.")

plot_registry = st.session_state.setdefault("visual_plot_registry", {})
for _key in list(st.session_state.keys()):
    if _key.endswith("_plot"):
        _figure = st.session_state.get(_key)
        if hasattr(_figure, "to_plotly_json"):
            _base_name = _key.removesuffix("_plot").replace("_", " ").title()
            plot_registry.setdefault(_base_name, _figure)

def _add_to_gallery_button(figure, *, source_key, key, plot_type):
    if st.button("Add to gallery", key=f"add_to_gallery_{key}", icon="➕", use_container_width=True):
        gallery = st.session_state.setdefault("plot_gallery", {})
        base = str(plot_type).strip() or "Plot"
        name = base
        index = 2
        while name in gallery:
            name = f"{base} ({index})"
            index += 1
        source_frame = st.session_state.get(f"_plot_source_{source_key}")
        layout_meta = figure.layout.meta if isinstance(figure.layout.meta, dict) else {}
        gallery[name] = {
            "figure": figure,
            "data": source_frame.copy() if isinstance(source_frame, pd.DataFrame) else None,
            "dataset": st.session_state.get(f"_plot_dataset_{source_key}", ""),
            "plot_type": plot_type,
            "plot_area_ratio": float(layout_meta.get("datadive_plot_area_ratio", 1.5)),
        }
        st.success(f"Added **{name}** to the plot gallery.")


def _record_plot(figure, plot_type, legacy_key, source_frame=None):
    """Add a new named plot by default, or replace a target for an explicit update."""
    figure = apply_plot_style(figure, plot_style)
    source_frame = df if source_frame is None else source_frame
    st.session_state[f"_plot_source_{legacy_key}"] = source_frame.copy()
    st.session_state[f"_plot_dataset_{legacy_key}"] = st.session_state.get("visualization_dataset_selector", "")
    source_keys = st.session_state.setdefault("visual_plot_source_keys", {})
    ratio_prefixes = st.session_state.setdefault("visual_plot_ratio_prefixes", {})
    action = st.session_state.pop("_pending_plot_action", "create")
    if action == "update" and plot_registry:
        name = st.session_state.get("visual_plot_target", next(iter(plot_registry)))
        plot_registry[name] = figure
        source_keys[name] = legacy_key
        ratio_prefixes.setdefault(name, f"plot_stack_{hashlib.sha1(name.encode()).hexdigest()[:12]}")
        st.success(f"Updated plot {name}.")
    else:
        base_name = plot_type
        name = base_name
        index = 2
        while name in plot_registry:
            name = f"{base_name} ({index})"
            index += 1
        plot_registry[name] = figure
        source_keys[name] = legacy_key
        ratio_prefixes[name] = f"plot_stack_{hashlib.sha1(name.encode()).hexdigest()[:12]}"
        st.session_state["visual_plot_target"] = name
        st.success(f"Created plot {name}.")
    st.session_state[legacy_key] = figure
    st.session_state["current_plot"] = figure


def _mark_pyrolite_enhanced(figure):
    title = figure.layout.title.text or "Geochemical plot"
    if "Pyrolite enhanced" not in title:
        figure.update_layout(title=f"{title} · Pyrolite enhanced")
    return figure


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
        render_section_description(f"{label} · creates a new plot or replaces the selected plot.")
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
    settings = settings or {"enabled": False, "mode": "Use axis + suffix", "suffix": "_err", "x_column": None, "y_column": None}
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
    settings = settings or {"enabled": False, "mode": "Use axis + suffix", "suffix": "_err", "y_column": None}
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


def _render_ternary_error_controls(key_prefix, numeric_columns):
    """Controls for propagating component uncertainties into ternary fractions."""
    enabled = st.checkbox("Add propagated error bars", key=f"{key_prefix}_enabled")
    mode = st.radio(
        "Error values", ["Use component + suffix", "Choose columns manually"],
        horizontal=True, key=f"{key_prefix}_mode", disabled=not enabled,
    )
    suffix = ""
    error_columns = {}
    if mode == "Use component + suffix":
        suffix = st.text_input("Error-column suffix", value="_err", key=f"{key_prefix}_suffix", disabled=not enabled)
    else:
        cols = st.columns(3)
        for component, col in zip(("A", "B", "C"), cols):
            value = col.selectbox(
                f"{component} uncertainty", ["None"] + numeric_columns,
                key=f"{key_prefix}_{component.lower()}_column", disabled=not enabled,
            )
            error_columns[component] = None if value == "None" else value
    return {"enabled": enabled, "mode": mode, "suffix": suffix, "columns": error_columns}


def _apply_ternary_error_bars(figure, source_frame, components, settings):
    """Draw component-wise uncertainty intervals after propagating normalization."""
    if not settings.get("enabled"):
        return figure
    component_arrays = {name: {axis: [] for axis in ("A", "B", "C")} for name in ("A", "B", "C")}
    applied = 0
    for trace in figure.data:
        if not isinstance(trace, go.Scatterternary) or trace.customdata is None:
            continue
        custom = np.asarray(trace.customdata)
        if custom.ndim == 1:
            row_positions = custom
        else:
            row_positions = custom[:, 0]
        for a_value, b_value, c_value, row_position in zip(trace.a, trace.b, trace.c, row_positions):
            try:
                row = source_frame.iloc[int(row_position)]
                raw_values = np.asarray([pd.to_numeric(pd.Series([row[name]]), errors="coerce").iloc[0] for name in components], dtype=float)
            except (IndexError, TypeError, ValueError):
                continue
            total = raw_values.sum()
            if not np.isfinite(total) or total <= 0 or not np.isfinite(raw_values).all():
                continue
            normalized = raw_values / total * 100
            raw_errors = []
            for index, name in enumerate(components):
                component = ("A", "B", "C")[index]
                error_column = f"{name}{settings['suffix']}" if settings["mode"] == "Use component + suffix" else settings.get("columns", {}).get(component)
                if error_column and error_column in source_frame.columns:
                    error = pd.to_numeric(pd.Series([row[error_column]]), errors="coerce").iloc[0]
                    raw_errors.append(float(error) if pd.notna(error) and float(error) >= 0 else 0.0)
                else:
                    raw_errors.append(0.0)
            if not any(raw_errors):
                continue
            for index, component in enumerate(("A", "B", "C")):
                value = raw_values[index]
                variance = 0.0
                for error_index, raw_error in enumerate(raw_errors):
                    derivative = 100 * ((total - value) if error_index == index else -value) / (total ** 2)
                    variance += (derivative * raw_error) ** 2
                sigma = float(np.sqrt(variance))
                if sigma <= 0:
                    continue
                center = normalized[index]
                lower = max(0.0, center if plot_style["error_direction"] == "Positive only" else center - sigma)
                upper = min(100.0, center if plot_style["error_direction"] == "Negative only" else center + sigma)
                other = [i for i in range(3) if i != index]
                other_total = normalized[other].sum()
                if other_total <= 0:
                    continue
                for endpoint in (lower, upper):
                    point = normalized.copy()
                    point[index] = endpoint
                    point[other] = normalized[other] * ((100 - endpoint) / other_total)
                    for axis, value_at_endpoint in zip(("A", "B", "C"), point):
                        component_arrays[component][axis].append(float(value_at_endpoint))
                for axis in ("A", "B", "C"):
                    component_arrays[component][axis].append(None)
                applied += 1
    if not applied:
        st.info("No matching component uncertainty columns were found for these data.")
        return figure
    for component, arrays in component_arrays.items():
        if arrays["A"]:
            figure.add_trace(go.Scatterternary(
                a=arrays["A"], b=arrays["B"], c=arrays["C"],
                mode="lines+markers" if plot_style["error_cap"] > 0 else "lines",
                line={"color": plot_style["error_color"], "width": plot_style["error_thickness"]},
                marker={"color": plot_style["error_color"], "size": max(1, plot_style["error_cap"] * 1.5)},
                showlegend=False, hoverinfo="skip", name=f"{component} uncertainty",
                meta={"_datadive_ternary_error_trace": True},
            ))
    return figure

# Use the same numeric fields for both independent plot modes.
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
settings_column, stack_column = st.columns([1.15, 2])
with settings_column:
    st.header("Plot settings")
    # Independent plot modes plus a unified geochemical/Pyrolite workspace.
    tab_binary, tab_ternary, tab_geochemical, tab_custom = st.tabs(
        ["Binary", "Ternary", "Geochemical diagrams", "Custom plots"]
    )

    with tab_binary:
        st.subheader("🔍 Binary diagrams")
        col1 = st.container()
        with col1:
            st.write("**Axis and plot settings**")
            scatter_presets = ["General X–Y"] + (["Harker (Y vs SiO₂)"] if "SiO2" in numeric_cols else [])
            scatter_preset = st.selectbox("Binary plot preset", scatter_presets, key="scatter_plot_preset")
            x_options = ["SiO2"] if scatter_preset.startswith("Harker") and "SiO2" in numeric_cols else numeric_cols
            x_default = x_options.index("SiO2") if "SiO2" in x_options else 0
            x_axis_col, x_unit_col, log_x_col, x_label_col = st.columns([2, 1, 1, 2])
            x_axis = x_axis_col.selectbox("X-axis", x_options, index=x_default, key="scatter_x_axis")
            x_default_unit = "wt%" if x_axis in {"SiO2", "TiO2", "Al2O3", "FeO", "Fe2O3", "MnO", "MgO", "CaO", "Na2O", "K2O", "P2O5"} else ""
            x_unit = x_unit_col.text_input("X-axis unit", value=x_default_unit, key="scatter_x_unit")
            log_x = log_x_col.checkbox("Log X-axis", key="scatter_log_x")
            x_label = x_label_col.text_input("X-axis label", value=x_axis, key="scatter_x_label")

            y_default = 1 if len(numeric_cols) > 1 else 0
            y_axis_col, y_unit_col, log_y_col, y_label_col = st.columns([2, 1, 1, 2])
            y_axis = y_axis_col.selectbox("Y-axis", numeric_cols, index=y_default, key="scatter_y_axis")
            y_default_unit = "wt%" if y_axis in {"SiO2", "TiO2", "Al2O3", "FeO", "Fe2O3", "MnO", "MgO", "CaO", "Na2O", "K2O", "P2O5"} else ""
            y_unit = y_unit_col.text_input("Y-axis unit", value=y_default_unit, key="scatter_y_unit")
            log_y = log_y_col.checkbox("Log Y-axis", key="scatter_log_y")
            y_label = y_label_col.text_input("Y-axis label", value=y_axis, key="scatter_y_label")
            size_by = st.selectbox("Size by", ["None"] + numeric_cols, key="scatter_size_by")
            with st.expander("Error bars · optional", expanded=False):
                scatter_error_settings = _render_error_bar_controls("scatter_error", numeric_cols)
            if _plot_action_button("Create Binary Plot", key="create_binary_plot"):
                fig = plotter.create_scatter_plot(
                    df, x_axis, y_axis, color_col=color_col,
                    size_col=None if size_by == "None" else size_by,
                    log_x=log_x, log_y=log_y, color_map=color_map,
                    style_col=style_col, symbol_map=symbol_map,
                    x_label=f"{x_label} ({x_unit})" if x_unit.strip() else x_label,
                    y_label=f"{y_label} ({y_unit})" if y_unit.strip() else y_label,
                    color_sequence=palette,
                )
                fig = _apply_error_bars(fig, x_axis, y_axis, settings=scatter_error_settings)
                _record_plot(fig, "Binary plot", "current_plot")

    with tab_ternary:
        st.subheader("🔺 Ternary diagrams")
        render_section_description("Compositions are normalized to 100%. Axis units describe the input columns; uncertainty bars propagate component errors into the normalized proportions. Log axes do not apply to these normalized ternary coordinates.")
        col1 = st.container()
        with col1:
            st.write("**Components and plot settings**")
            preferred = [column for column in ["Na2O", "K2O", "CaO"] if column in numeric_cols]
            preferred.extend(column for column in numeric_cols if column not in preferred)
            component_cols = st.columns(3)
            a_variable = component_cols[0].selectbox("A component", numeric_cols, index=numeric_cols.index(preferred[0]), key="ternary_a")
            b_options = [column for column in numeric_cols if column != a_variable]
            b_default = preferred[1] if preferred[1] in b_options else b_options[0]
            b_variable = component_cols[1].selectbox("B component", b_options, index=b_options.index(b_default), key="ternary_b")
            c_options = [column for column in numeric_cols if column not in {a_variable, b_variable}]
            c_default = preferred[2] if preferred[2] in c_options else c_options[0]
            c_variable = component_cols[2].selectbox("C component", c_options, index=c_options.index(c_default), key="ternary_c")
            components = [a_variable, b_variable, c_variable]
            label_cols = st.columns(3)
            component_labels = [
                label_cols[i].text_input(f"{name} label", value=components[i], key=f"ternary_{name.lower()}_label")
                for i, name in enumerate(("A", "B", "C"))
            ]
            unit_defaults = ["wt%" if name in {"SiO2", "TiO2", "Al2O3", "FeO", "Fe2O3", "MnO", "MgO", "CaO", "Na2O", "K2O", "P2O5"} else "" for name in components]
            unit_cols = st.columns(3)
            component_units = [unit_cols[i].text_input(f"{name} unit", value=unit_defaults[i], key=f"ternary_{name.lower()}_unit") for i, name in enumerate(("A", "B", "C"))]
            component_size = st.selectbox("Size by", ["None"] + numeric_cols, key="ternary_size_by")
            with st.expander("Error bars · optional", expanded=False):
                ternary_error_settings = _render_ternary_error_controls("ternary_error", numeric_cols)
            if _plot_action_button("Create Ternary Plot", key="create_ternary_plot"):
                ternary_raw = df[components].apply(pd.to_numeric, errors="coerce")
                row_totals = ternary_raw.sum(axis=1, min_count=3)
                valid = ternary_raw.notna().all(axis=1) & ternary_raw.ge(0).all(axis=1) & row_totals.gt(0)
                if valid.any():
                    ternary_data = ternary_raw.loc[valid].div(row_totals.loc[valid], axis=0) * 100
                    ternary_data.columns = ["A", "B", "C"]
                    ternary_data["_datadive_row_position"] = np.flatnonzero(valid.to_numpy())
                    if color_col is not None:
                        ternary_data[color_col] = df.loc[valid, color_col].astype(str)
                    if style_col is not None:
                        ternary_data[style_col] = df.loc[valid, style_col].astype(str)
                    if component_size != "None":
                        ternary_data[component_size] = pd.to_numeric(df.loc[valid, component_size], errors="coerce")
                    size_col = None if component_size == "None" else component_size
                    hover_name = df.loc[valid, "Sample"] if "Sample" in df.columns else None
                    fig = px.scatter_ternary(
                        ternary_data, a="A", b="B", c="C", color=color_col,
                        symbol=style_col, size=size_col, size_max=18,
                        custom_data=["_datadive_row_position"], hover_name=hover_name,
                        color_discrete_map=color_map, symbol_map=symbol_map,
                        color_discrete_sequence=palette,
                    )
                    axis_titles = [f"{label} ({unit}) · normalized %" if unit.strip() else f"{label} · normalized %" for label, unit in zip(component_labels, component_units)]
                    fig.update_layout(
                        ternary={"aaxis": {"title": axis_titles[0]}, "baxis": {"title": axis_titles[1]}, "caxis": {"title": axis_titles[2]}},
                        title=" – ".join(axis_titles), template="plotly_white",
                    )
                    add_separate_encoding_legends(fig, ternary_data, color_col=color_col, style_col=style_col, color_map=color_map, symbol_map=symbol_map, ternary=True)
                    fig = _apply_ternary_error_bars(fig, df, components, ternary_error_settings)
                    _record_plot(fig, "Ternary plot", "ternary_plot")
                else:
                    st.warning("No rows have three non-negative components with a positive total.")

    with tab_geochemical:
        st.subheader("🧪 Geochemical diagrams")
        # REE Spider Plot
        st.subheader("🕷️ REE Spider Diagram")

        col1 = st.container()

        with col1:
            st.write("**REE Spider Settings:**")
            ree_engine_options = ["Standard"] + (["Pyrolite references"] if pyrolite_available else [])
            ree_engine = st.selectbox("Normalization", ree_engine_options, key="ree_engine")
            if ree_engine == "Standard":
                normalize_to = st.selectbox("Reference", ["chondrite", "primitive_mantle"], key="standard_ree_reference")
                sample_col = None
            else:
                normalize_to = st.selectbox(
                    "Reference composition", pyrolite_reference_names,
                    index=pyrolite_reference_names.index("Chondrite_PON") if "Chondrite_PON" in pyrolite_reference_names else 0,
                    key="standard_ree_pyrolite_reference",
                )
                sample_col = st.selectbox("Sample column", df.columns, index=df.columns.get_loc("Sample") if "Sample" in df.columns else 0, key="standard_ree_sample")
            with st.expander("Error bars · optional", expanded=False):
                ree_error_settings = _render_error_bar_controls("ree_error", numeric_cols, element_plot=True)

            if _plot_action_button("Create REE Spider Plot", key="create_ree_plot"):
                if ree_engine == "Standard":
                    fig = plotter.create_ree_spider_plot(df, normalize_to, color_col, style_col, color_map, symbol_map)
                    reference_values = CHONDRITE_VALUES if normalize_to == "chondrite" else PRIMITIVE_MANTLE_VALUES
                else:
                    fig = pyrolite_analyzer.create_ree_spider_plot(df, normalize_to, sample_col, color_col, style_col=style_col, color_map=color_map, symbol_map=symbol_map)
                    fig = _mark_pyrolite_enhanced(fig)
                    reference_values = None
                fig = _apply_element_error_bars(fig, df, reference_values, ree_error_settings)
                plot_label = "REE spider plot · Pyrolite enhanced" if ree_engine != "Standard" else "REE spider plot"
                _record_plot(fig, plot_label, "ree_plot")


        # Multi-element Plot
        st.subheader("🌐 Multi-element Plot")

        col1 = st.container()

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


    with tab_geochemical:
        # TAS diagram
        st.subheader("🌋 TAS Diagram")

        col1 = st.container()

        with col1:
            st.write("**TAS Diagram Settings:**")
            tas_engine_options = ["Standard"] + (["Pyrolite"] if pyrolite_available else [])
            tas_engine = st.selectbox("Implementation", tas_engine_options, key="tas_engine")
            with st.expander("Error bars · optional", expanded=False):
                tas_error_settings = _render_error_bar_controls("tas_error", numeric_cols)

            if all(col in df.columns for col in ['SiO2', 'Na2O', 'K2O']):
                st.success("✅ Required columns available: SiO2, Na2O, K2O")

                if _plot_action_button("Create TAS Diagram", key="create_tas_plot"):
                    if tas_engine == "Pyrolite":
                        fig = pyrolite_analyzer.create_tas_diagram(df, color_col, style_col=style_col, color_map=color_map, symbol_map=symbol_map)
                        fig = _mark_pyrolite_enhanced(fig)
                        alkali_axis = "Total_Alkalis"
                    else:
                        fig = plotter.create_classification_plot(df, 'TAS', color_col, style_col, color_map, symbol_map)
                        alkali_axis = "Total_Alkali"
                    tas_frame = df.copy()
                    tas_frame[alkali_axis] = pd.to_numeric(df["Na2O"], errors="coerce") + pd.to_numeric(df["K2O"], errors="coerce")
                    if "SiO2_err" in df.columns:
                        tas_frame["SiO2_err"] = pd.to_numeric(df["SiO2_err"], errors="coerce")
                    alkali_errors = [column for column in ("Na2O_err", "K2O_err") if column in df.columns]
                    if alkali_errors:
                        tas_frame[f"{alkali_axis}_err"] = np.sqrt(sum(pd.to_numeric(df[column], errors="coerce").fillna(0) ** 2 for column in alkali_errors))
                    fig = _apply_error_bars(fig, "SiO2", alkali_axis, source_frame=tas_frame, settings=tas_error_settings)
                    plot_label = "TAS diagram · Pyrolite enhanced" if tas_engine == "Pyrolite" else "TAS diagram"
                    _record_plot(fig, plot_label, "tas_plot")
            else:
                st.error("❌ Required columns missing: SiO2, Na2O, K2O")


        # AFM diagram
        st.subheader("🔺 AFM Diagram")

        col1 = st.container()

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


    with tab_geochemical:
        if not pyrolite_available:
            st.info("Pyrolite calculations are unavailable in this installation. The standard REE and classification plots remain available above.")
        else:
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
                norm_reference = st.selectbox(
                    "Reference composition", pyrolite_reference_names,
                    index=pyrolite_reference_names.index("Chondrite_PON") if "Chondrite_PON" in pyrolite_reference_names else 0,
                    key="pyro_norm_ref",
                )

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
    with tab_custom:
        st.subheader("🎨 Custom and isotope plots")

        st.markdown("### Epsilon diagrams")
        col1 = st.container()
        with col1:
            epsilon_cols = [col for col in df.columns if col.startswith("ε")]
            if len(epsilon_cols) >= 2:
                epsilon_x = st.selectbox("X-axis epsilon", epsilon_cols, key="eps_x")
                epsilon_y = st.selectbox("Y-axis epsilon", epsilon_cols, index=1, key="eps_y")
                with st.expander("Error bars · optional", expanded=False):
                    epsilon_error_settings = _render_error_bar_controls("epsilon_error", numeric_cols)
                if _plot_action_button("Create Epsilon Plot", key="create_epsilon_plot"):
                    fig = plotter.create_epsilon_plot(df, epsilon_x, epsilon_y, color_col, style_col, color_map, symbol_map)
                    fig = _apply_error_bars(fig, epsilon_x, epsilon_y, settings=epsilon_error_settings)
                    _record_plot(fig, "Epsilon plot", "epsilon_plot")
            else:
                st.info("Epsilon values are not in this dataset. Process the data first to calculate them.")

        st.markdown("### Custom binary diagram")
        render_section_description("Choose a measured column or a calculated ratio independently for each axis.")
        col1 = st.container()
        with col1:
            x_mode = st.radio("X-axis source", ["Column", "Ratio"], horizontal=True, key="custom_x_mode")
            if x_mode == "Column":
                x_controls = st.columns([2, 1, 1, 2])
                x_axis = x_controls[0].selectbox("X-axis", numeric_cols, key="custom_x_column")
                x_numerator = x_denominator = None
                x_default_unit = "wt%" if x_axis in {"SiO2", "TiO2", "Al2O3", "FeO", "Fe2O3", "MnO", "MgO", "CaO", "Na2O", "K2O", "P2O5"} else ""
            else:
                x_controls = st.columns([1.35, 1.35, 1, 1, 1.7])
                x_numerator = x_controls[0].selectbox("X numerator", numeric_cols, key="custom_x_numerator")
                x_denominator = x_controls[1].selectbox("X denominator", numeric_cols, key="custom_x_denominator")
                x_axis = "__datadive_custom_x_ratio"
                x_default_unit = ""
            unit_index, log_index, label_index = (1, 2, 3) if x_mode == "Column" else (2, 3, 4)
            x_unit = x_controls[unit_index].text_input("X-axis unit", value=x_default_unit, key="custom_x_unit")
            log_x = x_controls[log_index].checkbox("Log X-axis", key="custom_log_x")
            x_label = x_controls[label_index].text_input("X-axis label", value=x_axis if x_mode == "Column" else f"{x_numerator}/{x_denominator}", key="custom_x_label")

            y_mode = st.radio("Y-axis source", ["Column", "Ratio"], horizontal=True, key="custom_y_mode")
            if y_mode == "Column":
                y_controls = st.columns([2, 1, 1, 2])
                y_axis = y_controls[0].selectbox("Y-axis", numeric_cols, key="custom_y_column")
                y_numerator = y_denominator = None
                y_default_unit = "wt%" if y_axis in {"SiO2", "TiO2", "Al2O3", "FeO", "Fe2O3", "MnO", "MgO", "CaO", "Na2O", "K2O", "P2O5"} else ""
            else:
                y_controls = st.columns([1.35, 1.35, 1, 1, 1.7])
                y_numerator = y_controls[0].selectbox("Y numerator", numeric_cols, key="custom_y_numerator")
                y_denominator = y_controls[1].selectbox("Y denominator", numeric_cols, key="custom_y_denominator")
                y_axis = "__datadive_custom_y_ratio"
                y_default_unit = ""
            unit_index, log_index, label_index = (1, 2, 3) if y_mode == "Column" else (2, 3, 4)
            y_unit = y_controls[unit_index].text_input("Y-axis unit", value=y_default_unit, key="custom_y_unit")
            log_y = y_controls[log_index].checkbox("Log Y-axis", key="custom_log_y")
            y_label = y_controls[label_index].text_input("Y-axis label", value=y_axis if y_mode == "Column" else f"{y_numerator}/{y_denominator}", key="custom_y_label")
            size_by = st.selectbox("Size by", ["None"] + numeric_cols, key="custom_size_by")
            with st.expander("Error bars · optional", expanded=False):
                custom_error_settings = _render_error_bar_controls("custom_error", numeric_cols)
            if _plot_action_button("Create Custom Binary Plot", key="create_custom_ratio_plot"):
                df_custom = df.copy()
                ratio_suffix = custom_error_settings["suffix"]
                for axis_name, mode, numerator, denominator in (
                    (x_axis, x_mode, x_numerator, x_denominator),
                    (y_axis, y_mode, y_numerator, y_denominator),
                ):
                    if mode != "Ratio":
                        continue
                    numerator_values = pd.to_numeric(df_custom[numerator], errors="coerce")
                    denominator_values = pd.to_numeric(df_custom[denominator], errors="coerce")
                    ratio_values = numerator_values / denominator_values.replace(0, np.nan)
                    df_custom[axis_name] = ratio_values
                    if custom_error_settings["mode"] == "Use axis + suffix":
                        numerator_error = pd.to_numeric(df_custom.get(f"{numerator}{ratio_suffix}", pd.Series(np.nan, index=df.index)), errors="coerce")
                        denominator_error = pd.to_numeric(df_custom.get(f"{denominator}{ratio_suffix}", pd.Series(np.nan, index=df.index)), errors="coerce")
                        terms = []
                        if f"{numerator}{ratio_suffix}" in df_custom.columns:
                            terms.append((numerator_error / numerator_values.replace(0, np.nan)) ** 2)
                        if f"{denominator}{ratio_suffix}" in df_custom.columns:
                            terms.append((denominator_error / denominator_values.replace(0, np.nan)) ** 2)
                        if terms:
                            df_custom[f"{axis_name}{ratio_suffix}"] = ratio_values.abs() * np.sqrt(sum(terms))
                settings = dict(custom_error_settings)
                if settings["mode"] == "Use axis + suffix":
                    x_error_name = f"{x_axis}{ratio_suffix}"
                    y_error_name = f"{y_axis}{ratio_suffix}"
                    settings["x_column"] = x_error_name if x_error_name in df_custom.columns else None
                    settings["y_column"] = y_error_name if y_error_name in df_custom.columns else None
                    settings["mode"] = "Choose columns manually"
                size_column = None if size_by == "None" else size_by
                fig = plotter.create_scatter_plot(
                    df_custom, x_axis, y_axis, color_col=color_col, size_col=size_column,
                    log_x=log_x, log_y=log_y, color_map=color_map, style_col=style_col,
                    symbol_map=symbol_map, x_label=f"{x_label} ({x_unit})" if x_unit.strip() else x_label,
                    y_label=f"{y_label} ({y_unit})" if y_unit.strip() else y_label,
                    color_sequence=palette,
                )
                if custom_error_settings["mode"] == "Choose columns manually":
                    settings = custom_error_settings
                fig = _apply_error_bars(fig, x_axis, y_axis, source_frame=df_custom, settings=settings)
                _record_plot(fig, "Custom binary plot", "custom_plot", source_frame=df_custom)

with stack_column:
    if plot_registry:
        stack_names = list(plot_registry)
        stack_tabs = st.tabs(stack_names)
        source_keys = st.session_state.setdefault("visual_plot_source_keys", {})
        ratio_prefixes = st.session_state.setdefault("visual_plot_ratio_prefixes", {})
        for stack_name, stack_tab in zip(stack_names, stack_tabs):
            with stack_tab:
                stack_figure = plot_registry[stack_name]
                ratio_prefix = ratio_prefixes.setdefault(
                    stack_name, f"plot_stack_{hashlib.sha1(stack_name.encode()).hexdigest()[:12]}"
                )
                stack_figure = render_plot_area_ratio(stack_figure, ratio_prefix)
                plot_registry[stack_name] = stack_figure
                # Materialize the downloads during the app run. Passing a callable
                # directly to download_button defers generation until after the
                # page has rendered and turns Kaleido failures into a generic
                # "Failed to generate file for download" message.
                export_bytes = {}
                export_error = None
                try:
                    figure_json = stack_figure.to_json()
                    export_bytes["png"] = _export_plot_image(figure_json, "png", scale=2)
                    export_bytes["pdf"] = _export_plot_image(figure_json, "pdf", scale=1)
                except Exception as exc:
                    export_error = str(exc)
                st.plotly_chart(
                    stack_figure,
                    use_container_width=False,
                    key=f"plot_stack_{hashlib.sha1(stack_name.encode()).hexdigest()[:12]}",
                )
                export_name = re.sub(r"[^A-Za-z0-9._-]+", "_", stack_name).strip("_").lower() or "datadive_plot"
                gallery_col, png_col, pdf_col = st.columns([1.5, 1, 1])
                source_key = source_keys.get(stack_name)
                with gallery_col:
                    if source_key:
                        _add_to_gallery_button(
                            stack_figure,
                            source_key=source_key,
                            key=f"stack_{hashlib.sha1(stack_name.encode()).hexdigest()[:12]}",
                            plot_type=stack_name,
                        )
                with png_col:
                    if "png" in export_bytes:
                        st.download_button(
                            "Export PNG", data=export_bytes["png"],
                            file_name=f"{export_name}.png", mime="image/png",
                            key=f"plot_png_{hashlib.sha1(stack_name.encode()).hexdigest()[:12]}",
                            use_container_width=True,
                        )
                with pdf_col:
                    if "pdf" in export_bytes:
                        st.download_button(
                            "Export PDF", data=export_bytes["pdf"],
                            file_name=f"{export_name}.pdf", mime="application/pdf",
                            key=f"plot_pdf_{hashlib.sha1(stack_name.encode()).hexdigest()[:12]}",
                            use_container_width=True,
                        )
                if export_error:
                    st.error(f"Could not prepare PNG/PDF exports: {export_error}")
    else:
        st.info("Create a plot above to add it to this tabbed stack.")
render_workflow_continue(
    7,
    completed=bool(st.session_state.get("visual_plot_registry") or st.session_state.get("plot_gallery")),
)
