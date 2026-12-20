import streamlit as st
from utils.navigation import (
    render_page_intro,
    render_powered_badge,
    render_section_description,
    render_sidebar_navigation,
)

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
    apply_plot_area_ratio,
    apply_plot_style,
    render_plot_style_controls,
    sanitize_plot_dataframe,
)
from utils.dataset_registry import ensure_dataset_registry, activate_main_dataset
from utils.constants import CHONDRITE_VALUES, PRIMITIVE_MANTLE_VALUES
from utils.plot_formatting import format_oxide_formula, format_oxide_plot_label, render_dataframe, render_plotly_chart
from utils.plot_recipes import apply_plot_recipe, build_plot_recipe, read_plot_recipe
from utils.name_prompt import render_name_prompt, request_name_prompt


if "main_data" not in st.session_state:
    st.session_state.main_data = None
if "processed_data" not in st.session_state:
    st.session_state.processed_data = None


@st.cache_data(show_spinner=False, scope="session")
def _export_plot_image(figure_json, image_format, scale=2):
    """Render a plot to bytes before handing it to Streamlit's download widget."""
    return pio.from_json(figure_json).to_image(format=image_format, scale=scale)


def _default_axis_unit(column):
    return "wt%" if column in {
        "SiO2", "TiO2", "Al2O3", "FeO", "Fe2O3", "MnO", "MgO",
        "CaO", "Na2O", "K2O", "P2O5",
    } else ""


def _sync_axis_label(axis_state_key, label_key, unit_key, axis_source, label, unit=""):
    """Update the label and unit when the selected axis source changes."""
    previous_source_key = f"{axis_state_key}_label_source"
    if st.session_state.get(previous_source_key) != axis_source:
        st.session_state[label_key] = format_oxide_formula(label)
        st.session_state[unit_key] = unit
        st.session_state[previous_source_key] = axis_source

st.title("📊 Plots & diagrams")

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
if pyrolite_available:
    render_powered_badge("🧪 Pyrolite enhanced", "https://pyrolite.readthedocs.io/", "pyrolite")

render_page_intro("Create and customize diagrams from datasets in your library.")

dataset_library = ensure_dataset_registry()
dataset_names = list(dataset_library)
if dataset_names:
    if st.session_state.get("visualization_dataset_selector") not in dataset_names:
        st.session_state["visualization_dataset_selector"] = dataset_names[0]
    selected_name = st.session_state["visualization_dataset_selector"]
    if selected_name != st.session_state.get("main_dataset_name"):
        activate_main_dataset(selected_name)

# Check if data is loaded
if st.session_state.main_data is None:
    st.warning("⚠️ No data loaded. Please upload data first.")
    if st.button("Open File upload", type="primary"):
        st.switch_page("pages/1_Data_Import.py")
    st.stop()

# Use processed data if available, otherwise use main data
if st.session_state.get("analysis_data") is not None:
    df = st.session_state.analysis_data.copy()
    source_mode = "filtered"
    data_status_message = f"Using the filtered dataset from Data query · {len(df):,} records."
elif 'processed_data' in st.session_state and st.session_state.processed_data is not None:
    df = st.session_state.processed_data.copy()
    source_mode = "processed"
    data_status_message = "Using processed data with calculated parameters."
else:
    df = st.session_state.main_data.copy()
    source_mode = "raw"
    data_status_message = "Using raw data. Process it first to add calculated plot options."

dataset_library = ensure_dataset_registry()
main_dataset_name = st.session_state.get("main_dataset_name", "Main analysis")
source_selection_key = "visualization_source_datasets"
source_defaults = [selected_name]
source_defaults.extend(
    name for name in st.session_state.get("comparison_dataset_names", [])
    if name in dataset_library and name != selected_name
)
if source_selection_key not in st.session_state:
    st.session_state[source_selection_key] = source_defaults
selected_source_names = [
    name for name in st.session_state.get(source_selection_key, []) if name in dataset_library
]
if selected_name not in selected_source_names:
    selected_source_names.insert(0, selected_name)
st.session_state[source_selection_key] = selected_source_names
source_frames = {selected_name: df.copy()}
for source_name in selected_source_names:
    if source_name == selected_name:
        continue
    entry = dataset_library.get(source_name, {})
    source_data = entry.get("data")
    if isinstance(source_data, pd.DataFrame):
        source_frames[source_name] = source_data.copy()
selected_source_names = [name for name in selected_source_names if name in source_frames]
df = pd.concat(
    [source_frames[name].assign(__datadive_source=name) for name in selected_source_names],
    ignore_index=True, sort=False,
) if selected_source_names else df.copy()
df = sanitize_plot_dataframe(df)
if len(selected_source_names) > 1:
    data_status_message += f" Plotting {len(selected_source_names)} dataset source layers."

# Each source can group only by its own metadata fields.
metadata_columns = set()
for source_name in selected_source_names:
    metadata_columns.update(dataset_library.get(source_name, {}).get("metadata_columns", []))
metadata_columns.add("__datadive_source")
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

recipe_context = {
    "dataset": selected_name,
    "source_mode": source_mode,
    "row_count": len(df),
    "columns": [str(column) for column in df.columns],
    "numeric_columns": [str(column) for column in df.select_dtypes(include=[np.number]).columns],
    "encoding_fields": encoding_options,
    "comparison_datasets": sorted(name for name in selected_source_names if name != selected_name),
    "query_datasets": sorted(st.session_state.get("query_dataset_names", [])),
}
with st.expander("Plot recipes", expanded=bool(st.session_state.get("plot_recipe_notice"))):
    st.markdown(
        "Save and reuse plot settings for this dataset and data view. Inspired by "
        "[Kaligeos’ diagram settings](https://kaligeos.com/)."
    )
    recipe_name = st.text_input(
        "Recipe name", value=f"{selected_name} plot recipe", key="plot_recipe_name",
    )
    safe_recipe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", recipe_name.strip()).strip("_") or "datadive_plot_recipe"
    recipe_bytes = build_plot_recipe(
        st.session_state,
        dataset_name=recipe_context["dataset"],
        source_mode=recipe_context["source_mode"],
        row_count=recipe_context["row_count"],
        columns=recipe_context["columns"],
        numeric_columns=recipe_context["numeric_columns"],
        encoding_fields=recipe_context["encoding_fields"],
        comparison_datasets=recipe_context["comparison_datasets"],
        query_datasets=recipe_context["query_datasets"],
    )
    st.download_button(
        "Download current plot settings",
        data=recipe_bytes,
        file_name=f"{safe_recipe_name}.json",
        mime="application/json",
        key="download_plot_recipe",
        disabled=not recipe_name.strip(),
    )
    recipe_upload = st.file_uploader(
        "Load plot settings (.json)", type=["json"], max_upload_size=1,
        key="load_plot_recipe_file",
    )
    if st.session_state.get("plot_recipe_notice"):
        st.success(st.session_state.pop("plot_recipe_notice"))
    if st.button(
        "Apply recipe settings",
        key="apply_plot_recipe",
        disabled=recipe_upload is None,
    ):
        try:
            loaded_recipe = read_plot_recipe(recipe_upload.getvalue())
            comparable_context = {
                key: loaded_recipe.get(key, [] if key.endswith("_datasets") else None)
                for key in recipe_context
            }
            if comparable_context != recipe_context:
                st.error(
                    "No settings were changed. This recipe was saved for a different dataset, "
                    "data view, row count, or set of columns. Select its original data context "
                    "before loading it."
                )
            else:
                count = apply_plot_recipe(loaded_recipe, st.session_state)
                st.session_state["plot_recipe_notice"] = (
                    f"Loaded {count} plot settings. Review them below, then create a plot when ready."
                )
                st.rerun()
        except ValueError as exc:
            st.error(f"Could not load plot recipe: {exc}")

st.markdown(
    """<style>
    .st-key-plot-main-controls {
        background:#f3f5f7;
        border:1px solid #e3e7eb !important;
        border-radius:.75rem;
        padding:1.15rem 1.4rem;
        margin:.35rem 0 1rem;
    }
    .st-key-plot-main-controls [data-testid="stMarkdownContainer"] h3 {
        margin-top:0;
        color:#263b4d;
    }
    </style>""",
    unsafe_allow_html=True,
)
plot_control_box = st.container(key="plot-main-controls", border=True)
with plot_control_box:
    st.markdown("### Plot controls")
    st.markdown("#### Dataset selection")
    selected_source_names = st.multiselect(
        "Plot source datasets", dataset_names, key=source_selection_key,
        help="Each selected dataset is added as a separate layer with its own grouping and marker settings.",
    )
    if dataset_names:
        selected_name = st.selectbox(
            "Main dataset / data view", dataset_names,
            index=dataset_names.index(st.session_state["visualization_dataset_selector"]),
            key="visualization_dataset_selector",
        )
    else:
        st.info("Add a dataset to your library to begin plotting.")
    st.info(data_status_message)
marker_symbols = [
    "circle", "square", "diamond", "cross", "x", "triangle-up", "triangle-down",
    "star", "hexagon", "pentagon", "hourglass", "bowtie", "triangle-left", "triangle-right",
]
marker_symbol_glyphs = {
    "circle": "●", "square": "■", "diamond": "◆", "cross": "+", "x": "×",
    "triangle-up": "▲", "triangle-down": "▼", "star": "★", "hexagon": "⬢",
    "pentagon": "⬟", "hourglass": "⧖", "bowtie": "⋈",
    "triangle-left": "◀", "triangle-right": "▶",
}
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


color_map = {}
symbol_map = {}
source_marker_styles = {}
source_layer_configs = {}
source_palette_for_plot = _available_palette("Plotly")
with plot_control_box:
    st.markdown("#### Dataset source layers")
    staged_frames = {}
    for source_index, source_name in enumerate(selected_source_names):
        source_frame = source_frames[source_name].copy()
        source_metadata = set(dataset_library.get(source_name, {}).get("metadata_columns", []))
        source_group_options = [column for column in source_frame.columns if column in source_metadata]
        if "Dataset_Name" in source_frame.columns and "Dataset_Name" not in source_group_options:
            source_group_options.append("Dataset_Name")
        source_token = hashlib.sha1(source_name.encode("utf-8")).hexdigest()[:10]
        with st.expander(f"{source_name} · source settings", expanded=True):
            group_cols = st.columns(2, gap="large")
            default_color = color_saved if source_index == 0 and color_saved in source_group_options else "None"
            default_style = style_saved if source_index == 0 and style_saved in source_group_options else "None"
            color_field_key = f"source_color_field_{source_token}"
            style_field_key = f"source_style_field_{source_token}"
            valid_source_fields = {"None", *source_group_options}
            for field_key in (color_field_key, style_field_key):
                if st.session_state.get(field_key) not in valid_source_fields:
                    st.session_state.pop(field_key, None)
            source_color_field = group_cols[0].selectbox(
                "Primary grouping (color)", ["None", *source_group_options],
                index=(1 + source_group_options.index(default_color)) if default_color != "None" else 0,
                key=color_field_key,
                format_func=format_oxide_formula,
            )
            source_style_field = group_cols[1].selectbox(
                "Secondary grouping (marker)", ["None", *source_group_options],
                index=(1 + source_group_options.index(default_style)) if default_style != "None" else 0,
                key=style_field_key,
                format_func=format_oxide_formula,
            )
            default_color_key = f"source_default_color_{source_token}"
            default_symbol_key = f"source_base_symbol_{source_token}"
            default_source_color = st.session_state.get(default_color_key, "#4C78A8")
            base_symbol = st.session_state.get(default_symbol_key, marker_symbols[source_index % len(marker_symbols)])
            palette_state_key = f"source_palette_{source_token}"
            palette_options = palette_names + list(st.session_state.get("imported_color_palettes", {}))
            if st.session_state.get(palette_state_key) not in palette_options:
                st.session_state[palette_state_key] = palette_names[source_index % len(palette_names)]
            color_values = list(dict.fromkeys(str(value) for value in source_frame[source_color_field].dropna().tolist())) if source_color_field != "None" else []
            style_values = list(dict.fromkeys(str(value) for value in source_frame[source_style_field].dropna().tolist())) if source_style_field != "None" else []
            color_assignment_column, marker_assignment_column = st.columns(2, gap="large")
            with color_assignment_column:
                with st.expander(
                    f"Primary grouping assignments · {source_color_field}",
                    expanded=source_color_field != "None",
                ):
                    if source_color_field == "None":
                        default_source_color = st.color_picker(
                            "Default source color", default_source_color, key=default_color_key,
                            help="Used when this dataset has no primary grouping.",
                        )
                    if source_color_field != "None":
                        palette_options = palette_names + list(st.session_state.get("imported_color_palettes", {}))
                        if st.session_state.get(palette_state_key) not in palette_options:
                            st.session_state[palette_state_key] = palette_names[source_index % len(palette_names)]
                        palette_name = st.selectbox("Palette", palette_options, key=palette_state_key)
                        source_palette = _available_palette(palette_name)
                        palette_file = st.file_uploader(
                            "Import palette (JSON, CSV, TXT)", type=["json", "csv", "txt"],
                            key=f"source_palette_file_{source_token}",
                            help="Provide a list of hex colors for this source.",
                        )
                        if palette_file is not None:
                            try:
                                signature = hashlib.sha1(palette_file.getvalue()).hexdigest()
                                signature_key = f"source_palette_signature_{source_token}"
                                if signature != st.session_state.get(signature_key):
                                    suffix = palette_file.name.rsplit(".", 1)[-1].lower()
                                    raw = palette_file.getvalue().decode("utf-8-sig")
                                    if suffix == "json":
                                        payload = json.loads(raw)
                                        if isinstance(payload, dict):
                                            payload = payload.get("colors", list(payload.values()))
                                        imported_colors = payload if isinstance(payload, list) else []
                                    elif suffix == "csv":
                                        imported_colors = pd.read_csv(io.StringIO(raw), header=None, dtype=str).fillna("").values.flatten().tolist()
                                    else:
                                        imported_colors = raw.splitlines()
                                    imported_colors = [str(value).strip() for value in imported_colors if str(value).strip()]
                                    if imported_colors and imported_colors[0].casefold() in {"color", "colour", "hex", "hex color", "hex colour"}:
                                        imported_colors = imported_colors[1:]
                                    if imported_colors and all(re.fullmatch(r"#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})", value) for value in imported_colors):
                                        label = f"Imported: {source_name} · {palette_file.name}"
                                        st.session_state.setdefault("imported_color_palettes", {})[label] = imported_colors
                                        st.session_state[signature_key] = signature
                                        st.success(f"Imported {len(imported_colors)} colors for {source_name}.")
                                    else:
                                        st.error("Palette import expects one or more #RGB or #RRGGBB colors.")
                            except Exception as exc:
                                st.error(f"Could not read the color palette: {exc}")
                    else:
                        source_palette = _available_palette(palette_names[source_index % len(palette_names)])
                    if source_index == 0:
                        source_palette_for_plot = source_palette
                    if source_color_field != "None" and color_values and len(color_values) <= 100:
                        assignment_columns = st.columns(2, gap="small")
                        for category_index, value in enumerate(color_values):
                            key_label = f"{source_name} · {value}" if len(selected_source_names) > 1 else value
                            category_key = hashlib.sha1(f"{source_token}|{value}".encode()).hexdigest()[:10]
                            default_color_hex = _palette_color_to_hex(source_palette[category_index % len(source_palette)])
                            color_map[key_label] = assignment_columns[category_index % 2].color_picker(
                                value, default_color_hex, key=f"source_color_{source_token}_{category_key}",
                            )
                    elif source_color_field != "None" and color_values:
                        st.info(f"{len(color_values):,} categories use automatic palette colors.")
                    elif source_color_field == "None":
                        render_section_description("Choose a primary grouping above to assign category colors.")

            with marker_assignment_column:
                with st.expander(
                    f"Secondary grouping assignments · {source_style_field}",
                    expanded=source_style_field != "None",
                ):
                    if source_style_field == "None":
                        base_symbol = st.selectbox(
                            "Default marker", marker_symbols,
                            index=marker_symbols.index(base_symbol), key=default_symbol_key,
                            format_func=lambda symbol: f"{marker_symbol_glyphs[symbol]} {symbol}",
                            help="Used when this dataset has no secondary marker grouping.",
                        )
                    marker_controls = st.columns(3)
                    marker_size = marker_controls[0].slider("Marker size", 3, 18, 10, key=f"source_marker_size_{source_token}")
                    marker_edge = marker_controls[1].color_picker("Marker edge", "#202020", key=f"source_marker_edge_{source_token}")
                    marker_edge_width = marker_controls[2].slider("Edge width", 0, 5, 1, key=f"source_marker_edge_width_{source_token}")
                    source_marker_styles[source_name] = {
                        "size": marker_size, "edge": marker_edge, "edge_width": marker_edge_width,
                        "symbol": base_symbol, "color": default_source_color,
                    }
                    if style_values and len(style_values) <= 100:
                        assignment_columns = st.columns(2, gap="small")
                        for category_index, value in enumerate(style_values):
                            key_label = f"{source_name} · {value}" if len(selected_source_names) > 1 else value
                            category_key = hashlib.sha1(f"{source_token}|{value}".encode()).hexdigest()[:10]
                            symbol_map[key_label] = assignment_columns[category_index % 2].selectbox(
                                value, marker_symbols, index=category_index % len(marker_symbols),
                                key=f"source_symbol_{source_token}_{category_key}",
                                format_func=lambda symbol: f"{marker_symbol_glyphs[symbol]} {symbol}",
                            )
                    elif style_values:
                        st.info(f"{len(style_values):,} categories use automatic marker shapes.")
                    elif source_style_field == "None":
                        render_section_description("Choose a secondary grouping above to assign marker shapes.")

            source_layer_configs[source_name] = {
                "color_field": None if source_color_field == "None" else source_color_field,
                "style_field": None if source_style_field == "None" else source_style_field,
                "palette": source_palette,
            }
        staged_frames[source_name] = source_frame

    use_color_encoding = len(selected_source_names) > 1 or any(
        config["color_field"] for config in source_layer_configs.values()
    )
    use_style_encoding = len(selected_source_names) > 1 or any(
        config["style_field"] for config in source_layer_configs.values()
    )
    color_col = "__datadive_plot_color" if use_color_encoding else None
    style_col = "__datadive_plot_style" if use_style_encoding else None
    for source_name, source_frame in staged_frames.items():
        config = source_layer_configs[source_name]
        source_token = hashlib.sha1(source_name.encode("utf-8")).hexdigest()[:10]
        color_labels, style_labels = [], []
        if use_color_encoding:
            if config["color_field"]:
                for value in source_frame[config["color_field"]]:
                    raw = str(value) if pd.notna(value) else "Missing"
                    color_labels.append(f"{source_name} · {raw}" if len(selected_source_names) > 1 else raw)
            else:
                color_labels = [source_name] * len(source_frame)
                if source_name not in color_map:
                    color_map[source_name] = source_marker_styles[source_name]["color"]
        if use_style_encoding:
            if config["style_field"]:
                for value in source_frame[config["style_field"]]:
                    raw = str(value) if pd.notna(value) else "Missing"
                    style_labels.append(f"{source_name} · {raw}" if len(selected_source_names) > 1 else raw)
            else:
                style_labels = [source_name] * len(source_frame)
                symbol_map[source_name] = source_marker_styles[source_name]["symbol"]
        if color_col:
            source_frame[color_col] = color_labels
        if style_col:
            source_frame[style_col] = style_labels
    df = sanitize_plot_dataframe(pd.concat(list(staged_frames.values()), ignore_index=True, sort=False))
    palette = source_palette_for_plot
    color_by = source_layer_configs[selected_source_names[0]]["color_field"] if selected_source_names else None
    style_by = source_layer_configs[selected_source_names[0]]["style_field"] if selected_source_names else None
    st.session_state.analysis_group_column = color_by or "None"
plot_registry = st.session_state.setdefault("visual_plot_registry", {})
batch_plot_registry = st.session_state.setdefault("batch_plot_registry", {})
for _name, _figure in list(plot_registry.items()):
    _meta = _figure.layout.meta if isinstance(_figure.layout.meta, dict) else {}
    if _meta.get("datadive_batch_figure"):
        batch_plot_registry.setdefault(_name, _figure)
        del plot_registry[_name]
for _key in list(st.session_state.keys()):
    if _key.endswith("_plot") and _key != "current_plot":
        _figure = st.session_state.get(_key)
        if hasattr(_figure, "to_plotly_json"):
            _base_name = _key.removesuffix("_plot").replace("_", " ").title()
            plot_registry.setdefault(_base_name, _figure)
# The legacy current_plot pointer is not a named plot and should never create
# a separate "Current" tab in the stack.
plot_registry.pop("Current", None)


@st.dialog("Delete selected plot?")
def _confirm_visual_plot_delete(plot_name):
    st.write(f"Delete **{plot_name}** from this plot stack?")
    confirm_col, cancel_col = st.columns(2)
    with confirm_col:
        if st.button("❌ Delete plot", type="primary", key=f"confirm_delete_visual_plot_{hashlib.sha1(plot_name.encode()).hexdigest()[:10]}", width="stretch"):
            registry = st.session_state.setdefault("visual_plot_registry", {})
            removed_figure = registry.pop(plot_name, None)
            ratios = st.session_state.setdefault("visual_plot_ratio_prefixes", {})
            ratios.pop(plot_name, None)
            if st.session_state.get("latest_plot_name") == plot_name:
                st.session_state["latest_plot_name"] = next(iter(registry), None)
            if st.session_state.get("visual_plot_target") == plot_name:
                st.session_state["visual_plot_target"] = next(iter(registry), None)
            if removed_figure is not None:
                for key in list(st.session_state.keys()):
                    if key.endswith("_plot") and st.session_state.get(key) is removed_figure:
                        st.session_state.pop(key, None)
                if st.session_state.get("current_plot") is removed_figure:
                    st.session_state["current_plot"] = next(iter(registry.values()), None)
            st.rerun()
    with cancel_col:
        if st.button("Cancel", key=f"cancel_delete_visual_plot_{hashlib.sha1(plot_name.encode()).hexdigest()[:10]}", width="stretch"):
            st.rerun()


def _rename_visual_plot(old_name, new_name):
    registry = st.session_state.setdefault("visual_plot_registry", {})
    if new_name in registry and new_name != old_name:
        raise ValueError(f"A plot named {new_name!r} already exists.")
    figure = registry.pop(old_name)
    registry[new_name] = figure
    ratios = st.session_state.setdefault("visual_plot_ratio_prefixes", {})
    if old_name in ratios:
        ratios[new_name] = ratios.pop(old_name)
    for key in ("latest_plot_name", "visual_plot_target"):
        if st.session_state.get(key) == old_name:
            st.session_state[key] = new_name
    return f"Renamed plot to **{new_name}**."

_active_plot_message = None
_pending_plot_completion = None

def _record_plot(figure, plot_type, legacy_key):
    """Add a new named plot by default, or replace a target for an explicit update."""
    global _pending_plot_completion
    figure = apply_plot_style(figure, plot_style, include_marker_style=False)
    caption_groups_seen = set()
    for trace in figure.data:
        trace_name = str(getattr(trace, "name", ""))
        source_name = next((
            name for name in sorted(source_marker_styles, key=len, reverse=True)
            if len(source_marker_styles) == 1
            or trace_name == name
            or trace_name.startswith(f"{name} ·")
            or f", {name} ·" in trace_name
        ), None)
        if source_name is None:
            continue
        source_config = source_layer_configs.get(source_name, {})
        marker_style = source_marker_styles[source_name]
        legend_group = str(getattr(trace, "legendgroup", "") or "")
        if legend_group in {"datadive_color", "datadive_style"}:
            grouping_kind = "color" if legend_group == "datadive_color" else "marker"
            grouping_field = source_config.get("color_field" if grouping_kind == "color" else "style_field")
            group_key = f"{source_name} · {grouping_kind}"
            trace.legendgroup = group_key
            if group_key not in caption_groups_seen:
                trace.legendgrouptitle = {"text": f"{source_name} · {grouping_kind.title()}: {grouping_field}"}
                caption_groups_seen.add(group_key)
        elif getattr(trace, "showlegend", False):
            group_key = f"{source_name} · data · {legend_group or trace_name}"
            trace.legendgroup = group_key
            if group_key not in caption_groups_seen:
                caption_title = source_name
                if source_config.get("color_field"):
                    caption_title += f" · Color: {source_config['color_field']}"
                if source_config.get("style_field"):
                    caption_title += f" · Marker: {source_config['style_field']}"
                trace.legendgrouptitle = {"text": caption_title}
                caption_groups_seen.add(group_key)
        if getattr(trace, "marker", None) is not None:
            marker_update = {"line": {"color": marker_style["edge"], "width": marker_style["edge_width"]}}
            if source_config.get("style_field") is None:
                marker_update["symbol"] = marker_style["symbol"]
            if source_config.get("color_field") is None:
                marker_update["color"] = marker_style["color"]
            marker_size = getattr(trace.marker, "size", None)
            if marker_size is None or isinstance(marker_size, (int, float)):
                marker_update["size"] = marker_style["size"]
            trace.marker.update(marker_update)
        if source_config.get("color_field") is None and getattr(trace, "type", None) == "scatter":
            trace.line.color = marker_style["color"]
    ratio_prefixes = st.session_state.setdefault("visual_plot_ratio_prefixes", {})
    action = st.session_state.pop("_pending_plot_action", "create")
    if action == "update" and plot_registry:
        name = st.session_state.get("visual_plot_target", next(iter(plot_registry)))
        plot_registry[name] = figure
        ratio_prefixes.setdefault(name, f"plot_stack_{hashlib.sha1(name.encode()).hexdigest()[:12]}")
    else:
        base_name = st.session_state.pop("_pending_plot_name", "").strip() or plot_type
        name = base_name
        index = 2
        while name in plot_registry:
            name = f"{base_name} ({index})"
            index += 1
        plot_registry[name] = figure
        ratio_prefixes[name] = f"plot_stack_{hashlib.sha1(name.encode()).hexdigest()[:12]}"
        st.session_state["visual_plot_target"] = name
    st.session_state[legacy_key] = figure
    st.session_state["current_plot"] = figure
    st.session_state["latest_plot_name"] = name
    completed_action = "Updated" if action == "update" else "Created"
    _pending_plot_completion = {"name": name, "action": completed_action}


def _mark_pyrolite_enhanced(figure):
    title = figure.layout.title.text or "Geochemical plot"
    if "Pyrolite enhanced" not in title:
        figure.update_layout(title=f"{title} · Pyrolite enhanced")
    return figure


def _plot_action_button(label, *, key):
    global _active_plot_message
    suggested_name = label.removeprefix("Create ").strip()
    new_plot_name = st.text_input(
        "New plot name", value=suggested_name, key=f"{key}_new_name",
        help="This name identifies the plot in the plot stack and gallery.",
    )
    render_section_description(f"{label} · creates a new plot or replaces the selected plot.")
    action_cols = st.columns(2)
    with action_cols[0]:
        create_clicked = st.button(
            "Create new plot", type="primary", key=f"{key}_create", width="stretch",
        )
    target = None
    with action_cols[1]:
        if plot_registry:
            plot_names = list(plot_registry)
            if st.session_state.get("visual_plot_target") not in plot_names:
                st.session_state["visual_plot_target"] = plot_names[0]
            target = st.selectbox("Selected plot", plot_names, key=f"{key}_target", label_visibility="collapsed")
        update_clicked = st.button(
            "Update selected plot", key=f"{key}_update", width="stretch",
            disabled=not plot_registry,
        )
    if create_clicked:
        st.session_state["_pending_plot_name"] = new_plot_name.strip() or suggested_name
        st.session_state["_pending_plot_action"] = "create"
        _active_plot_message = st.empty()
        _active_plot_message.info(f"⏳ Preparing and displaying **{st.session_state['_pending_plot_name']}**…")
        return True
    if update_clicked and target:
        st.session_state["visual_plot_target"] = target
        st.session_state["_pending_plot_action"] = "update"
        _active_plot_message = st.empty()
        _active_plot_message.info(f"⏳ Updating and displaying **{target}**…")
        return True
    return False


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
st.markdown(
    """<style>
    [class*="st-key-plot-mode-card-"], [class*="st-key-plot-mode-active-"] {
        background:#fff;
        border:1px solid #e3e7eb !important;
        border-radius:.7rem;
        padding:.5rem .65rem;
        min-height:8rem;
    }
    [class*="st-key-plot-mode-active-"] {
        background:#f3f7fb;
        border:2px solid #527b9f !important;
    }
    [class*="st-key-plot-mode-card-"] [data-testid="stMarkdownContainer"] h4,
    [class*="st-key-plot-mode-active-"] [data-testid="stMarkdownContainer"] h4 {
        min-height:2.25rem;
        margin:.1rem 0 .25rem;
        font-size:.98rem;
        line-height:1.2;
        color:#263b4d;
    }
    </style>""",
    unsafe_allow_html=True,
)
st.markdown("### Choose a plot type")
plot_mode_options = [
    ("Binary", "🔍 Binary diagrams", "Compare two variables on X and Y axes."),
    ("Ternary", "🔺 Ternary diagrams", "Compare three components normalized to 100%."),
    ("Distributions", "📦 Distributions", "Explore frequencies, spread, and grouped values."),
    ("Geochemical diagrams", "🧪 Geochemical diagrams", "Create REE, TAS, AFM, and multi-element plots."),
    ("Custom plots", "🎨 Custom and isotope plots", "Build custom axes, ratios, or isotope diagrams."),
]
active_plot_mode = st.session_state.setdefault("visualization_plot_mode", "Binary")
for start in range(0, len(plot_mode_options), 5):
    plot_mode_columns = st.columns(5, gap="small")
    for column, (mode, title, description) in zip(
        plot_mode_columns, plot_mode_options[start:start + 5],
    ):
        with column:
            is_active = active_plot_mode == mode
            mode_key = mode.replace(" ", "_").lower()
            card_key = f"plot-mode-{'active' if is_active else 'card'}-{mode_key}"
            with st.container(key=card_key, border=True):
                st.markdown(f"#### {title}")
                st.caption(description)
                if not is_active and st.button(
                    "Choose", key=f"choose_plot_mode_{mode_key}",
                    type="secondary", width="stretch",
                ):
                    st.session_state.visualization_plot_mode = mode
                    # Stop this run immediately so earlier cards cannot retain the old active frame.
                    st.rerun()

plot_style = render_plot_style_controls(
    include_marker_controls=False, include_plot_area_ratio=True,
)
_plot_style_signature = tuple(sorted(plot_style.items()))
_previous_plot_style_signature = st.session_state.get("visual_plot_style_signature")
_plot_style_changed = (
    _previous_plot_style_signature is not None
    and _previous_plot_style_signature != _plot_style_signature
)
if _previous_plot_style_signature != _plot_style_signature:
    for _plot_name, _figure in list(plot_registry.items()):
        plot_registry[_plot_name] = apply_plot_style(_figure, plot_style, include_marker_style=False)
    st.session_state["visual_plot_style_signature"] = _plot_style_signature
if _plot_style_changed and plot_registry:
    st.success(f"Plot styling updated across {len(plot_registry)} saved plot(s).")

settings_column, stack_column = st.columns([1.15, 2])
with settings_column:
    st.header("Plot settings")

    if active_plot_mode == "Binary":
        st.subheader("🔍 Binary diagrams")
        col1 = st.container()
        with col1:
            st.write("**Axis and plot settings**")
            scatter_presets = ["General X–Y"] + (["Harker (Y vs SiO₂)"] if "SiO2" in numeric_cols else [])
            scatter_preset = st.selectbox("Binary plot preset", scatter_presets, key="scatter_plot_preset")
            x_options = ["SiO2"] if scatter_preset.startswith("Harker") and "SiO2" in numeric_cols else numeric_cols
            x_default = x_options.index("SiO2") if "SiO2" in x_options else 0
            x_axis_col, x_unit_col, log_x_col, x_label_col = st.columns([2, 1, 1, 2])
            x_axis = x_axis_col.selectbox("X-axis", x_options, index=x_default, key="scatter_x_axis", format_func=format_oxide_formula)
            _sync_axis_label("scatter_x_axis", "scatter_x_label", "scatter_x_unit", x_axis, x_axis, _default_axis_unit(x_axis))
            x_unit = x_unit_col.text_input("X-axis unit", key="scatter_x_unit")
            log_x = log_x_col.checkbox("Log X-axis", key="scatter_log_x")
            x_label = x_label_col.text_input("X-axis label", key="scatter_x_label")

            y_default = 1 if len(numeric_cols) > 1 else 0
            y_axis_col, y_unit_col, log_y_col, y_label_col = st.columns([2, 1, 1, 2])
            y_axis = y_axis_col.selectbox("Y-axis", numeric_cols, index=y_default, key="scatter_y_axis", format_func=format_oxide_formula)
            _sync_axis_label("scatter_y_axis", "scatter_y_label", "scatter_y_unit", y_axis, y_axis, _default_axis_unit(y_axis))
            y_unit = y_unit_col.text_input("Y-axis unit", key="scatter_y_unit")
            log_y = log_y_col.checkbox("Log Y-axis", key="scatter_log_y")
            y_label = y_label_col.text_input("Y-axis label", key="scatter_y_label")
            size_by = st.selectbox("Size by", ["None"] + numeric_cols, key="scatter_size_by", format_func=format_oxide_formula)
            with st.expander("Error bars · optional", expanded=False):
                scatter_error_settings = _render_error_bar_controls("scatter_error", numeric_cols)
            if _plot_action_button("Create Binary Plot", key="create_binary_plot"):
                display_x_label = format_oxide_plot_label(x_axis) if x_label.strip() == x_axis else x_label
                display_y_label = format_oxide_plot_label(y_axis) if y_label.strip() == y_axis else y_label
                fig = plotter.create_scatter_plot(
                    df, x_axis, y_axis, color_col=color_col,
                    size_col=None if size_by == "None" else size_by,
                    log_x=log_x, log_y=log_y, color_map=color_map,
                    style_col=style_col, symbol_map=symbol_map,
                    x_label=f"{display_x_label} ({x_unit})" if x_unit.strip() else display_x_label,
                    y_label=f"{display_y_label} ({y_unit})" if y_unit.strip() else display_y_label,
                    color_sequence=palette,
                )
                fig = _apply_error_bars(fig, x_axis, y_axis, settings=scatter_error_settings)
                _record_plot(fig, "Binary plot", "current_plot")

    if active_plot_mode == "Ternary":
        st.subheader("🔺 Ternary diagrams")
        render_section_description("Compositions are normalized to 100%. Axis units describe the input columns; uncertainty bars propagate component errors into the normalized proportions. Log axes do not apply to these normalized ternary coordinates.")
        col1 = st.container()
        with col1:
            st.write("**Components and plot settings**")
            preferred = [column for column in ["Na2O", "K2O", "CaO"] if column in numeric_cols]
            preferred.extend(column for column in numeric_cols if column not in preferred)
            component_cols = st.columns(3)
            a_variable = component_cols[0].selectbox("A component", numeric_cols, index=numeric_cols.index(preferred[0]), key="ternary_a", format_func=format_oxide_formula)
            b_options = [column for column in numeric_cols if column != a_variable]
            b_default = preferred[1] if preferred[1] in b_options else b_options[0]
            b_variable = component_cols[1].selectbox("B component", b_options, index=b_options.index(b_default), key="ternary_b", format_func=format_oxide_formula)
            c_options = [column for column in numeric_cols if column not in {a_variable, b_variable}]
            c_default = preferred[2] if preferred[2] in c_options else c_options[0]
            c_variable = component_cols[2].selectbox("C component", c_options, index=c_options.index(c_default), key="ternary_c", format_func=format_oxide_formula)
            components = [a_variable, b_variable, c_variable]
            label_cols = st.columns(3)
            component_labels = [
                label_cols[i].text_input(f"{name} label", value=format_oxide_formula(components[i]), key=f"ternary_{name.lower()}_label")
                for i, name in enumerate(("A", "B", "C"))
            ]
            unit_defaults = ["wt%" if name in {"SiO2", "TiO2", "Al2O3", "FeO", "Fe2O3", "MnO", "MgO", "CaO", "Na2O", "K2O", "P2O5"} else "" for name in components]
            unit_cols = st.columns(3)
            component_units = [unit_cols[i].text_input(f"{name} unit", value=unit_defaults[i], key=f"ternary_{name.lower()}_unit") for i, name in enumerate(("A", "B", "C"))]
            component_size = st.selectbox("Size by", ["None"] + numeric_cols, key="ternary_size_by", format_func=format_oxide_formula)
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
                    axis_titles = [
                        f"{format_oxide_plot_label(label) if label.strip() == component else label} ({unit}) · normalized %"
                        if unit.strip() else f"{format_oxide_plot_label(label) if label.strip() == component else label} · normalized %"
                        for label, unit, component in zip(component_labels, component_units, components)
                    ]
                    fig.update_layout(
                        ternary={"aaxis": {"title": axis_titles[0]}, "baxis": {"title": axis_titles[1]}, "caxis": {"title": axis_titles[2]}},
                        title=" – ".join(axis_titles), template="plotly_white",
                    )
                    add_separate_encoding_legends(fig, ternary_data, color_col=color_col, style_col=style_col, color_map=color_map, symbol_map=symbol_map, ternary=True)
                    fig = _apply_ternary_error_bars(fig, df, components, ternary_error_settings)
                    _record_plot(fig, "Ternary plot", "ternary_plot")
                else:
                    st.warning("No rows have three non-negative components with a positive total.")

    if active_plot_mode == "Distributions":
        st.subheader("📦 Distribution plots")
        render_section_description(
            "Inspect a numeric field, automatically grouped and colored by the selected primary grouping."
        )
        distribution_tabs = st.tabs(["Histogram", "Box & whisker", "Violin"])

        with distribution_tabs[0]:
            st.markdown("**Histogram**")
            hist_controls = st.columns([2, 1, 1, 1.4])
            hist_column = hist_controls[0].selectbox("Numeric field", numeric_cols, key="distribution_hist_column", format_func=format_oxide_formula)
            hist_bins = hist_controls[1].slider("Bins", min_value=5, max_value=100, value=30, key="distribution_hist_bins")
            hist_scale = hist_controls[2].selectbox(
                "Vertical scale", ["Count", "Probability density"], key="distribution_hist_scale",
                help="Probability density makes distributions easier to compare when groups have different sample counts.",
            )
            hist_label_mode = hist_controls[3].selectbox(
                "Field label", ["Axis", "Caption", "Hidden"], key="distribution_hist_label_mode",
                help="Show the field on the axis, as a small caption under the title, or hide its label.",
            )
            hist_color = color_col
            hist_frame = df.copy()
            hist_frame[hist_column] = pd.to_numeric(hist_frame[hist_column], errors="coerce")
            if hist_color and hist_color != hist_column:
                hist_frame[hist_color] = hist_frame[hist_color].map(
                    lambda value: str(value) if pd.notna(value) else None
                )
            hist_frame = hist_frame.dropna(subset=[hist_column])
            if hist_frame.empty:
                st.info("This field has no numeric values to plot.")
            else:
                fig = px.histogram(
                    hist_frame, x=hist_column, color=hist_color, nbins=hist_bins,
                    histnorm="probability density" if hist_scale == "Probability density" else None,
                    barmode="overlay" if hist_color else "relative", opacity=0.72,
                    title="Histogram",
                )
                hist_field_label = format_oxide_plot_label(hist_column)
                hist_title = "Histogram"
                if hist_label_mode == "Caption":
                    hist_title = (
                        "Histogram<br><span style='font-size:0.78em;font-weight:400'>"
                        f"Values · {hist_field_label}</span>"
                    )
                fig.update_layout(
                    title={"text": hist_title, "x": 0.02, "xanchor": "left"},
                    xaxis_title=hist_field_label if hist_label_mode == "Axis" else "",
                    yaxis_title=hist_scale,
                )
                if hist_color:
                    fig.update_traces(opacity=0.55)
                if _plot_action_button("Create Histogram", key="create_histogram_plot"):
                    _record_plot(fig, "Histogram", "histogram_plot")

        for tab, distribution_kind in zip(distribution_tabs[1:], ["Box & whisker", "Violin"]):
            with tab:
                st.markdown(f"**{distribution_kind}**")
                if distribution_kind == "Box & whisker":
                    settings_area, key_area = st.columns([3, 2], gap="large")
                else:
                    settings_area = st.container()
                    key_area = None
                with settings_area:
                    controls = st.columns([2, 1, 1.4])
                    value_column = controls[0].selectbox(
                        "Numeric field", numeric_cols, key=f"distribution_{distribution_kind}_column",
                        format_func=format_oxide_formula,
                    )
                    points_choice = controls[1].selectbox(
                        "Show points", ["Outliers", "All", "None"], key=f"distribution_{distribution_kind}_points"
                    )
                    label_mode = controls[2].selectbox(
                        "Field label", ["Axis", "Caption", "Hidden"],
                        key=f"distribution_{distribution_kind}_label_mode",
                        help="Show the numeric field on its axis, as a small caption under the title, or hide its label.",
                    )
                if key_area is not None:
                    with key_area:
                        st.markdown(
                            """<div style="border:1px solid #dfe5ea;border-radius:12px;background:#f6f8fa;padding:14px 16px;">
                            <div style="font-size:1rem;font-weight:650;color:#263b4d;margin-bottom:10px;">Reading the box plot</div>
                            <div style="display:flex;align-items:center;gap:14px;">
                              <svg width="54" height="142" viewBox="0 0 54 142" role="img" aria-label="Box-and-whisker diagram">
                                <line x1="27" y1="20" x2="27" y2="122" stroke="#526879" stroke-width="2"/>
                                <line x1="15" y1="20" x2="39" y2="20" stroke="#526879" stroke-width="2"/>
                                <line x1="15" y1="122" x2="39" y2="122" stroke="#526879" stroke-width="2"/>
                                <rect x="11" y="43" width="32" height="55" rx="3" fill="#dce9f2" stroke="#426782" stroke-width="2"/>
                                <line x1="11" y1="68" x2="43" y2="68" stroke="#c34f32" stroke-width="3"/>
                                <circle cx="27" cy="9" r="3.5" fill="#c34f32"/><circle cx="27" cy="133" r="3.5" fill="#c34f32"/>
                              </svg>
                              <div style="font-size:.88rem;line-height:1.6;color:#425466;">
                                <div><b style="color:#426782;">Box</b> · middle 50% of values (Q1–Q3)</div>
                                <div><b style="color:#c34f32;">Line</b> · median (50th percentile)</div>
                                <div><b style="color:#426782;">Whiskers</b> · furthest values within 1.5×IQR</div>
                                <div><b style="color:#c34f32;">Dots</b> · values beyond the whiskers</div>
                              </div>
                            </div>
                            <div style="margin-top:8px;font-size:.78rem;color:#687987;">IQR = interquartile range (Q3 − Q1)</div>
                            </div>""",
                            unsafe_allow_html=True,
                        )
                group = color_col
                point_mode = {"Outliers": "outliers", "All": "all", "None": False}[points_choice]
                distribution_frame = df.copy()
                distribution_frame[value_column] = pd.to_numeric(distribution_frame[value_column], errors="coerce")
                if group and group != value_column:
                    distribution_frame[group] = distribution_frame[group].map(
                        lambda value: str(value) if pd.notna(value) else None
                    )
                distribution_frame = distribution_frame.dropna(subset=[value_column])
                if distribution_frame.empty:
                    st.info("This field has no numeric values to plot.")
                else:
                    value_label = format_oxide_plot_label(value_column)
                    title = distribution_kind
                    if label_mode == "Caption":
                        title = (
                            f"{distribution_kind}<br>"
                            "<span style='font-size:0.78em;font-weight:400'>"
                            f"Values · {value_label}</span>"
                        )
                    if distribution_kind == "Box & whisker":
                        box_palette = px.colors.qualitative.Dark2 if group else ["#426782"]
                        fig = px.box(
                            distribution_frame, x=group, y=value_column, color=group,
                            points=point_mode, title=title,
                            color_discrete_sequence=box_palette,
                            color_discrete_map=color_map if group else None,
                        )
                        for trace_index, trace in enumerate(fig.data):
                            trace_color = _palette_color_to_hex(str(trace.marker.color))
                            red, green, blue = (
                                int(trace_color[index:index + 2], 16)
                                for index in (1, 3, 5)
                            )
                            trace.update(
                                fillcolor=f"rgba({red},{green},{blue},0.24)",
                                line={"color": trace_color, "width": 2.2},
                                marker={
                                    "color": "#C34F32", "size": 7,
                                    "opacity": 0.82,
                                    "line": {"color": "#FFFFFF", "width": 1},
                                },
                                whiskerwidth=0.65,
                            )
                        fig.update_layout(
                            template="plotly_white", plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF",
                            boxmode="group", boxgap=0.34, boxgroupgap=0.12,
                            title={"text": title, "x": 0.02, "xanchor": "left"},
                            margin={"l": 65, "r": 25, "t": 70, "b": 60},
                        )
                        fig.update_xaxes(showgrid=False, zeroline=False)
                        fig.update_yaxes(zeroline=False, gridcolor="#E5EAF0", gridwidth=1)
                    else:
                        fig = px.violin(
                            distribution_frame, x=group, y=value_column, color=group,
                            points=point_mode, box=True, title=title,
                            color_discrete_map=color_map if group else None,
                        )
                    fig.update_layout(
                        xaxis_title=group or "",
                        yaxis_title=value_label if label_mode == "Axis" else "",
                    )
                    with settings_area:
                        if _plot_action_button(
                            f"Create {distribution_kind}", key=f"create_{distribution_kind.lower().replace(' ', '_').replace('&', 'and')}_plot"
                        ):
                            _record_plot(fig, distribution_kind, f"{distribution_kind.lower().replace(' ', '_').replace('&', 'and')}_plot")

    if active_plot_mode == "Geochemical diagrams":
        st.subheader("🧪 Geochemical diagrams")
        geochemical_tabs = st.tabs(["REE", "Multi-element", "TAS", "AFM", "Pyrolite tools"])

        with geochemical_tabs[0]:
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



        with geochemical_tabs[1]:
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


        with geochemical_tabs[2]:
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
                    st.success("✅ Required columns available: SiO₂, Na₂O, K₂O")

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
                    st.error("❌ Required columns missing: SiO₂, Na₂O, K₂O")


        with geochemical_tabs[3]:
            # AFM diagram
            st.subheader("🔺 AFM Diagram")

            col1 = st.container()

            with col1:
                st.write("**AFM Diagram Settings:**")
                with st.expander("Error bars · optional", expanded=False):
                    afm_error_settings = _render_error_bar_controls("afm_error", numeric_cols)

                if all(col in df.columns for col in ['Na2O', 'K2O', 'FeO', 'MgO']):
                    st.success("✅ Required columns available: Na₂O, K₂O, FeO, MgO")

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
                    st.error("❌ Required columns missing: Na₂O, K₂O, FeO, MgO")


        with geochemical_tabs[4]:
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
                            render_dataframe(mineral_data[['Sample', 'Fo']].head(10))
                        elif selected_mineral == 'plagioclase' and 'An' in mineral_data.columns:
                            st.write("**Plagioclase Composition:**")
                            plag_cols = ['Sample', 'An', 'Ab', 'Or']
                            available_plag_cols = [col for col in plag_cols if col in mineral_data.columns]
                            render_dataframe(mineral_data[available_plag_cols].head(10))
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
                            render_dataframe(normalized_data[display_cols].head(10))
                        else:
                            st.info("No normalized data available for display")
                    else:
                        st.info("Apply advanced normalization to see results")
    if active_plot_mode == "Custom plots":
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
                x_axis = x_controls[0].selectbox("X-axis", numeric_cols, index=0, key="custom_x_column", format_func=format_oxide_formula)
                x_numerator = x_denominator = None
                x_axis_label_source = f"Column:{x_axis}"
                x_axis_label = x_axis
                x_default_unit = _default_axis_unit(x_axis)
            else:
                x_controls = st.columns([1.35, 1.35, 1, 1, 1.7])
                x_numerator = x_controls[0].selectbox("X numerator", numeric_cols, key="custom_x_numerator", format_func=format_oxide_formula)
                x_denominator = x_controls[1].selectbox(
                    "X denominator", numeric_cols,
                    index=1 if len(numeric_cols) > 1 else 0,
                    key="custom_x_denominator",
                    format_func=format_oxide_formula,
                )
                x_axis = "__datadive_custom_x_ratio"
                x_axis_label_source = f"Ratio:{x_numerator}/{x_denominator}"
                x_axis_label = f"{x_numerator}/{x_denominator}"
                x_default_unit = ""
            _sync_axis_label("custom_x_axis", "custom_x_label", "custom_x_unit", x_axis_label_source, x_axis_label, x_default_unit)
            unit_index, log_index, label_index = (1, 2, 3) if x_mode == "Column" else (2, 3, 4)
            x_unit = x_controls[unit_index].text_input("X-axis unit", key="custom_x_unit")
            log_x = x_controls[log_index].checkbox("Log X-axis", key="custom_log_x")
            x_label = x_controls[label_index].text_input("X-axis label", key="custom_x_label")

            y_mode = st.radio("Y-axis source", ["Column", "Ratio"], horizontal=True, key="custom_y_mode")
            if y_mode == "Column":
                y_controls = st.columns([2, 1, 1, 2])
                y_axis = y_controls[0].selectbox(
                    "Y-axis", numeric_cols,
                    index=1 if len(numeric_cols) > 1 else 0,
                    key="custom_y_column",
                    format_func=format_oxide_formula,
                )
                y_numerator = y_denominator = None
                y_axis_label_source = f"Column:{y_axis}"
                y_axis_label = y_axis
                y_default_unit = _default_axis_unit(y_axis)
            else:
                y_controls = st.columns([1.35, 1.35, 1, 1, 1.7])
                y_numerator = y_controls[0].selectbox("Y numerator", numeric_cols, key="custom_y_numerator", format_func=format_oxide_formula)
                y_denominator = y_controls[1].selectbox(
                    "Y denominator", numeric_cols,
                    index=1 if len(numeric_cols) > 1 else 0,
                    key="custom_y_denominator",
                    format_func=format_oxide_formula,
                )
                y_axis = "__datadive_custom_y_ratio"
                y_axis_label_source = f"Ratio:{y_numerator}/{y_denominator}"
                y_axis_label = f"{y_numerator}/{y_denominator}"
                y_default_unit = ""
            _sync_axis_label("custom_y_axis", "custom_y_label", "custom_y_unit", y_axis_label_source, y_axis_label, y_default_unit)
            unit_index, log_index, label_index = (1, 2, 3) if y_mode == "Column" else (2, 3, 4)
            y_unit = y_controls[unit_index].text_input("Y-axis unit", key="custom_y_unit")
            log_y = y_controls[log_index].checkbox("Log Y-axis", key="custom_log_y")
            y_label = y_controls[label_index].text_input("Y-axis label", key="custom_y_label")
            size_by = st.selectbox("Size by", ["None"] + numeric_cols, key="custom_size_by", format_func=format_oxide_formula)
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
                _record_plot(fig, "Custom binary plot", "custom_plot")

with stack_column:
    if plot_registry:
        link_sample_column = "Sample" if "Sample" in df.columns else None
        if link_sample_column:
            st.markdown("### Linked sample selection")
            st.caption(
                "Inspired by Kaligeos’ linked selection across diagrams ([source](https://kaligeos.com/)). "
                "Select points in a plot to show their matching rows below and highlight them in other "
                "stack plots that carry sample identifiers. This is available when figures expose `Sample` in hover data."
            )
            linked = st.session_state.get("linked_plot_samples", {})
            if linked.get("dataset") != selected_name:
                linked = {"dataset": selected_name, "values": []}
                st.session_state["linked_plot_samples"] = linked
            linked_values = linked.get("values", [])
            if linked_values:
                matched = df[df[link_sample_column].astype("string").isin([str(value) for value in linked_values])]
                st.write(f"Selected samples: {', '.join(map(str, linked_values[:20]))}" + (" …" if len(linked_values) > 20 else ""))
                render_dataframe(matched, width="stretch", hide_index=True)
                if st.button("Clear linked selection", key="clear_linked_plot_samples"):
                    st.session_state["linked_plot_samples"] = {"dataset": selected_name, "values": []}
                    st.session_state["linked_plot_selection_revision"] = st.session_state.get("linked_plot_selection_revision", 0) + 1
                    st.rerun()
        else:
            st.caption("Linked plot selection is unavailable because this dataset has no `Sample` field.")
        stack_names = list(plot_registry)
        latest_plot_name = st.session_state.get("latest_plot_name")
        if latest_plot_name in stack_names:
            stack_names.remove(latest_plot_name)
            stack_names.insert(0, latest_plot_name)
        else:
            stack_names.reverse()
        stack_tabs = st.tabs(
            stack_names,
            default=latest_plot_name if latest_plot_name in stack_names else stack_names[0],
        )
        for stack_name, stack_tab in zip(stack_names, stack_tabs):
            with stack_tab:
                stack_figure = plot_registry[stack_name]
                stack_figure = apply_plot_area_ratio(stack_figure, plot_style["plot_area_ratio"])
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
                chart_key = (
                    f"plot_stack_{hashlib.sha1(stack_name.encode()).hexdigest()[:12]}_"
                    f"{st.session_state.get('linked_plot_selection_revision', 0)}"
                )
                display_figure = go.Figure(stack_figure)
                linked_values = st.session_state.get("linked_plot_samples", {}).get("values", [])
                if linked_values:
                    for trace in display_figure.data:
                        custom = trace.customdata
                        if custom is None:
                            continue
                        sample_values = []
                        for item in custom:
                            if isinstance(item, (list, tuple, np.ndarray)):
                                sample_values.append(item[0] if len(item) else None)
                            else:
                                sample_values.append(item)
                        selectedpoints = [index for index, value in enumerate(sample_values) if str(value) in {str(v) for v in linked_values}]
                        if selectedpoints:
                            trace.selectedpoints = selectedpoints
                            trace.selected = {"marker": {"opacity": 1.0, "size": 13}}
                            trace.unselected = {"marker": {"opacity": 0.18}}
                selection = render_plotly_chart(
                    display_figure,
                    width="content",
                    key=chart_key,
                    on_select="rerun" if link_sample_column else "ignore",
                    selection_mode=("points", "box", "lasso") if link_sample_column else None,
                )
                if _pending_plot_completion and _pending_plot_completion["name"] == stack_name:
                    if _active_plot_message is not None:
                        _active_plot_message.success(
                            f"{_pending_plot_completion['action']} plot {stack_name}; it is now displayed."
                        )
                        _active_plot_message = None
                    _pending_plot_completion = None
                if link_sample_column:
                    selected_values = []
                    try:
                        for point in selection.selection.points:
                            custom = point.get("customdata")
                            if isinstance(custom, (list, tuple)):
                                custom = custom[0] if custom else None
                            if custom is not None and pd.notna(custom):
                                selected_values.append(str(custom))
                    except (AttributeError, TypeError):
                        pass
                    if selected_values:
                        st.session_state["linked_plot_samples"] = {
                            "dataset": selected_name,
                            "values": list(dict.fromkeys(selected_values)),
                        }
                export_name = re.sub(r"[^A-Za-z0-9._-]+", "_", stack_name).strip("_").lower() or "datadive_plot"
                plot_token = hashlib.sha1(stack_name.encode()).hexdigest()[:12]
                rename_clicked = False
                delete_clicked = False
                with st.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center", gap="small"):
                    if export_bytes:
                        export_format = st.selectbox(
                            "Export format", ["PNG", "PDF"],
                            key=f"plot_export_format_{plot_token}",
                            label_visibility="collapsed", width=110,
                        )
                        extension = export_format.lower()
                        st.download_button(
                            "📤 Export", data=export_bytes[extension],
                            file_name=f"{export_name}.{extension}",
                            mime="image/png" if extension == "png" else "application/pdf",
                            key=f"plot_export_{plot_token}", width=110,
                        )
                    rename_clicked = st.button("Rename", key=f"rename_visual_plot_{plot_token}", width=90)
                    delete_clicked = st.button("❌ Delete", key=f"delete_visual_plot_{plot_token}", width=100)
                prompt_id = f"rename_visual_plot_{plot_token}"
                if rename_clicked:
                    request_name_prompt(prompt_id, stack_name)
                rename_notice = render_name_prompt(
                    prompt_id, title="Rename plot", label="Plot name", default_name=stack_name,
                    on_submit=lambda new_name, current=stack_name: _rename_visual_plot(current, new_name),
                )
                if rename_notice:
                    st.success(rename_notice)
                if delete_clicked:
                    _confirm_visual_plot_delete(stack_name)
                if export_error:
                    st.error(f"Could not prepare PNG/PDF exports: {export_error}")
    else:
        st.markdown(
            """<div style="min-height:460px;display:flex;align-items:center;justify-content:center;
            text-align:center;padding:2rem;color:#687987;border:1px dashed #d5dde4;border-radius:12px;
            background:#fafbfc;">
              <div><div style="font-size:1.05rem;font-weight:600;color:#425466;margin-bottom:.35rem;">Plot stack is empty</div>
              <div>Create a plot above to add it to this tabbed stack.</div></div>
            </div>""",
            unsafe_allow_html=True,
        )
