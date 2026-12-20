"""Build multi-panel figures from axis and dataset combinations."""

from itertools import product
import hashlib
import re

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from plotly.subplots import make_subplots

from utils.dataset_registry import ensure_dataset_registry
from utils.navigation import (
    render_page_intro,
    render_section_description,
    render_sidebar_navigation,
)
from utils.plot_formatting import format_oxide_formula, format_oxide_plot_label, render_plotly_chart
from utils.constants import CHONDRITE_VALUES, PRIMITIVE_MANTLE_VALUES
from utils.plot_styles import apply_plot_style, render_plot_style_controls
from utils.name_prompt import render_name_prompt, request_name_prompt


@st.cache_data(show_spinner=False)
def _export_batch_plot_image(figure_json, image_format, scale=1):
    return pio.from_json(figure_json).to_image(format=image_format, scale=scale)


@st.dialog("Delete selected plot?")
def _confirm_batch_plot_delete(plot_name):
    st.write(f"Delete **{plot_name}** from the batch plot stack?")
    confirm_col, cancel_col = st.columns(2)
    token = hashlib.sha1(plot_name.encode()).hexdigest()[:10]
    with confirm_col:
        if st.button("❌ Delete plot", type="primary", key=f"confirm_delete_batch_plot_{token}", width="stretch"):
            registry = st.session_state.setdefault("batch_plot_registry", {})
            removed_figure = registry.pop(plot_name, None)
            visual_registry = st.session_state.setdefault("visual_plot_registry", {})
            for name, figure in list(visual_registry.items()):
                if figure is removed_figure:
                    visual_registry.pop(name, None)
            if st.session_state.get("latest_batch_plot_name") == plot_name:
                st.session_state["latest_batch_plot_name"] = next(iter(registry), None)
            if st.session_state.get("batch_plot_target") == plot_name:
                st.session_state["batch_plot_target"] = next(iter(registry), None)
            if st.session_state.get("batch_plot_replace_target") == plot_name:
                st.session_state["batch_plot_replace_target"] = next(iter(registry), None)
            st.rerun()
    with cancel_col:
        if st.button("Cancel", key=f"cancel_delete_batch_plot_{token}", width="stretch"):
            st.rerun()


def _rename_batch_plot(old_name, new_name):
    registry = st.session_state.setdefault("batch_plot_registry", {})
    if new_name in registry and new_name != old_name:
        raise ValueError(f"A plot named {new_name!r} already exists.")
    figure = registry.pop(old_name)
    registry[new_name] = figure
    visual_registry = st.session_state.setdefault("visual_plot_registry", {})
    for name, candidate in list(visual_registry.items()):
        if candidate is figure:
            visual_registry.pop(name, None)
            visual_registry[new_name] = figure
    for key in ("latest_batch_plot_name", "batch_plot_target", "batch_plot_replace_target"):
        if st.session_state.get(key) == old_name:
            st.session_state[key] = new_name
    return f"Renamed batch plot to **{new_name}**."


def _apply_batch_panel_spacing(figure, horizontal, vertical, rows, columns, panel_count=None):
    """Set subplot domains from shared spacing controls for an existing figure."""
    cell_width = (1 - horizontal * (columns - 1)) / columns
    cell_height = (1 - vertical * (rows - 1)) / rows
    is_ternary = any(getattr(trace, "type", None) == "scatterternary" for trace in figure.data)
    for index in range(1, min(rows * columns, panel_count or rows * columns) + 1):
        row, column = divmod(index - 1, columns)
        x0 = column * (cell_width + horizontal)
        y0 = (rows - row - 1) * (cell_height + vertical)
        domain = {"x": [x0, x0 + cell_width], "y": [y0, y0 + cell_height]}
        if is_ternary:
            key = "ternary" if index == 1 else f"ternary{index}"
            figure.layout[key].domain = domain
        else:
            x_key = "xaxis" if index == 1 else f"xaxis{index}"
            y_key = "yaxis" if index == 1 else f"yaxis{index}"
            figure.layout[x_key].domain = domain["x"]
            figure.layout[y_key].domain = domain["y"]
    return figure


render_sidebar_navigation()
st.title("🧩 Batch plotting")
render_page_intro("Choose datasets and axes, then set what varies and how the panels are tiled.")

library = ensure_dataset_registry()
if not library:
    st.info("Add a dataset to your library before building a batch figure.")
    st.page_link("pages/3_Database_Handling.py", label="Open dataset library", icon="📚")
    st.stop()

dataset_names = list(library)
main_dataset = st.session_state.get("main_dataset_name")
default_datasets = [main_dataset] if main_dataset in dataset_names else [dataset_names[0]]
st.markdown(
    """<style>
    .st-key-batch-figure-setup {
        background:#f3f5f7;border:1px solid #e3e7eb !important;
        border-radius:.8rem;padding:1rem 1.25rem;margin:.5rem 0 1rem;
    }
    .st-key-batch-figure-setup [data-testid="stMarkdownContainer"] h3 {
        margin-top:0;color:#263b4d;
    }
    </style>""",
    unsafe_allow_html=True,
)

with st.container(key="batch-figure-setup", border=True):
    st.markdown("### Plot controls")
    selected_datasets = st.multiselect(
        "Datasets", dataset_names, default=default_datasets, key="batch_plot_datasets",
        help="These datasets can be compared in the panel layout below.",
    )
    diagram_options = ["Binary", "Ternary", "REE spider", "Multi-element spider"]
    diagram_type = st.session_state.get("batch_plot_type", "Binary")
    if diagram_type not in diagram_options:
        diagram_type = "Binary"

    numeric_sets = {
        name: [
            column for column in library[name]["data"].columns
            if pd.api.types.is_numeric_dtype(library[name]["data"][column])
        ]
        for name in selected_datasets
    }
    if selected_datasets:
        shared_numeric = [
            column for column in library[selected_datasets[0]]["data"].columns
            if all(column in numeric_sets[name] for name in selected_datasets)
        ]
    else:
        shared_numeric = []

    selected_spider_elements = []
    ree_normalization = st.session_state.get("batch_ree_normalization", "chondrite")
    if diagram_type in {"Binary", "Ternary"} and not shared_numeric:
        selected_x, selected_y, selected_a, selected_b, selected_c = [], [], [], [], []
    elif diagram_type == "Binary":
        default_x = shared_numeric[:1]
        default_y = shared_numeric[1:2] if len(shared_numeric) > 1 else []
        selected_x = [value for value in st.session_state.get("batch_plot_x_axes", default_x) if value in shared_numeric]
        selected_y = [value for value in st.session_state.get("batch_plot_y_axes", default_y) if value in shared_numeric]
        selected_a, selected_b, selected_c = [], [], []
    elif diagram_type == "Ternary":
        default_components = shared_numeric[:3]
        selected_a = [value for value in st.session_state.get("batch_plot_a_axes", default_components[:1]) if value in shared_numeric]
        selected_b = [value for value in st.session_state.get("batch_plot_b_axes", default_components[1:2]) if value in shared_numeric]
        selected_c = [value for value in st.session_state.get("batch_plot_c_axes", default_components[2:3]) if value in shared_numeric]
        selected_x, selected_y = [], []
    else:
        selected_x, selected_y, selected_a, selected_b, selected_c = [], [], [], [], []
        shared_columns = set.intersection(*[
            set(library[name]["data"].columns) for name in selected_datasets
        ]) if selected_datasets else set()
        if diagram_type == "REE spider":
            ree_order = list(CHONDRITE_VALUES)
            selected_spider_elements = [element for element in ree_order if element in shared_columns]
            if selected_spider_elements:
                st.caption(f"Shared REE fields available: {', '.join(selected_spider_elements)}")
            else:
                st.warning("The selected datasets have no shared REE fields.")
        else:
            multi_order = list(PRIMITIVE_MANTLE_VALUES)
            available_multi = [element for element in multi_order if element in shared_columns]
            default_multi = available_multi[:min(12, len(available_multi))]
            selected_spider_elements = [
                value for value in st.session_state.get("batch_multi_element_fields", default_multi)
                if value in available_multi
            ]
            if not available_multi:
                st.warning("The selected datasets have no shared multi-element fields.")
    st.markdown("#### Dataset source layers")
    batch_color_map = {}
    batch_symbol_map = {}
    batch_palette_names = ["Plotly", "Set1", "Set2", "Dark2", "Bold"]
    batch_marker_symbols = [
        "circle", "square", "diamond", "cross", "x", "triangle-up", "triangle-down",
        "star", "hexagon", "pentagon", "hourglass", "bowtie", "triangle-left", "triangle-right",
    ]
    batch_marker_glyphs = {
        "circle": "●", "square": "■", "diamond": "◆", "cross": "+", "x": "×",
        "triangle-up": "▲", "triangle-down": "▼", "star": "★", "hexagon": "⬢",
        "pentagon": "⬟", "hourglass": "⧖", "bowtie": "⋈",
        "triangle-left": "◀", "triangle-right": "▶",
    }
    batch_source_configs = {}
    for source_index, dataset_name in enumerate(selected_datasets):
        source_data = library[dataset_name]["data"]
        source_token = hashlib.sha1(dataset_name.encode("utf-8")).hexdigest()[:10]
        metadata = set(library[dataset_name].get("metadata_columns", []))
        group_fields = [column for column in source_data.columns if column in metadata]
        with st.expander(f"{dataset_name} · source settings", expanded=True):
            group_cols = st.columns(2, gap="large")
            color_key = f"batch_source_color_field_{source_token}"
            style_key = f"batch_source_style_field_{source_token}"
            valid_fields = {"None", *group_fields}
            for key in (color_key, style_key):
                if st.session_state.get(key) not in valid_fields:
                    st.session_state.pop(key, None)
            source_color_field = group_cols[0].selectbox("Primary grouping (color)", ["None", *group_fields], key=color_key, format_func=format_oxide_formula)
            source_style_field = group_cols[1].selectbox("Secondary grouping (marker)", ["None", *group_fields], key=style_key, format_func=format_oxide_formula)
            default_color_key = f"batch_source_default_color_{source_token}"
            default_symbol_key = f"batch_source_default_symbol_{source_token}"
            default_color = st.session_state.get(default_color_key, "#4C78A8")
            default_symbol = st.session_state.get(default_symbol_key, batch_marker_symbols[source_index % len(batch_marker_symbols)])
            color_values = list(dict.fromkeys(str(value) for value in source_data[source_color_field].dropna().tolist())) if source_color_field != "None" else []
            style_values = list(dict.fromkeys(str(value) for value in source_data[source_style_field].dropna().tolist())) if source_style_field != "None" else []
            color_assignment_col, marker_assignment_col = st.columns(2, gap="large")
            with color_assignment_col:
                with st.expander(f"Primary grouping assignments · {source_color_field}", expanded=source_color_field != "None"):
                    palette_key = f"batch_source_palette_{source_token}"
                    palette_options = batch_palette_names + list(st.session_state.get("imported_color_palettes", {}))
                    if st.session_state.get(palette_key) not in palette_options:
                        st.session_state[palette_key] = batch_palette_names[source_index % len(batch_palette_names)]
                    if source_color_field == "None":
                        default_color = st.color_picker("Default source color", default_color, key=default_color_key)
                        source_palette = getattr(px.colors.qualitative, batch_palette_names[source_index % len(batch_palette_names)])
                    else:
                        palette_name = st.selectbox("Palette", palette_options, key=palette_key)
                        source_palette = st.session_state.get("imported_color_palettes", {}).get(palette_name, getattr(px.colors.qualitative, palette_name, px.colors.qualitative.Plotly))
                        palette_file = st.file_uploader("Import palette (JSON, CSV, TXT)", type=["json", "csv", "txt"], key=f"batch_source_palette_file_{source_token}")
                        if palette_file is not None:
                            try:
                                raw = palette_file.getvalue().decode("utf-8-sig")
                                suffix = palette_file.name.rsplit(".", 1)[-1].lower()
                                if suffix == "json":
                                    palette_values = json.loads(raw)
                                    if isinstance(palette_values, dict):
                                        palette_values = palette_values.get("colors", list(palette_values.values()))
                                elif suffix == "csv":
                                    palette_values = pd.read_csv(io.StringIO(raw), header=None, dtype=str).fillna("").values.flatten().tolist()
                                else:
                                    palette_values = raw.splitlines()
                                palette_values = [str(value).strip() for value in palette_values if str(value).strip()]
                                if palette_values and all(value.startswith("#") for value in palette_values):
                                    st.session_state.setdefault("imported_color_palettes", {})[f"Imported: {dataset_name} · {palette_file.name}"] = palette_values
                            except Exception as exc:
                                st.error(f"Could not read the palette: {exc}")
                        if color_values and len(color_values) <= 100:
                            for index, value in enumerate(color_values):
                                label = f"{dataset_name} · {value}" if len(selected_datasets) > 1 else value
                                color = source_palette[index % len(source_palette)]
                                if color.startswith("rgb"):
                                    channels = [int(float(part.strip())) for part in color[color.index("(") + 1:color.index(")")].split(",")[:3]]
                                    color = "#" + "".join(f"{channel:02X}" for channel in channels)
                                batch_color_map[label] = st.color_picker(value, color, key=f"batch_source_color_{source_token}_{hashlib.sha1(value.encode()).hexdigest()[:10]}")
            with marker_assignment_col:
                with st.expander(f"Secondary grouping assignments · {source_style_field}", expanded=source_style_field != "None"):
                    if source_style_field == "None":
                        default_symbol = st.selectbox("Default marker", batch_marker_symbols, index=batch_marker_symbols.index(default_symbol), key=default_symbol_key, format_func=lambda symbol: f"{batch_marker_glyphs[symbol]} {symbol}")
                    marker_size = st.slider("Marker size", 3, 18, 10, key=f"batch_source_size_{source_token}")
                    marker_edge = st.color_picker("Marker edge", "#202020", key=f"batch_source_edge_{source_token}")
                    marker_edge_width = st.slider("Edge width", 0, 5, 1, key=f"batch_source_edge_width_{source_token}")
                    if style_values and len(style_values) <= 100:
                        for index, value in enumerate(style_values):
                            label = f"{dataset_name} · {value}" if len(selected_datasets) > 1 else value
                            batch_symbol_map[label] = st.selectbox(value, batch_marker_symbols, index=index % len(batch_marker_symbols), key=f"batch_source_symbol_{source_token}_{hashlib.sha1(value.encode()).hexdigest()[:10]}", format_func=lambda symbol: f"{batch_marker_glyphs[symbol]} {symbol}")
            batch_source_configs[dataset_name] = {
                "color_field": source_color_field if source_color_field != "None" else None,
                "style_field": source_style_field if source_style_field != "None" else None,
                "default_color": default_color, "default_symbol": default_symbol,
                "marker_size": marker_size, "marker_edge": marker_edge,
                "marker_edge_width": marker_edge_width, "palette": source_palette,
            }
    first_source_config = batch_source_configs.get(selected_datasets[0], {}) if selected_datasets else {}
    color_by = first_source_config.get("color_field") or "None"
    style_by = first_source_config.get("style_field") or "None"
    batch_palette = first_source_config.get("palette", px.colors.qualitative.Plotly)
    def _render_batch_spacing_controls():
        st.markdown("**Panel spacing**")
        spacing_columns = st.columns(2)
        spacing_controls = {
            "horizontal_panel_spacing": spacing_columns[0].slider(
                "Horizontal spacing", 0.0, 0.25, 0.06, 0.01, key="batch_plot_horizontal_spacing",
            ),
            "vertical_panel_spacing": spacing_columns[1].slider(
                "Vertical spacing", 0.0, 0.25, 0.10, 0.01, key="batch_plot_vertical_spacing",
            ),
        }
        spacing_controls["overall_figure_aspect_ratio"] = st.slider(
            "Overall figure aspect ratio (width ÷ height)",
            min_value=0.2, max_value=3.0, value=1.5, step=0.1,
            key="batch_plot_overall_aspect_ratio",
            help="Adjust the complete multi-panel figure; panel sizes change together.",
        )
        return spacing_controls


st.markdown("### Choose a plot type")
batch_plot_cards = [
    ("Binary", "🔍 Binary diagrams", "Compare two variables on X and Y axes."),
    ("Ternary", "🔺 Ternary diagrams", "Compare three components normalized to 100%."),
    ("REE spider", "🕷️ REE spider", "Compare rare earth element patterns."),
    ("Multi-element spider", "🧪 Multi-element spider", "Compare selected trace element patterns."),
]
st.markdown(
    """<style>
    [class*="st-key-batch-type-card-"], [class*="st-key-batch-type-active-"] {
        background:#fff;border:1px solid #e3e7eb !important;border-radius:.7rem;
        padding:.65rem .8rem;min-height:8.5rem;
    }
    [class*="st-key-batch-type-active-"] { background:#f3f7fb;border:2px solid #527b9f !important; }
    </style>""",
    unsafe_allow_html=True,
)
for card_start in range(0, len(batch_plot_cards), 3):
    type_columns = st.columns(3, gap="medium")
    for column, (mode, title, description) in zip(type_columns, batch_plot_cards[card_start:card_start + 3]):
        mode_key = mode.lower().replace(" ", "_")
        active = diagram_type == mode
        with column:
            with st.container(key=f"batch-type-{'active' if active else 'card'}-{mode_key}", border=True):
                st.markdown(f"#### {title}")
                st.caption(description)
                if not active and st.button("Choose", key=f"choose_batch_type_{mode_key}", width="stretch"):
                    st.session_state["batch_plot_type"] = mode
                    st.rerun()

batch_plot_style = render_plot_style_controls(
    key_prefix="batch_plot_style", additional_controls=_render_batch_spacing_controls,
    include_marker_controls=False,
)

panel_axes = []
if diagram_type == "Binary":
    panel_axes = [(x_axis, y_axis) for x_axis, y_axis in product(selected_x, selected_y) if x_axis != y_axis]
elif diagram_type == "Ternary":
    panel_axes = [
        (a_axis, b_axis, c_axis)
        for a_axis, b_axis, c_axis in product(selected_a, selected_b, selected_c)
        if len({a_axis, b_axis, c_axis}) == 3
    ]
elif selected_spider_elements:
    panel_axes = [tuple(selected_spider_elements)]

settings_column, stack_column = st.columns([1.15, 2], gap="large")
with settings_column:
    axis_settings_slot = st.empty()
    panel_layout_slot = st.empty()
with stack_column:
    stack_display_slot = st.empty()

with axis_settings_slot.container():
    st.markdown("### Axes and panel layout")
    if diagram_type in {"Binary", "Ternary"} and not shared_numeric:
        st.warning("Select datasets with at least one shared numeric column to choose axes.")
    elif diagram_type == "Binary":
        st.multiselect("X axes", shared_numeric, default=selected_x, key="batch_plot_x_axes", format_func=format_oxide_formula)
        st.multiselect("Y axes", shared_numeric, default=selected_y, key="batch_plot_y_axes", format_func=format_oxide_formula)
    elif diagram_type == "Ternary":
        st.multiselect("A components", shared_numeric, default=selected_a, key="batch_plot_a_axes", format_func=format_oxide_formula)
        st.multiselect("B components", shared_numeric, default=selected_b, key="batch_plot_b_axes", format_func=format_oxide_formula)
        st.multiselect("C components", shared_numeric, default=selected_c, key="batch_plot_c_axes", format_func=format_oxide_formula)
    elif diagram_type == "REE spider":
        st.selectbox(
            "Normalization", ["chondrite", "primitive_mantle"],
            format_func=lambda value: "Chondrite" if value == "chondrite" else "Primitive mantle",
            key="batch_ree_normalization",
        )
        st.caption(f"Shared REE fields available: {', '.join(selected_spider_elements)}" if selected_spider_elements else "No shared REE fields are available.")
    else:
        multi_order = list(PRIMITIVE_MANTLE_VALUES)
        shared_columns = set.intersection(*[
            set(library[name]["data"].columns) for name in selected_datasets
        ]) if selected_datasets else set()
        available_multi = [element for element in multi_order if element in shared_columns]
        st.multiselect(
            "Elements", available_multi, default=selected_spider_elements,
            key="batch_multi_element_fields",
            help="Choose shared elements for each primitive-mantle-normalized panel.",
        )

with panel_layout_slot.container(key="batch-panel-layout"):
    variation_options = ["Vary data"] if diagram_type in {"REE spider", "Multi-element spider"} else ["Vary axes", "Vary data", "Vary both"]
    variation_mode = st.radio(
        "Panel variation",
        variation_options,
        horizontal=True,
        key="batch_plot_variation_mode_v7",
        help="Choose whether panels compare datasets or temporary filtered subsets from a dataset.",
    )
    data_variation = "Datasets"
    if variation_mode == "Vary data":
        data_variation = st.radio(
            "Vary across",
            ["Datasets", "Data subsets"],
            horizontal=True,
            key="batch_plot_data_variation_v1",
            help="Datasets compare saved library entries. Data subsets filter one dataset into temporary panels.",
        )
    is_dataset_variation = variation_mode == "Vary data" and data_variation == "Datasets"
    is_subset_variation = variation_mode == "Vary data" and data_variation == "Data subsets"

    figure_items = []
    subset_source_dataset = None
    subset_row_field = None
    subset_column_field = None
    subset_row_values = []
    subset_column_values = []
    vary_both_row_values = []
    vary_both_column_values = []
    fixed_axes = None
    def _axis_choice_label(axes):
        return " vs ".join(format_oxide_formula(axis) for axis in axes)

    if diagram_type in {"REE spider", "Multi-element spider"} and not is_subset_variation:
        figure_items = [
            {"dataset": dataset_name, "axes": tuple(selected_spider_elements), "filters": {}, "panel_title": dataset_name}
            for dataset_name in selected_datasets
        ]
    elif variation_mode == "Vary axes":
        if panel_axes and selected_datasets:
            figure_items = [
                {"dataset": selected_datasets[0], "datasets": list(selected_datasets), "axes": axes,
                 "filters": {}, "panel_title": _axis_choice_label(axes)}
                for axes in panel_axes
            ]
    elif is_dataset_variation:
        if panel_axes and selected_datasets:
            fixed_axes = st.selectbox(
                "Axis combination held constant", panel_axes,
                format_func=_axis_choice_label, key="batch_plot_fixed_axes_v3",
            )
            figure_items = [
                {"dataset": dataset_name, "axes": fixed_axes, "filters": {}, "panel_title": dataset_name}
                for dataset_name in selected_datasets
            ]
    elif variation_mode == "Vary both":
        row_control, column_control = st.columns(2)
        dimensions = ["Datasets", "Axis combinations", "Data subsets"]
        row_dimension = row_control.selectbox(
            "Rows vary by", dimensions, key="batch_plot_row_dimension_v4",
            help="Choose which factor changes as you move down the rows.",
        )
        column_dimension = column_control.selectbox(
            "Columns vary by", [dimension for dimension in dimensions if dimension != row_dimension],
            key="batch_plot_column_dimension_v4",
            help="The other factor changes as you move across the columns.",
        )
        vary_both_dimensions = (row_dimension, column_dimension)
        subset_field = None
        subset_values = []
        if "Data subsets" in vary_both_dimensions:
            if "Datasets" in vary_both_dimensions:
                subset_source_dataset = selected_datasets[0] if selected_datasets else None
            elif len(selected_datasets) > 1:
                subset_source_dataset = st.selectbox(
                    "Dataset to split", selected_datasets, key="batch_vary_both_source_dataset_v1",
                    help="The selected dataset supplies temporary filtered panels.",
                )
            elif selected_datasets:
                subset_source_dataset = selected_datasets[0]
            source_config = batch_source_configs.get(subset_source_dataset, {})
            subset_fields = list(dict.fromkeys(
                field for field in (source_config.get("color_field"), source_config.get("style_field")) if field
            ))
            if subset_fields:
                subset_field = st.selectbox(
                    "Subset rows by", subset_fields, key="batch_vary_both_subset_field_v1",
                    help="Each category filters the source rows into a temporary panel.",
                )
                if subset_source_dataset:
                    subset_values = list(dict.fromkeys(
                        str(value) for value in library[subset_source_dataset]["data"][subset_field].dropna().tolist()
                    ))
                subset_values = st.multiselect(
                    "Subset values", subset_values, default=subset_values,
                    key=f"batch_vary_both_subset_values_{hashlib.sha1(subset_field.encode()).hexdigest()[:10]}",
                )
            else:
                st.info("Choose a primary or secondary grouping above to use data subsets.")

        if selected_datasets and panel_axes and ("Data subsets" not in vary_both_dimensions or subset_field):
            if "Datasets" not in vary_both_dimensions and len(selected_datasets) > 1:
                subset_source_dataset = st.selectbox(
                    "Dataset held constant", selected_datasets, key="batch_vary_both_fixed_dataset_v1",
                )
            elif "Datasets" not in vary_both_dimensions:
                subset_source_dataset = selected_datasets[0]
            if "Axis combinations" not in vary_both_dimensions:
                fixed_axes = st.selectbox(
                    "Axis combination held constant", panel_axes,
                    format_func=_axis_choice_label, key="batch_vary_both_fixed_axes_v1",
                )

            def _factor_values(dimension):
                if dimension == "Datasets":
                    return selected_datasets
                if dimension == "Axis combinations":
                    return panel_axes
                return subset_values

            vary_both_row_values = _factor_values(row_dimension)
            vary_both_column_values = _factor_values(column_dimension)
            for row_value in vary_both_row_values:
                for column_value in vary_both_column_values:
                    choices = {row_dimension: row_value, column_dimension: column_value}
                    dataset_name = choices.get("Datasets", subset_source_dataset)
                    axes = choices.get("Axis combinations", fixed_axes)
                    filters = {subset_field: choices["Data subsets"]} if "Data subsets" in choices and subset_field else {}
                    varying_titles = []
                    for dimension in (row_dimension, column_dimension):
                        value = choices[dimension]
                        label = subset_field if dimension == "Data subsets" else dimension.rstrip("s")
                        rendered = _axis_choice_label(value) if dimension == "Axis combinations" else str(value)
                        varying_titles.append(f"{label}: {rendered}")
                    figure_items.append({
                        "dataset": dataset_name, "axes": axes, "filters": filters,
                        "panel_title": " · ".join(varying_titles),
                    })
    elif is_subset_variation:
        subset_control, axis_control = st.columns(2, gap="large")
        with subset_control:
            if len(selected_datasets) > 1:
                subset_source_dataset = st.selectbox(
                    "Dataset to split", selected_datasets, key="batch_subset_source_dataset",
                    help="Rows are filtered into temporary panels; the library dataset is not changed.",
                )
            elif selected_datasets:
                subset_source_dataset = selected_datasets[0]
        with axis_control:
            if panel_axes:
                fixed_axes = st.selectbox(
                    "Axis combination held constant", panel_axes,
                    format_func=lambda axes: " vs ".join(format_oxide_formula(axis) for axis in axes),
                    key="batch_subset_fixed_axes",
                )
        source_config = batch_source_configs.get(subset_source_dataset, {})
        subset_fields = list(dict.fromkeys(
            field for field in (source_config.get("color_field"), source_config.get("style_field")) if field
        ))
        if not subset_fields:
            st.info("Choose a primary or secondary grouping above to create data subset panels.")
        elif subset_source_dataset and fixed_axes:
            source_for_subsets = library[subset_source_dataset]["data"]
            if len(subset_fields) == 1:
                subset_row_field = st.selectbox(
                    "Subset panels by", subset_fields, key="batch_subset_single_field",
                    help="Each panel contains rows matching one value of this grouping.",
                )
                subset_row_values = list(dict.fromkeys(
                    str(value) for value in source_for_subsets[subset_row_field].dropna().tolist()
                ))
                subset_row_values = st.multiselect(
                    "Include category values", subset_row_values, default=subset_row_values,
                    key=f"batch_subset_values_{hashlib.sha1(f'{subset_source_dataset}|{subset_row_field}'.encode()).hexdigest()[:10]}",
                    help="Each selected value creates one temporary filtered panel.",
                )
                figure_items = [
                    {
                        "dataset": subset_source_dataset, "axes": fixed_axes,
                        "filters": {subset_row_field: value},
                        "panel_title": f"{subset_row_field}: {value}",
                    }
                    for value in subset_row_values
                ]
            else:
                row_control, column_control = st.columns(2, gap="large")
                subset_row_field = row_control.selectbox(
                    "Rows vary by", subset_fields, key="batch_subset_row_field",
                    help="Choose which grouping defines the panel rows.",
                )
                subset_column_field = column_control.selectbox(
                    "Columns vary by", [field for field in subset_fields if field != subset_row_field],
                    key="batch_subset_column_field",
                    help="The other grouping defines the panel columns.",
                )
                all_subset_row_values = list(dict.fromkeys(
                    str(value) for value in source_for_subsets[subset_row_field].dropna().tolist()
                ))
                all_subset_column_values = list(dict.fromkeys(
                    str(value) for value in source_for_subsets[subset_column_field].dropna().tolist()
                ))
                row_values_control, column_values_control = st.columns(2, gap="large")
                subset_row_values = row_values_control.multiselect(
                    f"Row values · {subset_row_field}", all_subset_row_values,
                    default=all_subset_row_values,
                    key=f"batch_subset_values_{hashlib.sha1(f'{subset_source_dataset}|{subset_row_field}'.encode()).hexdigest()[:10]}",
                )
                subset_column_values = column_values_control.multiselect(
                    f"Column values · {subset_column_field}", all_subset_column_values,
                    default=all_subset_column_values,
                    key=f"batch_subset_values_{hashlib.sha1(f'{subset_source_dataset}|{subset_column_field}'.encode()).hexdigest()[:10]}",
                )
                figure_items = [
                    {
                        "dataset": subset_source_dataset, "axes": fixed_axes,
                        "filters": {subset_row_field: row_value, subset_column_field: column_value},
                        "panel_title": f"{subset_row_field}: {row_value} · {subset_column_field}: {column_value}",
                    }
                    for row_value in subset_row_values
                    for column_value in subset_column_values
                ]

    panel_count = len(figure_items)
    build_action = None
    plot_registry = st.session_state.setdefault("batch_plot_registry", {})
    single_plot_registry = st.session_state.setdefault("visual_plot_registry", {})
    for existing_name, existing_figure in list(single_plot_registry.items()):
        existing_meta = existing_figure.layout.meta if isinstance(existing_figure.layout.meta, dict) else {}
        if existing_meta.get("datadive_batch_figure"):
            plot_registry.setdefault(existing_name, existing_figure)
            del single_plot_registry[existing_name]
    if panel_count:
        if variation_mode == "Vary both":
            default_rows = len(vary_both_row_values)
            default_columns = len(vary_both_column_values)
        elif is_subset_variation and subset_column_field:
            default_rows = len(subset_row_values)
            default_columns = len(subset_column_values)
        else:
            default_columns = min(3, panel_count)
            default_rows = (panel_count + default_columns - 1) // default_columns
        grid_signature = (
            diagram_type, variation_mode, tuple(selected_datasets), tuple(panel_axes),
            row_dimension if variation_mode == "Vary both" else None,
            column_dimension if variation_mode == "Vary both" else None,
            subset_field if variation_mode == "Vary both" else None,
            tuple(vary_both_row_values), tuple(vary_both_column_values),
            data_variation,
            subset_source_dataset, subset_row_field, subset_column_field,
            tuple(subset_row_values), tuple(subset_column_values),
        )
        if st.session_state.get("batch_plot_grid_signature") != grid_signature:
            st.session_state["batch_plot_grid_columns"] = max(1, default_columns)
            st.session_state["batch_plot_grid_rows"] = max(1, default_rows)
            st.session_state["batch_plot_grid_signature"] = grid_signature
        st.session_state["batch_plot_grid_columns"] = min(
            panel_count, max(1, st.session_state.get("batch_plot_grid_columns", default_columns))
        )
        st.session_state["batch_plot_grid_rows"] = min(
            panel_count, max(1, st.session_state.get("batch_plot_grid_rows", default_rows))
        )
        grid_col, grid_row = st.columns(2)
        column_count = grid_col.number_input(
            "Columns", min_value=1, max_value=panel_count, step=1,
            key="batch_plot_grid_columns",
        )
        row_count = grid_row.number_input(
            "Rows", min_value=1, max_value=panel_count, step=1,
            key="batch_plot_grid_rows",
        )
        grid_fits = row_count * column_count >= panel_count
        if not grid_fits:
            st.warning(f"The grid needs space for {panel_count} panels. Increase the row or column count.")
        if variation_mode == "Vary both":
            row_label = subset_field if row_dimension == "Data subsets" else row_dimension
            column_label = subset_field if column_dimension == "Data subsets" else column_dimension
            st.caption(f"Rows vary by **{row_label}** · columns vary by **{column_label}**; adjust the grid size as needed")
        horizontal_panel_spacing = batch_plot_style["horizontal_panel_spacing"]
        vertical_panel_spacing = batch_plot_style["vertical_panel_spacing"]
        if variation_mode == "Vary axes":
            panel_word = "panel" if panel_count == 1 else "panels"
            source_word = "source" if len(selected_datasets) == 1 else "sources"
            st.caption(
                f"**{panel_count} {panel_word}** · varying axes · "
                f"{len(selected_datasets)} selected dataset {source_word} overlaid in each panel"
            )
        elif is_dataset_variation:
            panel_word = "panel" if panel_count == 1 else "panels"
            if diagram_type in {"REE spider", "Multi-element spider"}:
                st.caption(f"**{panel_count} {panel_word}** · one per dataset · shared element series")
            else:
                st.caption(f"**{panel_count} {panel_word}** · varying datasets; axis combination held constant")
        elif is_subset_variation:
            if subset_column_field:
                st.caption(
                    f"**{panel_count} panels** · rows filter by **{subset_row_field}** · "
                    f"columns filter by **{subset_column_field}** · dataset remains unchanged"
                )
            else:
                st.caption(
                    f"**{panel_count} panels** · split by **{subset_row_field}** · "
                    "rows are filtered temporarily for plotting"
                )
        else:
            panel_word = "panel" if panel_count == 1 else "panels"
            dataset_word = "dataset" if len(selected_datasets) == 1 else "datasets"
            axes_word = "axis combination" if len(panel_axes) == 1 else "axis combinations"
            st.caption(
                f"**{panel_count} {panel_word}** · {len(selected_datasets)} {dataset_word} × "
                f"{len(panel_axes)} {axes_word}"
            )
        if panel_count > 32:
            st.warning("This would create more than 32 panels. Reduce the selected axes or datasets.")
    else:
        grid_fits = False
        row_count = column_count = 0
        horizontal_panel_spacing = batch_plot_style["horizontal_panel_spacing"]
        vertical_panel_spacing = batch_plot_style["vertical_panel_spacing"]
        st.info("Choose at least one dataset and a valid axis combination to preview the panel count.")

    batch_overall_ratio = batch_plot_style["overall_figure_aspect_ratio"]
    latest_batch_name = st.session_state.get("latest_batch_plot_name")
    latest_batch_figure = plot_registry.get(latest_batch_name)
    if isinstance(latest_batch_figure, go.Figure):
        latest_batch_meta = latest_batch_figure.layout.meta if isinstance(latest_batch_figure.layout.meta, dict) else {}
        if latest_batch_meta.get("datadive_batch_figure"):
            latest_batch_width = int(latest_batch_figure.layout.width or 1200)
            latest_batch_figure.update_layout(
                height=max(320, round(latest_batch_width / batch_overall_ratio)),
                meta={**latest_batch_meta, "datadive_batch_aspect_ratio": batch_overall_ratio},
            )
            plot_registry[latest_batch_name] = latest_batch_figure

    name_control, target_control = st.columns(2, gap="large")
    with name_control:
        new_plot_name = st.text_input(
            "New plot name", value=st.session_state.get("batch_plot_new_name", "Batch plot"),
            key="batch_plot_new_name",
        )
    plot_names = list(plot_registry)
    with target_control:
        if plot_names:
            target_default = st.session_state.get("batch_plot_target")
            target_index = plot_names.index(target_default) if target_default in plot_names else 0
            replace_target = st.selectbox(
                "Replace selected plot", plot_names, index=target_index, key="batch_plot_replace_target",
            )
        else:
            replace_target = None
            st.selectbox("Replace selected plot", ["No plots in stack"], disabled=True, key="batch_plot_replace_target_empty")
    render_section_description("Create a named plot or replace an existing plot in the stack.")
    create_col, replace_col = st.columns(2)
    with create_col:
        create_clicked = st.button(
            "Create new plot", type="primary", key="create_batch_plot",
            disabled=panel_count == 0 or panel_count > 32 or not grid_fits,
            width="stretch",
        )
    with replace_col:
        replace_clicked = st.button(
            "Replace selected plot", key="replace_batch_plot",
            disabled=panel_count == 0 or panel_count > 32 or not grid_fits or not plot_names,
            width="stretch",
        )
    if create_clicked:
        build_action = "create"
        st.session_state["batch_plot_pending_name"] = new_plot_name.strip() or "Batch plot"
    elif replace_clicked and replace_target:
        build_action = "replace"
        st.session_state["batch_plot_pending_name"] = replace_target
    if build_action:
        st.session_state["batch_plot_pending_action"] = build_action
        batch_progress = st.empty()
        batch_progress.info(f"⏳ Preparing and displaying **{st.session_state['batch_plot_pending_name']}**…")

if build_action:
    def _format_axes_title(axes):
        if diagram_type == "Binary":
            return f"{format_oxide_plot_label(axes[1])} vs {format_oxide_plot_label(axes[0])}"
        return "–".join(format_oxide_plot_label(axis) for axis in axes)

    normalization_label = "Chondrite" if diagram_type == "REE spider" and ree_normalization == "chondrite" else "Primitive mantle"
    subplot_titles = []
    for item in figure_items:
        dataset_name, axes = item["dataset"], item["axes"]
        axis_title = _format_axes_title(axes) if diagram_type in {"Binary", "Ternary"} else ""
        if variation_mode == "Vary axes":
            subplot_titles.append(axis_title)
        elif is_subset_variation:
            subplot_titles.append(item["panel_title"])
        elif diagram_type in {"REE spider", "Multi-element spider"} or is_dataset_variation:
            subplot_titles.append(dataset_name)
        elif variation_mode == "Vary both":
            subplot_titles.append(item["panel_title"])
        else:
            subplot_titles.append(f"{dataset_name} · {axis_title}")

    if is_subset_variation and diagram_type in {"REE spider", "Multi-element spider"}:
        element_label = "REE series" if diagram_type == "REE spider" else "selected element series"
        figure_title = f"{diagram_type} · {subset_source_dataset} · {normalization_label} normalized · {element_label}"
    elif diagram_type in {"REE spider", "Multi-element spider"}:
        element_label = "REE series" if diagram_type == "REE spider" else "selected element series"
        figure_title = f"{diagram_type} · {normalization_label} normalized · {element_label}"
    elif variation_mode == "Vary axes":
        figure_title = f"{diagram_type} · {', '.join(selected_datasets)}"
    elif is_dataset_variation:
        figure_title = f"{diagram_type} · {_format_axes_title(fixed_axes)}"
    elif is_subset_variation:
        figure_title = f"{diagram_type} · {subset_source_dataset} · {_format_axes_title(fixed_axes)}"
    elif variation_mode == "Vary both":
        varying_labels = []
        for dimension in (row_dimension, column_dimension):
            varying_labels.append(subset_field if dimension == "Data subsets" else dimension.lower())
        fixed_parts = []
        if "Datasets" not in vary_both_dimensions:
            fixed_parts.append(str(subset_source_dataset))
        if "Axis combinations" not in vary_both_dimensions and fixed_axes:
            fixed_parts.append(_format_axes_title(fixed_axes))
        fixed_context = f" · {' · '.join(fixed_parts)}" if fixed_parts else ""
        figure_title = f"{diagram_type} · {' × '.join(varying_labels)}{fixed_context}"
    else:
        figure_title = f"{diagram_type} · datasets × axis combinations"
    is_ternary = diagram_type == "Ternary"
    specs = [
        [
            {"type": "ternary" if is_ternary else "xy"}
            if row * column_count + column < panel_count else None
            for column in range(column_count)
        ]
        for row in range(row_count)
    ]
    combined = make_subplots(
        rows=row_count, cols=column_count, specs=specs, subplot_titles=subplot_titles,
        horizontal_spacing=horizontal_panel_spacing, vertical_spacing=vertical_panel_spacing,
    )
    for subplot_title in (combined.layout.annotations or ())[:panel_count]:
        subplot_title.update(yshift=12)
    added_legend_items = set()
    for panel_index, item in enumerate(figure_items):
        dataset_name, axes = item["dataset"], item["axes"]
        source_names = item.get("datasets", [dataset_name])
        panel_source_configs = {name: batch_source_configs[name] for name in source_names}
        prepared_sources = []
        any_color_grouping = any(config["color_field"] for config in panel_source_configs.values())
        any_style_grouping = any(config["style_field"] for config in panel_source_configs.values())
        use_panel_color = any_color_grouping or len(source_names) > 1
        use_panel_style = any_style_grouping or len(source_names) > 1
        for source_layer_name in source_names:
            source_layer = library[source_layer_name]["data"].reset_index(drop=True).copy()
            source_config = panel_source_configs[source_layer_name]
            for filter_field, filter_value in item["filters"].items():
                if filter_field not in source_layer.columns:
                    source_layer = source_layer.iloc[0:0]
                    break
                source_layer = source_layer.loc[
                    source_layer[filter_field].notna()
                    & source_layer[filter_field].map(str).eq(filter_value)
                ].copy()
            color_field = source_config["color_field"]
            style_field = source_config["style_field"]
            if use_panel_color:
                if color_field:
                    source_layer["__batch_color"] = source_layer[color_field].map(
                        lambda value: f"{source_layer_name} · {value}" if pd.notna(value) and len(selected_datasets) > 1 else (str(value) if pd.notna(value) else None)
                    )
                else:
                    source_layer["__batch_color"] = source_layer_name
                    batch_color_map[source_layer_name] = source_config["default_color"]
            if use_panel_style:
                if style_field:
                    source_layer["__batch_style"] = source_layer[style_field].map(
                        lambda value: f"{source_layer_name} · {value}" if pd.notna(value) and len(selected_datasets) > 1 else (str(value) if pd.notna(value) else None)
                    )
                else:
                    source_layer["__batch_style"] = source_layer_name
                    batch_symbol_map[source_layer_name] = source_config["default_symbol"]
            source_layer["__batch_source"] = source_layer_name
            prepared_sources.append(source_layer)
        source = pd.concat(prepared_sources, ignore_index=True, sort=False) if prepared_sources else pd.DataFrame()
        color_by = "__batch_color" if use_panel_color else "None"
        style_by = "__batch_style" if use_panel_style else "None"
        batch_palette = panel_source_configs[source_names[0]]["palette"]
        row, column = divmod(panel_index, column_count)
        if diagram_type == "Binary":
            x_axis, y_axis = axes
            plot_columns = list(dict.fromkeys(
                [x_axis, y_axis]
                + ([color_by] if color_by != "None" else [])
                + ([style_by] if style_by != "None" else [])
            ))
            plot_frame = source[plot_columns].copy()
            plot_frame[x_axis] = pd.to_numeric(plot_frame[x_axis], errors="coerce")
            plot_frame[y_axis] = pd.to_numeric(plot_frame[y_axis], errors="coerce")
            for encoding_field in (color_by, style_by):
                if encoding_field != "None" and encoding_field not in {x_axis, y_axis}:
                    plot_frame[encoding_field] = plot_frame[encoding_field].map(
                        lambda value: str(value) if pd.notna(value) else None
                    )
            plot_frame = plot_frame.dropna(subset=[x_axis, y_axis])
            panel_fig = px.scatter(
                plot_frame, x=x_axis, y=y_axis,
                color=None if color_by == "None" else color_by,
                symbol=None if style_by == "None" else style_by,
                color_discrete_sequence=batch_palette, color_discrete_map=batch_color_map,
                symbol_sequence=batch_marker_symbols if style_by != "None" else None,
                symbol_map=batch_symbol_map,
                title=None,
            )
            combined.update_xaxes(title_text=format_oxide_plot_label(x_axis), row=row + 1, col=column + 1)
            combined.update_yaxes(title_text=format_oxide_plot_label(y_axis), row=row + 1, col=column + 1)
        elif diagram_type == "Ternary":
            a_axis, b_axis, c_axis = axes
            plot_columns = list(dict.fromkeys(
                [a_axis, b_axis, c_axis]
                + ([color_by] if color_by != "None" else [])
                + ([style_by] if style_by != "None" else [])
            ))
            raw = source[plot_columns].copy()
            for axis in (a_axis, b_axis, c_axis):
                raw[axis] = pd.to_numeric(raw[axis], errors="coerce")
            for encoding_field in (color_by, style_by):
                if encoding_field != "None" and encoding_field not in {a_axis, b_axis, c_axis}:
                    raw[encoding_field] = raw[encoding_field].map(
                        lambda value: str(value) if pd.notna(value) else None
                    )
            valid = raw[[a_axis, b_axis, c_axis]].notna().all(axis=1)
            valid &= raw[[a_axis, b_axis, c_axis]].ge(0).all(axis=1)
            totals = raw[[a_axis, b_axis, c_axis]].sum(axis=1)
            valid &= totals.gt(0)
            plot_frame = raw.loc[valid].copy()
            if plot_frame.empty:
                continue
            plot_frame["A"] = plot_frame[a_axis] / totals.loc[valid] * 100
            plot_frame["B"] = plot_frame[b_axis] / totals.loc[valid] * 100
            plot_frame["C"] = plot_frame[c_axis] / totals.loc[valid] * 100
            panel_fig = px.scatter_ternary(
                plot_frame, a="A", b="B", c="C",
                color=None if color_by == "None" else color_by,
                symbol=None if style_by == "None" else style_by,
                color_discrete_sequence=batch_palette, color_discrete_map=batch_color_map,
                symbol_sequence=batch_marker_symbols if style_by != "None" else None,
                symbol_map=batch_symbol_map,
            )
            ternary_number = panel_index + 1
            ternary_layout_key = "ternary" if ternary_number == 1 else f"ternary{ternary_number}"
            combined.update_layout(**{
                ternary_layout_key: {
                    "aaxis": {"title": format_oxide_plot_label(a_axis)},
                    "baxis": {"title": format_oxide_plot_label(b_axis)},
                    "caxis": {"title": format_oxide_plot_label(c_axis)},
                }
            })
        else:
            panel_fig = go.Figure()
            selected_reference = (
                CHONDRITE_VALUES
                if diagram_type == "REE spider" and ree_normalization == "chondrite"
                else PRIMITIVE_MANTLE_VALUES
            )
            normalized = source[list(axes)].apply(pd.to_numeric, errors="coerce")
            for record_index, values in normalized.iterrows():
                positive = [
                    (element, float(values[element]) / selected_reference[element])
                    for element in axes
                    if element in selected_reference and pd.notna(values[element])
                    and float(values[element]) > 0
                ]
                if not positive:
                    continue
                color_value = str(source.at[record_index, color_by]) if color_by != "None" and pd.notna(source.at[record_index, color_by]) else "Unknown"
                style_value = str(source.at[record_index, style_by]) if style_by != "None" and pd.notna(source.at[record_index, style_by]) else "Unknown"
                if color_by != "None":
                    line_color = batch_color_map.get(color_value, source_config["default_color"])
                else:
                    line_color = source_config["default_color"]
                if style_by != "None":
                    marker_symbol = batch_symbol_map.get(style_value, source_config["default_symbol"])
                else:
                    marker_symbol = source_config["default_symbol"]
                sample_name = str(source.at[record_index, "Sample"]) if "Sample" in source.columns else f"Sample {record_index}"
                legend_parts = [value for field, value in ((color_by, color_value), (style_by, style_value)) if field != "None"]
                legend_name = " · ".join(legend_parts) if legend_parts else sample_name
                legend_group = "|".join(legend_parts) if legend_parts else sample_name
                panel_fig.add_trace(go.Scatter(
                    x=[element for element, _ in positive],
                    y=[value for _, value in positive],
                    mode="lines+markers", name=legend_name, legendgroup=legend_group,
                    showlegend=bool(legend_parts),
                    line={"color": line_color, "width": 2},
                    marker={"color": line_color, "symbol": marker_symbol, "size": 7},
                    customdata=[[sample_name]] * len(positive),
                    hovertemplate="Sample: %{customdata[0]}<br>Element: %{x}<br>Normalized: %{y:.3g}<extra></extra>",
                ))
            combined.update_xaxes(
                title_text="REE" if diagram_type == "REE spider" else "Elements",
                categoryorder="array", categoryarray=list(axes),
                row=row + 1, col=column + 1,
            )
            normalization_label = "Chondrite" if diagram_type == "REE spider" and ree_normalization == "chondrite" else "Primitive mantle"
            combined.update_yaxes(
                title_text=f"Sample / {normalization_label}", type="log",
                row=row + 1, col=column + 1,
            )
        for trace in panel_fig.data:
            legend_name = str(trace.name)
            trace_source = next((
                name for name in sorted(source_names, key=len, reverse=True)
                if legend_name == name or legend_name.startswith(f"{name} ·") or f", {name} ·" in legend_name
            ), source_names[0] if len(source_names) == 1 else None)
            trace_config = panel_source_configs.get(trace_source) if trace_source else None
            if getattr(trace, "marker", None) is not None:
                if trace_config:
                    marker_update = {
                        "line": {"color": trace_config["marker_edge"], "width": trace_config["marker_edge_width"]},
                        "size": trace_config["marker_size"],
                    }
                    if not trace_config["style_field"]:
                        marker_update["symbol"] = trace_config["default_symbol"]
                    if not trace_config["color_field"]:
                        marker_update["color"] = trace_config["default_color"]
                    trace.marker.update(marker_update)
            if trace_config and not trace_config["color_field"] and getattr(trace, "type", None) == "scatter":
                trace.line.color = trace_config["default_color"]
            group_key = str(trace.legendgroup or legend_name)
            caption_source = trace_source or dataset_name
            trace.legendgroup = f"{caption_source} · {group_key}"
            trace.showlegend = trace.legendgroup not in added_legend_items
            if trace.showlegend:
                group_caption = caption_source
                if trace_config and trace_config["color_field"]:
                    group_caption += f" · Color: {trace_config['color_field']}"
                if trace_config and trace_config["style_field"]:
                    group_caption += f" · Marker: {trace_config['style_field']}"
                trace.legendgrouptitle = {"text": group_caption}
                added_legend_items.add(trace.legendgroup)
            combined.add_trace(trace, row=row + 1, col=column + 1)

    canvas_width = min(2400, max(680, 680 * column_count))
    canvas_height = max(320, round(canvas_width / batch_overall_ratio))
    combined = apply_plot_style(combined, batch_plot_style, include_marker_style=False)
    title_x, title_anchor = {
        "Left": (0.02, "left"), "Center": (0.5, "center"), "Right": (0.98, "right"),
    }.get(batch_plot_style.get("title_alignment", "Left"), (0.02, "left"))
    combined_margin = combined.layout.margin.to_plotly_json()
    combined_margin["t"] = max(combined_margin.get("t", 65) or 65, 110)
    combined.update_layout(
        width=canvas_width, height=canvas_height, showlegend=True,
        title={"text": figure_title, "x": title_x, "xanchor": title_anchor},
        margin=combined_margin,
        paper_bgcolor="white", plot_bgcolor="white",
    )
    batch_layout_meta = combined.layout.meta if isinstance(combined.layout.meta, dict) else {}
    combined.update_layout(meta={
        **batch_layout_meta,
        "datadive_batch_figure": True,
        "datadive_batch_aspect_ratio": batch_overall_ratio,
        "datadive_batch_rows": int(row_count),
        "datadive_batch_columns": int(column_count),
        "datadive_batch_panel_count": int(panel_count),
    })
    _apply_batch_panel_spacing(
        combined, horizontal_panel_spacing, vertical_panel_spacing, int(row_count), int(column_count), int(panel_count),
    )
    plot_registry = st.session_state.setdefault("batch_plot_registry", {})
    pending_name = st.session_state.get("batch_plot_pending_name", "Batch plot")
    if build_action == "replace" and pending_name in plot_registry:
        plot_name = pending_name
        completion_action = "Updated"
    else:
        base_name = pending_name
        plot_name = base_name
        suffix = 2
        while plot_name in plot_registry:
            plot_name = f"{base_name} ({suffix})"
            suffix += 1
        completion_action = "Created"
    plot_registry[plot_name] = combined
    st.session_state["batch_plot_target"] = plot_name
    st.session_state["latest_batch_plot_name"] = plot_name
    st.session_state["batch_plot_pending_completion"] = {
        "name": plot_name, "action": completion_action,
    }

_batch_style_signature = tuple(sorted(batch_plot_style.items()))
_previous_batch_style_signature = st.session_state.get("batch_plot_style_signature")
_batch_style_changed = (
    _previous_batch_style_signature is not None
    and _previous_batch_style_signature != _batch_style_signature
)
_batch_stack_names = [
    name for name, figure in plot_registry.items()
    if (figure.layout.meta if isinstance(figure.layout.meta, dict) else {}).get("datadive_batch_figure")
]
if _previous_batch_style_signature != _batch_style_signature:
    for _stack_name in _batch_stack_names:
        _stack_figure = plot_registry[_stack_name]
        _stack_meta = _stack_figure.layout.meta if isinstance(_stack_figure.layout.meta, dict) else {}
        _figure_width = int(_stack_figure.layout.width or 1200)
        _figure_ratio = float(_stack_meta.get("datadive_batch_aspect_ratio", 1.5))
        _stack_figure = apply_plot_style(_stack_figure, batch_plot_style, include_marker_style=False)
        _apply_batch_panel_spacing(
            _stack_figure,
            float(batch_plot_style["horizontal_panel_spacing"]),
            float(batch_plot_style["vertical_panel_spacing"]),
            int(_stack_meta.get("datadive_batch_rows", 1)),
            int(_stack_meta.get("datadive_batch_columns", 1)),
            int(_stack_meta.get("datadive_batch_panel_count", 1)),
        )
        _stack_figure.update_layout(
            width=_figure_width,
            height=max(320, round(_figure_width / max(_figure_ratio, 0.2))),
            meta={**(_stack_figure.layout.meta if isinstance(_stack_figure.layout.meta, dict) else {}),
                  "datadive_batch_figure": True,
                  "datadive_batch_aspect_ratio": _figure_ratio,
                  "datadive_batch_rows": int(_stack_meta.get("datadive_batch_rows", 1)),
                  "datadive_batch_columns": int(_stack_meta.get("datadive_batch_columns", 1)),
                  "datadive_batch_panel_count": int(_stack_meta.get("datadive_batch_panel_count", 1))},
        )
        plot_registry[_stack_name] = _stack_figure
    st.session_state["batch_plot_style_signature"] = _batch_style_signature
if _batch_style_changed and _batch_stack_names:
    st.success(f"Plot styling updated across {len(_batch_stack_names)} batch plot(s).")

def _render_batch_plot_stack():
    st.markdown("### Plot stack")
    plot_registry = st.session_state.setdefault("batch_plot_registry", {})
    if plot_registry:
        stack_names = list(plot_registry)
        latest_plot_name = st.session_state.get("latest_batch_plot_name")
        if latest_plot_name in stack_names:
            stack_names.remove(latest_plot_name)
            stack_names.insert(0, latest_plot_name)
        else:
            stack_names.reverse()
        stack_tabs = st.tabs(stack_names, default=latest_plot_name if latest_plot_name in stack_names else stack_names[0])
        for stack_name, stack_tab in zip(stack_names, stack_tabs):
            with stack_tab:
                stack_figure = plot_registry[stack_name]
                render_plotly_chart(stack_figure, width="content", key=f"batch_stack_{hashlib.sha1(stack_name.encode()).hexdigest()[:12]}")
                pending = st.session_state.get("batch_plot_pending_completion")
                if pending and pending.get("name") == stack_name:
                    if "batch_progress" in locals():
                        batch_progress.success(f"{pending['action']} plot **{stack_name}**; it is now displayed.")
                    else:
                        st.success(f"{pending['action']} plot **{stack_name}**; it is now displayed.")
                    st.session_state.pop("batch_plot_pending_completion", None)

                plot_token = hashlib.sha1(stack_name.encode()).hexdigest()[:12]
                export_error = None
                with st.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center", gap="small"):
                    export_format = st.selectbox(
                        "Export format", ["HTML", "PNG", "PDF"],
                        key=f"batch_stack_export_format_{plot_token}",
                        label_visibility="collapsed", width=110,
                    )
                    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", stack_name).strip("_").lower() or "batch_plot"
                    try:
                        if export_format == "HTML":
                            export_data = stack_figure.to_html(include_plotlyjs="cdn").encode("utf-8")
                            export_mime, extension = "text/html", "html"
                        else:
                            figure_json = stack_figure.to_json()
                            export_data = _export_batch_plot_image(figure_json, export_format.lower(), scale=2 if export_format == "PNG" else 1)
                            export_mime, extension = ("image/png", "png") if export_format == "PNG" else ("application/pdf", "pdf")
                    except Exception as exc:
                        export_error = f"Could not prepare the {export_format} export: {exc}"
                    if export_error is None:
                        st.download_button(
                            "Export", data=export_data, file_name=f"{safe_name}.{extension}",
                            mime=export_mime, key=f"batch_stack_export_{plot_token}", width=110,
                        )
                    rename_clicked = st.button("Rename", key=f"rename_batch_plot_{plot_token}", width=90)
                    delete_clicked = st.button("❌ Delete", key=f"delete_batch_plot_{plot_token}", width=100)
                if export_error:
                    st.error(export_error)
                prompt_id = f"rename_batch_plot_{plot_token}"
                if rename_clicked:
                    request_name_prompt(prompt_id, stack_name)
                rename_notice = render_name_prompt(
                    prompt_id, title="Rename batch plot", label="Plot name", default_name=stack_name,
                    on_submit=lambda new_name, current=stack_name: _rename_batch_plot(current, new_name),
                )
                if rename_notice:
                    st.success(rename_notice)
                if delete_clicked:
                    _confirm_batch_plot_delete(stack_name)
    else:
        st.markdown(
            """<div style="min-height:320px;display:flex;align-items:center;justify-content:center;
            text-align:center;padding:2rem;color:#687987;border:1px dashed #d5dde4;border-radius:12px;
            background:#fafbfc;">
              <div><div style="font-size:1.05rem;font-weight:600;color:#425466;margin-bottom:.35rem;">Plot stack is empty</div>
              <div>Create a panel figure above to add it here.</div></div>
            </div>""",
            unsafe_allow_html=True,
        )


with stack_display_slot.container():
    _render_batch_plot_stack()
