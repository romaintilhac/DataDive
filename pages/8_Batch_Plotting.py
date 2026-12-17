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
from utils.plot_formatting import format_oxide_formula, format_oxide_plot_label
from utils.constants import CHONDRITE_VALUES, PRIMITIVE_MANTLE_VALUES
from utils.plot_styles import apply_plot_style, render_plot_style_controls


@st.cache_data(show_spinner=False)
def _export_batch_plot_image(figure_json, image_format, scale=1):
    return pio.from_json(figure_json).to_image(format=image_format, scale=scale)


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
    diagram_type = st.radio(
        "Diagram", ["Binary", "Ternary", "REE spider", "Multi-element spider"],
        horizontal=True, key="batch_plot_type",
    )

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
    ree_normalization = "chondrite"
    if diagram_type in {"Binary", "Ternary"} and not shared_numeric:
        st.warning("Select datasets with at least one shared numeric column to choose axes.")
        selected_x, selected_y, selected_a, selected_b, selected_c = [], [], [], [], []
    elif diagram_type == "Binary":
        x_column, y_column = st.columns(2)
        with x_column:
            selected_x = st.multiselect(
                "X axes", shared_numeric, default=shared_numeric[:1], key="batch_plot_x_axes",
            )
        with y_column:
            default_y = shared_numeric[1:2] if len(shared_numeric) > 1 else []
            selected_y = st.multiselect(
                "Y axes", shared_numeric, default=default_y, key="batch_plot_y_axes",
            )
        selected_a, selected_b, selected_c = [], [], []
    elif diagram_type == "Ternary":
        axis_columns = st.columns(3)
        default_components = shared_numeric[:3]
        selected_a = axis_columns[0].multiselect(
            "A components", shared_numeric, default=default_components[:1], key="batch_plot_a_axes",
        )
        selected_b = axis_columns[1].multiselect(
            "B components", shared_numeric, default=default_components[1:2], key="batch_plot_b_axes",
        )
        selected_c = axis_columns[2].multiselect(
            "C components", shared_numeric, default=default_components[2:3], key="batch_plot_c_axes",
        )
        selected_x, selected_y = [], []
    else:
        selected_x, selected_y, selected_a, selected_b, selected_c = [], [], [], [], []
        shared_columns = set.intersection(*[
            set(library[name]["data"].columns) for name in selected_datasets
        ]) if selected_datasets else set()
        if diagram_type == "REE spider":
            ree_order = list(CHONDRITE_VALUES)
            selected_spider_elements = [element for element in ree_order if element in shared_columns]
            ree_normalization = st.selectbox(
                "Normalization", ["chondrite", "primitive_mantle"],
                format_func=lambda value: "Chondrite" if value == "chondrite" else "Primitive mantle",
                key="batch_ree_normalization",
            )
            if selected_spider_elements:
                st.caption(f"Shared REE fields available: {', '.join(selected_spider_elements)}")
            else:
                st.warning("The selected datasets have no shared REE fields.")
        else:
            multi_order = list(PRIMITIVE_MANTLE_VALUES)
            available_multi = [element for element in multi_order if element in shared_columns]
            selected_spider_elements = st.multiselect(
                "Elements", available_multi,
                default=available_multi[:min(12, len(available_multi))],
                key="batch_multi_element_fields",
                help="Choose the shared elements to include in each primitive-mantle-normalized panel.",
            )
            if not available_multi:
                st.warning("The selected datasets have no shared multi-element fields.")
    st.markdown("#### Data encoding")
    metadata_sets = {
        name: set(library[name].get("metadata_columns", [])) for name in selected_datasets
    }
    shared_metadata = [
        column for column in library[selected_datasets[0]]["data"].columns
        if selected_datasets and all(
            column in metadata_sets[name] and column in library[name]["data"].columns
            for name in selected_datasets
        )
    ] if selected_datasets else []
    color_style_col, marker_style_col = st.columns(2, gap="large")
    with color_style_col:
        color_by = st.selectbox(
            "Primary grouping (color)", ["None", *shared_metadata], key="batch_plot_color_by",
            help="Use the same category colors across every panel.",
        )
    with marker_style_col:
        style_by = st.selectbox(
            "Secondary grouping (style)", ["None", *shared_metadata], key="batch_plot_style_by",
            help="Use marker shapes to distinguish categories across panels.",
        )
    batch_color_map = {}
    batch_symbol_map = {}
    batch_palette_names = ["Plotly", "Set1", "Set2", "Dark2", "Bold"]
    batch_palette_name = st.session_state.get("batch_plot_color_palette", batch_palette_names[0])
    if batch_palette_name not in batch_palette_names:
        batch_palette_name = batch_palette_names[0]
    batch_palette = getattr(px.colors.qualitative, batch_palette_name)

    primary_assignment_col, secondary_assignment_col = st.columns(2, gap="large")
    with primary_assignment_col:
        if color_by != "None":
            with st.expander(f"Primary grouping assignments · {color_by}", expanded=True):
                st.caption("These colors stay consistent across all panels.")
                batch_palette_name = st.selectbox(
                    "Palette", batch_palette_names, index=batch_palette_names.index(batch_palette_name),
                    key="batch_plot_color_palette",
                )
                batch_palette = getattr(px.colors.qualitative, batch_palette_name)
                values = list(dict.fromkeys(
                    str(value)
                    for dataset_name in selected_datasets
                    for value in library[dataset_name]["data"][color_by].dropna().unique()
                ))
                if len(values) <= 100:
                    assignment_columns = st.columns(2, gap="small")
                    for index, value in enumerate(values):
                        category_key = hashlib.sha1(value.encode("utf-8")).hexdigest()[:10]
                        palette_color = batch_palette[index % len(batch_palette)]
                        if palette_color.startswith("rgb"):
                            channels = [int(float(part.strip())) for part in palette_color[palette_color.index("(") + 1:palette_color.index(")")].split(",")[:3]]
                            palette_color = "#" + "".join(f"{channel:02X}" for channel in channels)
                        with assignment_columns[index % len(assignment_columns)]:
                            batch_color_map[value] = st.color_picker(
                                value, value=palette_color,
                                key=f"batch_plot_color_{hashlib.sha1(color_by.encode()).hexdigest()[:8]}_{category_key}",
                            )
                else:
                    st.info(f"{len(values):,} categories found; automatic palette colors will be used.")
        else:
            st.caption("Choose a primary grouping to assign category colors.")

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
    with secondary_assignment_col:
        if style_by != "None":
            with st.expander(f"Secondary grouping assignments · {style_by}", expanded=True):
                st.caption("These marker shapes stay consistent across all panels.")
                values = list(dict.fromkeys(
                    str(value)
                    for dataset_name in selected_datasets
                    for value in library[dataset_name]["data"][style_by].dropna().unique()
                ))
                if len(values) <= 100:
                    assignment_columns = st.columns(2, gap="small")
                    for index, value in enumerate(values):
                        category_key = hashlib.sha1(value.encode("utf-8")).hexdigest()[:10]
                        with assignment_columns[index % len(assignment_columns)]:
                            batch_symbol_map[value] = st.selectbox(
                                value, batch_marker_symbols, index=index % len(batch_marker_symbols),
                                key=f"batch_plot_symbol_{hashlib.sha1(style_by.encode()).hexdigest()[:8]}_{category_key}",
                                format_func=lambda symbol: f"{batch_marker_glyphs[symbol]}  {symbol}",
                            )
                else:
                    st.info(f"{len(values):,} categories found; automatic marker shapes will be used.")
        else:
            st.caption("Choose a secondary grouping to assign marker shapes.")
    batch_plot_style = render_plot_style_controls(key_prefix="batch_plot_style")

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

with st.container(key="batch-panel-layout"):
    st.markdown("### Panel layout")
    variation_options = ["Vary datasets"] if diagram_type in {"REE spider", "Multi-element spider"} else ["Vary axes", "Vary datasets", "Vary both"]
    variation_mode = st.radio(
        "Panel variation",
        variation_options,
        horizontal=True,
        key="batch_plot_variation_mode_v5",
        help="For spider plots, each panel compares one dataset using the selected element series. Binary and ternary plots can also vary their axes.",
    )

    figure_items = []
    if diagram_type in {"REE spider", "Multi-element spider"}:
        figure_items = [(dataset_name, tuple(selected_spider_elements)) for dataset_name in selected_datasets]
    elif variation_mode == "Vary axes":
        if panel_axes and selected_datasets:
            fixed_dataset = st.selectbox(
                "Dataset held constant", selected_datasets, key="batch_plot_fixed_dataset_v3",
            )
            figure_items = [(fixed_dataset, axes) for axes in panel_axes]
    elif variation_mode == "Vary datasets":
        if panel_axes and selected_datasets:
            def _axis_choice_label(axes):
                return " vs ".join(format_oxide_formula(axis) for axis in axes)

            fixed_axes = st.selectbox(
                "Axis combination held constant", panel_axes,
                format_func=_axis_choice_label, key="batch_plot_fixed_axes_v3",
            )
            figure_items = [(dataset_name, fixed_axes) for dataset_name in selected_datasets]
    else:
        row_control, column_control = st.columns(2)
        dimensions = ["Datasets", "Axis combinations"]
        row_dimension = row_control.selectbox(
            "Rows vary by", dimensions, key="batch_plot_row_dimension_v4",
            help="Choose which factor changes as you move down the rows.",
        )
        column_dimension = column_control.selectbox(
            "Columns vary by", [dimension for dimension in dimensions if dimension != row_dimension],
            key="batch_plot_column_dimension_v4",
            help="The other factor changes as you move across the columns.",
        )
        if row_dimension == "Datasets":
            figure_items = [
                (dataset_name, axes)
                for dataset_name in selected_datasets
                for axes in panel_axes
            ]
        else:
            figure_items = [
                (dataset_name, axes)
                for axes in panel_axes
                for dataset_name in selected_datasets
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
            default_rows = len(selected_datasets) if row_dimension == "Datasets" else len(panel_axes)
            default_columns = len(selected_datasets) if column_dimension == "Datasets" else len(panel_axes)
        else:
            default_columns = min(3, panel_count)
            default_rows = (panel_count + default_columns - 1) // default_columns
        grid_signature = (
            diagram_type, variation_mode, tuple(selected_datasets), tuple(panel_axes),
            row_dimension if variation_mode == "Vary both" else None,
            column_dimension if variation_mode == "Vary both" else None,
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
            st.caption(f"Rows vary by **{row_dimension}** · columns vary by **{column_dimension}**; adjust the grid size as needed")
        with st.expander("Panel spacing", expanded=False):
            panel_gap = st.slider(
                "Space between panels", min_value=0.0, max_value=0.25, value=0.06, step=0.01,
                key="batch_plot_panel_gap",
            )
        if variation_mode in {"Vary datasets", "Vary axes"}:
            panel_word = "panel" if panel_count == 1 else "panels"
            if diagram_type in {"REE spider", "Multi-element spider"}:
                st.caption(f"**{panel_count} {panel_word}** · one per dataset · shared element series")
            else:
                changed_thing = "datasets" if variation_mode == "Vary datasets" else "axes"
                fixed_thing = "axis combination" if variation_mode == "Vary datasets" else "dataset"
                st.caption(f"**{panel_count} {panel_word}** · varying {changed_thing}; {fixed_thing} held constant")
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
        panel_gap = 0.06
        st.info("Choose at least one dataset and a valid axis combination to preview the panel count.")

    batch_overall_ratio = st.slider(
        "Overall figure aspect ratio (width ÷ height)",
        min_value=0.2, max_value=3.0, value=1.5, step=0.1,
        key="batch_plot_overall_aspect_ratio",
        help="Adjust the complete multi-panel figure; panel sizes change together.",
    )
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
            use_container_width=True,
        )
    with replace_col:
        replace_clicked = st.button(
            "Replace selected plot", key="replace_batch_plot",
            disabled=panel_count == 0 or panel_count > 32 or not grid_fits or not plot_names,
            use_container_width=True,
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
    for dataset_name, axes in figure_items:
        axis_title = _format_axes_title(axes) if diagram_type in {"Binary", "Ternary"} else ""
        if variation_mode == "Vary axes":
            subplot_titles.append(axis_title)
        elif diagram_type in {"REE spider", "Multi-element spider"} or variation_mode == "Vary datasets":
            subplot_titles.append(dataset_name)
        else:
            subplot_titles.append(f"{dataset_name} · {axis_title}")

    if diagram_type in {"REE spider", "Multi-element spider"}:
        element_label = "REE series" if diagram_type == "REE spider" else "selected element series"
        figure_title = f"{diagram_type} · {normalization_label} normalized · {element_label}"
    elif variation_mode == "Vary axes":
        figure_title = f"{diagram_type} · {fixed_dataset}"
    elif variation_mode == "Vary datasets":
        figure_title = f"{diagram_type} · {_format_axes_title(fixed_axes)}"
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
        horizontal_spacing=panel_gap, vertical_spacing=min(0.25, panel_gap + 0.04),
    )
    for subplot_title in (combined.layout.annotations or ())[:panel_count]:
        subplot_title.update(yshift=12)
    added_legend_items = set()
    batch_color_categories = list(dict.fromkeys(
        str(value)
        for dataset_name in selected_datasets if color_by != "None"
        for value in library[dataset_name]["data"][color_by].dropna().unique()
    ))
    batch_style_categories = list(dict.fromkeys(
        str(value)
        for dataset_name in selected_datasets if style_by != "None"
        for value in library[dataset_name]["data"][style_by].dropna().unique()
    ))
    for panel_index, (dataset_name, axes) in enumerate(figure_items):
        row, column = divmod(panel_index, column_count)
        source = library[dataset_name]["data"].reset_index(drop=True)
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
                    color_index = batch_color_categories.index(color_value) if color_value in batch_color_categories else 0
                    line_color = batch_color_map.get(color_value, batch_palette[color_index % len(batch_palette)])
                else:
                    line_color = "#426782"
                if style_by != "None":
                    style_index = batch_style_categories.index(style_value) if style_value in batch_style_categories else 0
                    marker_symbol = batch_symbol_map.get(style_value, batch_marker_symbols[style_index % len(batch_marker_symbols)])
                else:
                    marker_symbol = "circle"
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
            trace.legendgroup = str(trace.legendgroup or legend_name)
            trace.showlegend = (color_by != "None" or style_by != "None") and trace.legendgroup not in added_legend_items
            if color_by != "None" or style_by != "None":
                added_legend_items.add(trace.legendgroup)
            combined.add_trace(trace, row=row + 1, col=column + 1)

    canvas_width = min(2400, max(680, 680 * column_count))
    canvas_height = max(320, round(canvas_width / batch_overall_ratio))
    combined = apply_plot_style(combined, batch_plot_style)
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
    })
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
        _stack_figure = apply_plot_style(_stack_figure, batch_plot_style)
        _stack_figure.update_layout(
            width=_figure_width,
            height=max(320, round(_figure_width / max(_figure_ratio, 0.2))),
            meta={**(_stack_figure.layout.meta if isinstance(_stack_figure.layout.meta, dict) else {}),
                  "datadive_batch_figure": True,
                  "datadive_batch_aspect_ratio": _figure_ratio},
        )
        plot_registry[_stack_name] = _stack_figure
    st.session_state["batch_plot_style_signature"] = _batch_style_signature
if _batch_style_changed and _batch_stack_names:
    st.success(f"Plot styling updated across {len(_batch_stack_names)} batch plot(s).")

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
            st.plotly_chart(stack_figure, use_container_width=False, key=f"batch_stack_{hashlib.sha1(stack_name.encode()).hexdigest()[:12]}")
            pending = st.session_state.get("batch_plot_pending_completion")
            if pending and pending.get("name") == stack_name:
                if "batch_progress" in locals():
                    batch_progress.success(f"{pending['action']} plot **{stack_name}**; it is now displayed.")
                else:
                    st.success(f"{pending['action']} plot **{stack_name}**; it is now displayed.")
                st.session_state.pop("batch_plot_pending_completion", None)

            export_format = st.selectbox(
                "Export format", ["HTML", "PNG", "PDF"],
                key=f"batch_stack_export_format_{hashlib.sha1(stack_name.encode()).hexdigest()[:12]}",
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
                st.download_button(
                    "Export", data=export_data, file_name=f"{safe_name}.{extension}",
                    mime=export_mime, key=f"batch_stack_export_{hashlib.sha1(stack_name.encode()).hexdigest()[:12]}",
                    use_container_width=True,
                )
            except Exception as exc:
                st.error(f"Could not prepare the {export_format} export: {exc}")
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
