"""Shared helpers for categorical plot encodings and legends."""

import plotly.graph_objects as go
import pandas as pd
import streamlit as st
from utils.navigation import render_section_description

PLOT_CANVAS_WIDTH = 680
DEFAULT_PLOT_AREA_RATIO = 1.5


def add_separate_encoding_legends(
    figure,
    data,
    *,
    color_col=None,
    style_col=None,
    color_map=None,
    symbol_map=None,
    ternary=False,
):
    """Use separate Plotly legends for color and marker shape categories."""
    has_color = bool(color_col) and color_col in data
    has_style = bool(style_col) and style_col in data
    if not has_color and not has_style:
        return figure
    colors = color_map or {}
    symbols = symbol_map or {}
    color_values = data[color_col].dropna().unique().tolist() if has_color else []
    style_values = data[style_col].dropna().unique().tolist() if has_style else []
    if not color_values and not style_values:
        return figure

    for trace in figure.data:
        trace.showlegend = False

    trace_type = go.Scatterternary if ternary else go.Scatter
    for index, value in enumerate(color_values):
        trace_args = (
            {"a": [None], "b": [None], "c": [None]}
            if ternary else {"x": [None], "y": [None]}
        )
        figure.add_trace(trace_type(
            **trace_args,
            mode="markers",
            name=str(value),
            legendgroup="datadive_color",
            legendgrouptitle={"text": f"Color · {color_col}"} if index == 0 else None,
            legend="legend",
            showlegend=True,
            hoverinfo="skip",
            marker={"color": colors.get(str(value), "#4C78A8"), "symbol": "circle", "size": 10},
        ))

    for index, value in enumerate(style_values):
        trace_args = (
            {"a": [None], "b": [None], "c": [None]}
            if ternary else {"x": [None], "y": [None]}
        )
        figure.add_trace(trace_type(
            **trace_args,
            mode="markers",
            name=str(value),
            legendgroup="datadive_style",
            legendgrouptitle={"text": f"Style · {style_col}"} if index == 0 else None,
            legend="legend",
            showlegend=True,
            hoverinfo="skip",
            marker={"color": "#666666", "symbol": symbols.get(str(value), "circle"), "size": 10},
        ))

    legend_rows = 0
    dummy_traces = []
    if has_color:
        color_rows = max(1, (len(color_values) + 4) // 5)
        legend_rows += color_rows
        color_group_title = f"Color · {color_col}"
    else:
        color_group_title = None
    if has_style:
        style_rows = max(1, (len(style_values) + 4) // 5)
        legend_rows += style_rows
    else:
        style_group_title = None
    bottom_margin = 42 + (legend_rows * 24) + (18 if has_color and has_style else 0)
    layout_meta = figure.layout.meta if isinstance(figure.layout.meta, dict) else {}
    layout_meta = {**layout_meta, "datadive_legend_bottom_margin": bottom_margin}
    figure.update_layout(
        legend={"title": {"text": ""},
                "orientation": "h", "x": 0, "xanchor": "left", "y": -0.16,
                "entrywidth": 110, "entrywidthmode": "pixels", "traceorder": "grouped",
                "tracegroupgap": 22, "bgcolor": "rgba(255,255,255,0.9)"},
        meta=layout_meta, margin={"r": 25, "l": 65, "t": 65, "b": bottom_margin},
    )
    return figure


def sanitize_plot_dataframe(frame):
    """Replace nullable pandas sentinels with Plotly-safe missing values."""
    result = frame.copy()
    for column in result.columns:
        series = result[column]
        if pd.api.types.is_extension_array_dtype(series.dtype):
            if pd.api.types.is_numeric_dtype(series.dtype):
                result[column] = pd.to_numeric(series, errors="coerce").astype(float)
            else:
                result[column] = series.astype(object).where(series.notna(), None)
        elif series.dtype == object:
            result[column] = series.map(lambda value: None if value is pd.NA else value)
    return result


def render_plot_style_controls(
    key_prefix="plot_style", additional_controls=None, include_marker_controls=True,
    include_plot_area_ratio=False,
):
    """Render shared styling controls for Plotly outputs."""
    with st.expander("Plot styling", expanded=False):
        render_section_description("Changes apply automatically to every plot in this session.")
        st.markdown("**Axes and grid**")
        frame_col, major_col, minor_col = st.columns(3)
        show_frame = frame_col.checkbox("Show plot box", value=True, key=f"{key_prefix}_frame")
        show_major_grid = major_col.checkbox("Major gridlines", value=True, key=f"{key_prefix}_major_grid")
        show_minor_grid = minor_col.checkbox("Minor gridlines", value=False, key=f"{key_prefix}_minor_grid")
        tick_toggle_cols = st.columns(2)
        show_major_ticks = tick_toggle_cols[0].checkbox("Major tick marks", value=True, key=f"{key_prefix}_major_ticks")
        show_minor_ticks = tick_toggle_cols[1].checkbox("Minor tick marks", value=True, key=f"{key_prefix}_minor_ticks")
        tick_size_cols = st.columns(4)
        major_tick_length = tick_size_cols[0].slider("Major tick length", 0, 20, 6, key=f"{key_prefix}_major_tick_length")
        major_tick_width = tick_size_cols[1].slider("Major tick width", 0, 5, 1, key=f"{key_prefix}_major_tick_width")
        minor_tick_length = tick_size_cols[2].slider("Minor tick length", 0, 15, 3, key=f"{key_prefix}_minor_tick_length")
        minor_tick_width = tick_size_cols[3].slider("Minor tick width", 0, 4, 1, key=f"{key_prefix}_minor_tick_width")
        st.markdown("**Text**")
        font_col, size_col, title_size_col, title_align_col = st.columns(4)
        font = font_col.selectbox(
            "Font", ["Arial", "Helvetica", "Georgia", "Times New Roman", "Courier New", "Verdana"],
            key=f"{key_prefix}_font",
        )
        font_size = size_col.slider("Font size", 8, 24, 13, key=f"{key_prefix}_font_size")
        title_size = title_size_col.slider("Title size", 10, 32, 18, key=f"{key_prefix}_title_size")
        title_alignment = title_align_col.selectbox(
            "Title / caption alignment", ["Left", "Center", "Right"], key=f"{key_prefix}_title_alignment",
        )
        text_color = st.color_picker(
            "Plot text color", "#111111", key=f"{key_prefix}_text_color",
            help="Applies to titles, captions, axes, ticks, and legends.",
        )
        axis_label_col, tick_label_col = st.columns(2)
        axis_label_size = axis_label_col.slider(
            "Axis label size", 8, 24, 13, key=f"{key_prefix}_axis_label_size",
        )
        tick_label_size = tick_label_col.slider(
            "Tick number size", 8, 24, 11, key=f"{key_prefix}_tick_label_size",
        )
        st.markdown("**Lines**")
        line_width = st.slider("Line width", 1, 5, 2, key=f"{key_prefix}_line_width")
        if include_marker_controls:
            st.markdown("**Markers**")
            edge_col, edge_width_col, marker_size_col = st.columns(3)
            marker_edge = edge_col.color_picker("Marker edge color", "#202020", key=f"{key_prefix}_marker_edge_v4")
            marker_edge_width = edge_width_col.slider("Marker edge width", 0, 5, 2, key=f"{key_prefix}_marker_edge_width_v4")
            marker_size = marker_size_col.slider("Marker size", 3, 18, 10, key=f"{key_prefix}_marker_size_v4")
        st.markdown("**Error bar styling**")
        error_cols = st.columns(3)
        error_color = error_cols[0].color_picker("Error bar color", "#555555", key=f"{key_prefix}_error_color")
        error_thickness = error_cols[1].slider("Error bar line width", 1, 5, 1, key=f"{key_prefix}_error_width")
        error_cap = error_cols[2].slider("Error bar cap width", 0, 10, 4, key=f"{key_prefix}_error_cap")
        error_direction = st.selectbox(
            "Error bar direction", ["Both directions", "Positive only", "Negative only"],
            key=f"{key_prefix}_error_direction",
        )
        st.markdown("**Legend and caption placement**")
        legend_position = st.selectbox(
            "Legend position", ["Bottom", "Right", "Top", "Left"],
            key=f"{key_prefix}_legend_position",
            help="Place category color and marker captions around the figure.",
        )
        if include_plot_area_ratio:
            plot_area_ratio = st.slider(
                "Plot area ratio (width ÷ height)", 0.5, 2.5,
                value=DEFAULT_PLOT_AREA_RATIO, step=0.1,
                key=f"{key_prefix}_plot_area_ratio",
                help="1:1 makes the framed plotting area square. This setting applies to every plot in the stack.",
            )
        extra_style = additional_controls() if additional_controls else {}
    style = {
        "font": font, "font_size": font_size, "title_size": title_size,
        "title_alignment": title_alignment, "text_color": text_color,
        "axis_label_size": axis_label_size, "tick_label_size": tick_label_size,
        "legend_position": legend_position,
        "show_frame": show_frame, "show_major_grid": show_major_grid,
        "show_minor_grid": show_minor_grid,
        "show_major_ticks": show_major_ticks, "show_minor_ticks": show_minor_ticks,
        "major_tick_length": major_tick_length, "major_tick_width": major_tick_width,
        "minor_tick_length": minor_tick_length, "minor_tick_width": minor_tick_width,
        "line_width": line_width, "error_color": error_color,
        "error_thickness": error_thickness, "error_cap": error_cap,
        "error_direction": error_direction,
        **extra_style,
    }
    if include_plot_area_ratio:
        style["plot_area_ratio"] = plot_area_ratio
    if include_marker_controls:
        style.update({
            "marker_edge": marker_edge, "marker_edge_width": marker_edge_width,
            "marker_size": marker_size,
        })
    return style


def apply_plot_area_ratio(figure, aspect_ratio):
    """Set the framed plotting area to the requested width-to-height ratio."""
    if not hasattr(figure, "update_layout"):
        return figure
    meta = figure.layout.meta if isinstance(figure.layout.meta, dict) else {}
    left = getattr(figure.layout.margin, "l", None) or 65
    right = getattr(figure.layout.margin, "r", None) or 25
    top = getattr(figure.layout.margin, "t", None) or 65
    bottom = getattr(figure.layout.margin, "b", None) or 60
    plot_width = PLOT_CANVAS_WIDTH - left - right
    plot_height = round(plot_width / float(aspect_ratio))
    figure.update_layout(
        width=PLOT_CANVAS_WIDTH,
        height=plot_height + top + bottom,
        meta={**meta, "datadive_plot_area_ratio": float(aspect_ratio)},
    )
    return figure


def render_plot_area_ratio(figure, key_prefix):
    """Place an auto-applying aspect-ratio control directly above one plot."""
    meta = figure.layout.meta if isinstance(figure.layout.meta, dict) else {}
    current_ratio = float(meta.get("datadive_plot_area_ratio", DEFAULT_PLOT_AREA_RATIO))
    key = f"{key_prefix}_plot_area_ratio"
    if key not in st.session_state:
        st.session_state[key] = current_ratio
    ratio = st.slider(
        "Plot area ratio (width ÷ height)", 0.5, 2.5, step=0.1, key=key,
        help="1:1 makes the framed plotting area square. The plot updates as you move the slider.",
    )
    apply_plot_area_ratio(figure, ratio)
    return figure


def apply_plot_style(figure, style, *, include_marker_style=True):
    """Apply the shared typography, axes, grid, and marker style."""
    if not style or not hasattr(figure, "update_layout"):
        return figure
    # Migrate figures saved in the current Streamlit session by older code that
    # placed the style legend outside the figure in a second Plotly legend.
    raw_layout = figure.to_plotly_json().get("layout", {})
    old_style_legend = raw_layout.get("legend2")
    if old_style_legend:
        style_title = old_style_legend.get("title", {}).get("text", "Style")
        for trace in figure.data:
            if getattr(trace, "legend", None) == "legend2":
                trace.legend = "legend"
                trace.legendgroup = "datadive_style"
                trace.legendgrouptitle = {"text": style_title}
        figure.layout._props.pop("legend2", None)
    axis_style = {
        "layer": "above traces",
        "automargin": True,
        "title": {"font": {"family": style["font"], "size": style["axis_label_size"], "color": style.get("text_color", "#111111")}},
        "tickfont": {"family": style["font"], "size": style["tick_label_size"], "color": style.get("text_color", "#111111")},
        "showline": style["show_frame"],
        "mirror": style["show_frame"],
        "linecolor": "#444444",
        "linewidth": 1,
        "showgrid": style["show_major_grid"],
        "gridcolor": "#D8DDE3",
        "gridwidth": 1,
        "minor": {
            "showgrid": style["show_minor_grid"],
            "gridcolor": "#ECEFF2",
            "gridwidth": 1,
            "griddash": "dot",
            "ticks": "inside" if style["show_minor_ticks"] else "",
            "ticklen": style["minor_tick_length"],
            "tickwidth": style["minor_tick_width"],
        },
        "ticks": "inside" if style["show_major_ticks"] else "",
        "ticklen": style["major_tick_length"],
        "tickwidth": style["major_tick_width"],
    }
    layout_meta = figure.layout.meta if isinstance(figure.layout.meta, dict) else {}
    legend_groups = {}
    for trace in figure.data:
        if trace.showlegend is False or getattr(trace, "legend", "legend") == "legend2":
            continue
        group = getattr(trace, "legendgroup", "") or "default"
        legend_groups[group] = legend_groups.get(group, 0) + 1
    legend_rows = sum((count + 4) // 5 for count in legend_groups.values()) if figure.layout.legend is not None else 0
    legend_position = style.get("legend_position", "Bottom")
    bottom_margin = 60 + (legend_rows * 24) if legend_position == "Bottom" else 60
    top_margin = 65 + (legend_rows * 24) if legend_position == "Top" else 65
    if layout_meta.get("datadive_batch_figure"):
        top_margin = max(top_margin, 110)
    legend_font_size = max(9, style["font_size"] - 1)
    text_color = style.get("text_color", "#111111")
    legend_base = {
        "title": {"text": ""}, "font": {"size": legend_font_size, "color": text_color},
        "bgcolor": "rgba(255,255,255,0.96)", "bordercolor": "#DCE3E9", "borderwidth": 1,
        "traceorder": "grouped", "tracegroupgap": 10, "itemsizing": "constant",
    }
    legend_layouts = {
        "Bottom": {"orientation": "h", "x": 0, "xanchor": "left", "y": -0.18},
        "Top": {"orientation": "h", "x": 0, "xanchor": "left", "y": 1.08, "yanchor": "bottom"},
        "Right": {"orientation": "v", "x": 1.02, "xanchor": "left", "y": 1, "yanchor": "top"},
        "Left": {"orientation": "v", "x": -0.02, "xanchor": "right", "y": 1, "yanchor": "top"},
    }
    legend_base.update(legend_layouts.get(legend_position, legend_layouts["Bottom"]))
    if legend_rows:
        figure.update_layout(legend=legend_base)
    left_margin, right_margin = 65, 25
    if legend_rows and legend_position == "Right":
        right_margin = 190
    elif legend_rows and legend_position == "Left":
        left_margin = 190
    layout_meta = {**layout_meta, "datadive_legend_bottom_margin": bottom_margin}
    title_x, title_anchor = {"Left": (0.02, "left"), "Center": (0.5, "center"), "Right": (0.98, "right")}.get(
        style.get("title_alignment", "Left"), (0.02, "left")
    )
    title_text = figure.layout.title.text or ""
    if "<br>" in title_text:
        top_margin += 22
    meta_ratio = float(layout_meta.get("datadive_plot_area_ratio", DEFAULT_PLOT_AREA_RATIO))
    plot_width = PLOT_CANVAS_WIDTH - left_margin - right_margin
    plot_height = round(plot_width / meta_ratio)
    figure.update_layout(
        font={"family": style["font"], "size": style["font_size"], "color": text_color},
        title={"font": {"size": style["title_size"], "color": text_color}, "x": title_x, "xanchor": title_anchor},
        width=PLOT_CANVAS_WIDTH,
        height=plot_height + top_margin + bottom_margin,
        margin={"l": left_margin, "r": right_margin, "t": top_margin, "b": bottom_margin},
        legend=legend_base if legend_rows else figure.layout.legend,
        xaxis=axis_style,
        yaxis=axis_style,
    )
    # Apply the same grid and frame treatment to every subplot/secondary axis,
    # rather than leaving only the primary x and y axes styled.
    figure.update_xaxes(**axis_style)
    figure.update_yaxes(**axis_style)
    for annotation in figure.layout.annotations or ():
        annotation_font = annotation.font.to_plotly_json() if annotation.font else {}
        annotation.update(font={**annotation_font, "color": text_color})
    if any(getattr(trace, "type", None) == "scatterternary" for trace in figure.data):
        ternary_tick_style = {
            "title": {"font": {"family": style["font"], "size": style["axis_label_size"], "color": text_color}},
            "tickfont": {"family": style["font"], "size": style["tick_label_size"], "color": text_color},
            "showgrid": style["show_major_grid"],
            "gridcolor": "#D8DDE3",
            "gridwidth": 1,
            "ticks": "inside" if style["show_major_ticks"] else "",
            "ticklen": style["major_tick_length"],
            "tickwidth": style["major_tick_width"],
        }
        figure.update_layout(ternary={
            "aaxis": ternary_tick_style,
            "baxis": ternary_tick_style,
            "caxis": ternary_tick_style,
        })
    for trace in figure.data:
        trace_meta = trace.meta if isinstance(trace.meta, dict) else {}
        if trace_meta.get("_datadive_ternary_error_trace"):
            trace.line.width = style["error_thickness"]
            if trace.marker is not None:
                trace.marker.update(color=style["error_color"], size=max(1, style["error_cap"] * 1.5))
            continue
        # Plotly stores point styling on multiple trace types, including
        # scatter, scatterternary, box, and violin. Apply one shared outline
        # rule wherever a trace exposes a marker so no plot family silently
        # drops the user's edge settings.
        if include_marker_style and getattr(trace, "marker", None) is not None:
            trace.marker.update(
                size=style.get("marker_size", 10),
                line={"color": style.get("marker_edge", "#202020"), "width": style.get("marker_edge_width", 2)},
            )
        if getattr(trace, "type", None) == "scatter":
            trace.line.width = style["line_width"]
        meta = trace.meta if isinstance(trace.meta, dict) else {}
        for axis in ("x", "y"):
            error = getattr(trace, f"error_{axis}", None)
            magnitudes = meta.get("_datadive_error_arrays", {}).get(axis)
            if error is None:
                continue
            error.update(
                color=style["error_color"],
                thickness=style["error_thickness"],
                width=style["error_cap"],
            )
            if magnitudes is not None:
                magnitudes = list(magnitudes)
                if style["error_direction"] == "Positive only":
                    error.update(array=magnitudes, arrayminus=[0] * len(magnitudes), symmetric=False)
                elif style["error_direction"] == "Negative only":
                    error.update(array=[0] * len(magnitudes), arrayminus=magnitudes, symmetric=False)
                else:
                    error.update(array=magnitudes, arrayminus=None, symmetric=True)
    return apply_plot_area_ratio(figure, meta_ratio)
