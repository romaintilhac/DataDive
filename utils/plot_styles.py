"""Shared helpers for categorical plot encodings and legends."""

import plotly.graph_objects as go
import pandas as pd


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
    if not color_col or not style_col or color_col not in data or style_col not in data:
        return figure

    colors = color_map or {}
    symbols = symbol_map or {}
    color_values = data[color_col].dropna().unique().tolist()
    style_values = data[style_col].dropna().unique().tolist()
    if not color_values or not style_values:
        return figure

    for trace in figure.data:
        trace.showlegend = False

    trace_type = go.Scatterternary if ternary else go.Scatter
    for value in color_values:
        trace_args = (
            {"a": [None], "b": [None], "c": [None]}
            if ternary else {"x": [None], "y": [None]}
        )
        figure.add_trace(trace_type(
            **trace_args,
            mode="markers",
            name=str(value),
            legend="legend",
            showlegend=True,
            hoverinfo="skip",
            marker={"color": colors.get(str(value), "#4C78A8"), "symbol": "circle", "size": 10},
        ))

    for value in style_values:
        trace_args = (
            {"a": [None], "b": [None], "c": [None]}
            if ternary else {"x": [None], "y": [None]}
        )
        figure.add_trace(trace_type(
            **trace_args,
            mode="markers",
            name=str(value),
            legend="legend2",
            showlegend=True,
            hoverinfo="skip",
            marker={"color": "#666666", "symbol": symbols.get(str(value), "circle"), "size": 10},
        ))

    figure.update_layout(
        legend={"title": {"text": f"Color · {color_col}"}, "x": 1.02, "y": 1.0},
        legend2={"title": {"text": f"Style · {style_col}"}, "x": 1.02, "y": 0.45},
        margin={"r": 180},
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
