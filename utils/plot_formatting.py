"""
Enhanced plot formatting utilities with improved label formatting and styling.
"""

import re
import streamlit as st
from utils.constants import MANUAL_LABELS, TE_ORDER, ME_ORDER


_CHEMICAL_FORMULAS = tuple(sorted(set(ME_ORDER) | {"H2O", "H2OM", "CO2"}, key=len, reverse=True))
_CHEMICAL_FORMULA_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])(" + "|".join(re.escape(formula) for formula in _CHEMICAL_FORMULAS) + r")(?![A-Za-z0-9])"
)

def oxide_to_subscript(formula: str) -> str:
    """Convert oxide formulas to subscript notation"""
    # Mapping digits to unicode subscripts
    subscript_map = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
    return formula.translate(subscript_map)


def format_oxide_formula(label: str) -> str:
    """Format known chemical formulas with Unicode subscripts in interface text."""
    if not isinstance(label, str):
        return label
    return _CHEMICAL_FORMULA_PATTERN.sub(lambda match: oxide_to_subscript(match.group(0)), label)


def format_oxide_plot_label(label: str) -> str:
    """Format known chemical formulas with HTML subscripts for Plotly text."""
    if not isinstance(label, str):
        return label
    return _CHEMICAL_FORMULA_PATTERN.sub(
        lambda match: re.sub(r"(\d+)", r"<sub>\1</sub>", match.group(0)),
        label,
    )


def format_plotly_figure_labels(figure):
    """Apply chemical subscripts to visible Plotly titles, legends, axes, and hovers."""
    def format_title(title):
        text = getattr(title, "text", None)
        if isinstance(text, str):
            title.text = format_oxide_plot_label(text)

    layout = figure.layout
    format_title(layout.title)
    legend = getattr(layout, "legend", None)
    if legend is not None:
        format_title(legend.title)
    for key in layout.to_plotly_json():
        if key.startswith(("xaxis", "yaxis", "coloraxis")):
            axis = getattr(layout, key, None)
            if axis is not None:
                if key.startswith(("xaxis", "yaxis")):
                    format_title(axis.title)
                elif axis.colorbar is not None:
                    format_title(axis.colorbar.title)
        elif key == "ternary":
            ternary = layout.ternary
            for axis_name in ("aaxis", "baxis", "caxis"):
                format_title(getattr(ternary, axis_name).title)
    for annotation in layout.annotations or ():
        if isinstance(getattr(annotation, "text", None), str):
            annotation.text = format_oxide_plot_label(annotation.text)
    for trace in figure.data:
        if isinstance(getattr(trace, "name", None), str):
            trace.name = format_oxide_plot_label(trace.name)
        if isinstance(getattr(trace, "hovertemplate", None), str):
            trace.hovertemplate = format_oxide_plot_label(trace.hovertemplate)
        legend_title = getattr(getattr(trace, "legendgrouptitle", None), "text", None)
        if isinstance(legend_title, str):
            trace.legendgrouptitle.text = format_oxide_plot_label(legend_title)
        colorbar_title = getattr(getattr(getattr(trace, "marker", None), "colorbar", None), "title", None)
        if isinstance(getattr(colorbar_title, "text", None), str):
            colorbar_title.text = format_oxide_plot_label(colorbar_title.text)
    return figure


def render_plotly_chart(figure, *args, **kwargs):
    """Render a Plotly chart after applying consistent chemical notation."""
    return st.plotly_chart(format_plotly_figure_labels(figure), *args, **kwargs)


def _formatted_column_config(data, column_config=None):
    config = dict(column_config or {})
    for column in getattr(data, "columns", ()):
        label = format_oxide_formula(str(column))
        if label != str(column) and column not in config:
            config[column] = st.column_config.Column(label=label)
    return config


def render_dataframe(data, *args, **kwargs):
    """Render tabular data with chemical column labels formatted for reading."""
    config = _formatted_column_config(data, kwargs.pop("column_config", None))
    if config:
        kwargs["column_config"] = config
    return st.dataframe(data, *args, **kwargs)


def render_data_editor(data, *args, **kwargs):
    """Render an editable table while keeping its underlying column names intact."""
    config = _formatted_column_config(data, kwargs.pop("column_config", None))
    if config:
        kwargs["column_config"] = config
    return st.data_editor(data, *args, **kwargs)

def format_subscripts(label):
    """Insert LaTeX-style subscripts for numbers"""
    def repl(match):
        elem = match.group(1)
        num = match.group(2)
        return f"{elem}$_{{{num}}}$"
    return re.sub(r'([A-Za-z]+)(\d+)', repl, label)

def format_isotope_labels(label):
    """Format isotope labels with proper superscript notation"""
    def repl(match):
        num = match.group(1)
        elem = match.group(2)
        return f"$^{{{num}}}$" + elem
    return re.sub(r'(\d+)([A-Za-z]+)', repl, label)

def plot_labels(label):
    """
    Generate properly formatted labels for plots.
    Handles manual labels, trace elements, major elements, and isotopes.
    """
    # First, check if label is manually defined
    if label in MANUAL_LABELS:
        return MANUAL_LABELS[label]
    
    # Trace elements: add μg/g units
    if label in TE_ORDER:
        return f"{label} [μg/g]"
    
    # Major elements: format subscripts + add wt. % units
    if label in ME_ORDER:
        return format_subscripts(label) + " [wt. %]"
    
    # Handle isotope ratios
    if '/' in label and any(char.isdigit() for char in label):
        return format_isotope_labels(label)
    
    # Handle epsilon notation
    if label.startswith('ε'):
        return format_subscripts(label)
    
    # Handle delta notation
    if label.startswith('Δ'):
        return format_subscripts(label)
    
    # Default: just format subscripts if any
    return format_subscripts(label)

def format_plot_title(title):
    """Format plot titles with proper notation"""
    return format_subscripts(title)

def get_element_color_map():
    """Get consistent color mapping for elements"""
    return {
        'La': '#1f77b4',
        'Ce': '#ff7f0e',
        'Pr': '#2ca02c',
        'Nd': '#d62728',
        'Sm': '#9467bd',
        'Eu': '#8c564b',
        'Gd': '#e377c2',
        'Tb': '#7f7f7f',
        'Dy': '#bcbd22',
        'Ho': '#17becf',
        'Er': '#aec7e8',
        'Tm': '#ffbb78',
        'Yb': '#98df8a',
        'Lu': '#ff9896'
    }

def get_lithology_color_map():
    """Get consistent color mapping for lithologies"""
    return {
        'Peridotite': '#228B22',
        'Pyroxenite': '#8B4513',
        'Gabbro': '#4169E1',
        'Basalt': '#DC143C',
        'Andesite': '#FF6347',
        'Dacite': '#DAA520',
        'Rhyolite': '#FF1493',
        'Granite': '#CD853F',
        'Diorite': '#708090',
        'Syenite': '#DDA0DD',
        'Unknown': '#808080'
    }

def format_spider_diagram_elements():
    """Get ordered list of elements for spider diagrams"""
    return ['La', 'Ce', 'Pr', 'Nd', 'Sm', 'Eu', 'Gd', 'Tb', 'Dy', 'Ho', 'Er', 'Tm', 'Yb', 'Lu']

def format_multi_element_diagram_elements():
    """Get ordered list of elements for multi-element diagrams"""
    return ['Ba', 'Th', 'U', 'Nb', 'Ta', 'La', 'Ce', 'Pr', 'Nd', 'Sr', 'Sm', 'Zr', 'Hf', 'Eu', 'Gd', 'Tb', 'Dy', 'Ho', 'Er', 'Tm', 'Yb', 'Lu', 'Y']
