import streamlit as st
from utils.navigation import render_page_intro, render_sidebar_navigation
from utils.data_status_ui import render_current_data_status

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
from utils.plot_styles import add_separate_encoding_legends
from utils.dataset_registry import ensure_dataset_registry, activate_main_dataset


if "main_data" not in st.session_state:
    st.session_state.main_data = None
if "processed_data" not in st.session_state:
    st.session_state.processed_data = None

st.title("7. Plots & diagrams")
render_page_intro("Select a library dataset and build common geochemical plots with editable axes, category colors, and marker styles. Use metadata fields to define groups.")

dataset_library = ensure_dataset_registry()
dataset_names = list(dataset_library)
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

render_current_data_status(df)

# Visualization tabs
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(["Scatter Plots", "Geochemical Plots", "Statistical Plots", "Classification", "Pyrolite Enhanced", "Custom Plots"])

with tab1:
    st.subheader("🔍 Scatter Plots and Correlations")
    
    col1, col2 = st.columns([1, 2])
    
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
            # Keep each axis label beside its corresponding axis selector.
            x_axis_col, x_label_col = st.columns([1.2, 1])
            x_axis = x_axis_col.selectbox("X-axis", numeric_cols, index=0 if numeric_cols else 0)
            x_label = x_label_col.text_input("X-axis label", value=x_axis, key="scatter_x_label")
            y_axis_col, y_label_col = st.columns([1.2, 1])
            y_axis = y_axis_col.selectbox("Y-axis", numeric_cols, index=1 if len(numeric_cols) > 1 else 0)
            y_label = y_label_col.text_input("Y-axis label", value=y_axis, key="scatter_y_label")

            size_by = st.selectbox("Size by", ['None'] + numeric_cols, key="scatter_size_by")
            log_x = st.checkbox("Log X-axis", key="scatter_log_x")
            log_y = st.checkbox("Log Y-axis", key="scatter_log_y")
        elif len(numeric_cols) >= 3:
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
            st.info("A ternary plot needs at least three numeric columns.")
        
        # Create plot button
        if st.button("Create Ternary Plot" if scatter_mode == "Ternary" else "Create Scatter Plot", type="primary", key="create_scatter_or_ternary"):
            if scatter_mode == "XY scatter":
                size_col = None if size_by == 'None' else size_by
                fig = plotter.create_scatter_plot(
                    df, x_axis, y_axis,
                    color_col=color_col, size_col=size_col,
                    log_x=log_x, log_y=log_y,
                    color_map=color_map, style_col=style_col, symbol_map=symbol_map,
                    x_label=x_label, y_label=y_label, color_sequence=palette
                )
                st.session_state.current_plot = fig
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
                else:
                    st.warning("No rows have three non-negative numeric components available for a ternary plot.")
    
    with col2:
        if 'current_plot' in st.session_state:
            st.plotly_chart(st.session_state.current_plot, use_container_width=True)
        else:
            st.info("Configure plot settings and click 'Create Scatter Plot'")
    
    # Correlation heatmap
    st.subheader("🔥 Correlation Heatmap")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.write("**Correlation Settings:**")
        
        # Select elements for correlation
        all_elements = numeric_cols
        selected_elements = st.multiselect(
            "Select elements for correlation",
            all_elements,
            default=all_elements[:10] if len(all_elements) > 10 else all_elements
        )
        
        if st.button("Create Correlation Heatmap", type="primary"):
            if len(selected_elements) >= 2:
                fig = plotter.create_correlation_heatmap(df, selected_elements)
                st.session_state.correlation_plot = fig
            else:
                st.error("Please select at least 2 elements")
    
    with col2:
        if 'correlation_plot' in st.session_state:
            st.plotly_chart(st.session_state.correlation_plot, use_container_width=True)
        else:
            st.info("Configure correlation settings and click 'Create Correlation Heatmap'")

with tab2:
    st.subheader("🧪 Geochemical Plots")
    
    # Harker diagrams
    st.subheader("📈 Harker Diagrams")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.write("**Harker Diagram Settings:**")
        
        # Element selection
        major_elements = ['TiO2', 'Al2O3', 'FeO', 'MnO', 'MgO', 'CaO', 'Na2O', 'K2O', 'P2O5']
        trace_elements = ['La', 'Ce', 'Nd', 'Sm', 'Eu', 'Yb', 'Lu', 'Ba', 'Sr', 'Zr', 'Hf', 'Nb', 'Ta', 'Th', 'U']
        
        available_major = [elem for elem in major_elements if elem in df.columns]
        available_trace = [elem for elem in trace_elements if elem in df.columns]
        
        element_type = st.selectbox("Element Type", ["Major Elements", "Trace Elements"])
        
        if element_type == "Major Elements":
            element = st.selectbox("Element", available_major)
        else:
            element = st.selectbox("Element", available_trace)
        
        if st.button("Create Harker Diagram", type="primary"):
            if 'SiO2' in df.columns and element in df.columns:
                fig = plotter.create_harker_diagram(df, element, color_col, style_col, color_map, symbol_map)
                st.session_state.harker_plot = fig
            else:
                st.error("SiO2 or selected element not found in data")
    
    with col2:
        if 'harker_plot' in st.session_state:
            st.plotly_chart(st.session_state.harker_plot, use_container_width=True)
        else:
            st.info("Configure Harker diagram settings and click 'Create Harker Diagram'")
    
    # REE Spider Plot
    st.subheader("🕷️ REE Spider Diagram")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.write("**REE Spider Settings:**")
        
        # Normalization
        normalize_to = st.selectbox("Normalize to", ["chondrite", "primitive_mantle"])
        
        if st.button("Create REE Spider Plot", type="primary"):
            fig = plotter.create_ree_spider_plot(df, normalize_to, color_col, style_col, color_map, symbol_map)
            st.session_state.ree_plot = fig
    
    with col2:
        if 'ree_plot' in st.session_state:
            st.plotly_chart(st.session_state.ree_plot, use_container_width=True)
        else:
            st.info("Configure REE spider settings and click 'Create REE Spider Plot'")
    
    # Multi-element Plot
    st.subheader("🌐 Multi-element Plot")
    
    col1, col2 = st.columns([1, 2])
    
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
        
        if st.button("Create Multi-element Plot", type="primary"):
            if selected_elements:
                fig = plotter.create_multi_element_plot(df, selected_elements, color_col, style_col, color_map, symbol_map)
                st.session_state.multi_plot = fig
            else:
                st.error("Please select at least one element")
    
    with col2:
        if 'multi_plot' in st.session_state:
            st.plotly_chart(st.session_state.multi_plot, use_container_width=True)
        else:
            st.info("Configure multi-element settings and click 'Create Multi-element Plot'")

with tab3:
    st.subheader("📊 Statistical Plots")
    
    # Box plots
    st.subheader("📦 Box Plots")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.write("**Box Plot Settings:**")
        
        y_variable = st.selectbox("Y variable", numeric_cols, key="box_y")
        x_variable = st.selectbox("Group by", ['None'] + categorical_cols, index=(['None'] + categorical_cols).index(st.session_state.get("analysis_group_column")) if st.session_state.get("analysis_group_column") in categorical_cols else 0, key="box_x")
        
        if st.button("Create Box Plot", type="primary"):
            x_col = None if x_variable == 'None' else x_variable
            fig = plotter.create_box_plot(df, y_variable, x_col, color_map=color_map if x_col == color_col else None)
            st.session_state.box_plot = fig
    
    with col2:
        if 'box_plot' in st.session_state:
            st.plotly_chart(st.session_state.box_plot, use_container_width=True)
        else:
            st.info("Configure box plot settings and click 'Create Box Plot'")
    
    # Histograms
    st.subheader("📊 Histograms")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.write("**Histogram Settings:**")
        
        hist_variable = st.selectbox("Variable", numeric_cols, key="hist_var")
        bins = st.slider("Number of bins", 5, 100, 30)
        
        if st.button("Create Histogram", type="primary"):
            fig = plotter.create_histogram(df, hist_variable, color_col, bins, color_map)
            st.session_state.hist_plot = fig
    
    with col2:
        if 'hist_plot' in st.session_state:
            st.plotly_chart(st.session_state.hist_plot, use_container_width=True)
        else:
            st.info("Configure histogram settings and click 'Create Histogram'")

with tab4:
    st.subheader("🎯 Classification Diagrams")
    
    # TAS diagram
    st.subheader("🌋 TAS Diagram")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.write("**TAS Diagram Settings:**")
        
        if all(col in df.columns for col in ['SiO2', 'Na2O', 'K2O']):
            st.success("✅ Required columns available: SiO2, Na2O, K2O")
            
            if st.button("Create TAS Diagram", type="primary"):
                fig = plotter.create_classification_plot(df, 'TAS', color_col, style_col, color_map, symbol_map)
                st.session_state.tas_plot = fig
        else:
            st.error("❌ Required columns missing: SiO2, Na2O, K2O")
    
    with col2:
        if 'tas_plot' in st.session_state:
            st.plotly_chart(st.session_state.tas_plot, use_container_width=True)
        else:
            st.info("Configure TAS diagram settings and click 'Create TAS Diagram'")
    
    # AFM diagram
    st.subheader("🔺 AFM Diagram")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.write("**AFM Diagram Settings:**")
        
        if all(col in df.columns for col in ['Na2O', 'K2O', 'FeO', 'MgO']):
            st.success("✅ Required columns available: Na2O, K2O, FeO, MgO")
            
            if st.button("Create AFM Diagram", type="primary"):
                fig = plotter.create_classification_plot(df, 'AFM', color_col, style_col, color_map, symbol_map)
                st.session_state.afm_plot = fig
        else:
            st.error("❌ Required columns missing: Na2O, K2O, FeO, MgO")
    
    with col2:
        if 'afm_plot' in st.session_state:
            st.plotly_chart(st.session_state.afm_plot, use_container_width=True)
        else:
            st.info("Configure AFM diagram settings and click 'Create AFM Diagram'")

with tab5:
    st.subheader("🔬 Pyrolite Enhanced Analysis")
    
    if not pyrolite_available:
        st.error("🚫 Pyrolite is not available. Please install pyrolite to use these advanced features.")
        st.stop()
    
    # Enhanced REE Spider Plot
    st.subheader("🕷️ Enhanced REE Spider Plot")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.write("**Enhanced REE Settings:**")
        
        # Reference selection
        reference_options = ['Chondrite_PON', 'PrimitiveMantle_PM', 'MORB_SM89', 'OIB_SM89']
        reference = st.selectbox("Reference for normalization", reference_options, key="pyro_ref")
        
        # Sample identification
        sample_col = st.selectbox("Sample column", df.columns, 
                                 index=df.columns.get_loc('Sample') if 'Sample' in df.columns else 0,
                                 key="pyro_sample")
        
        # Color coding
        
        if st.button("Create Enhanced REE Plot", type="primary"):
            try:
                fig = pyrolite_analyzer.create_ree_spider_plot(
                    df, reference, sample_col, color_col, style_col=style_col,
                    color_map=color_map, symbol_map=symbol_map,
                )
                st.session_state.pyro_ree_plot = fig
            except Exception as e:
                st.error(f"Error creating enhanced REE plot: {str(e)}")
    
    with col2:
        if 'pyro_ree_plot' in st.session_state:
            st.plotly_chart(st.session_state.pyro_ree_plot, use_container_width=True)
        else:
            st.info("Configure enhanced REE settings and click 'Create Enhanced REE Plot'")
    
    # Enhanced TAS Diagram
    st.subheader("🌋 Enhanced TAS Diagram")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.write("**Enhanced TAS Settings:**")
        
        if all(col in df.columns for col in ['SiO2', 'Na2O', 'K2O']):
            st.success("✅ Required columns available: SiO2, Na2O, K2O")
            
            if st.button("Create Enhanced TAS Diagram", type="primary"):
                try:
                    fig = pyrolite_analyzer.create_tas_diagram(
                        df, color_col, style_col=style_col,
                        color_map=color_map, symbol_map=symbol_map,
                    )
                    st.session_state.pyro_tas_plot = fig
                except Exception as e:
                    st.error(f"Error creating enhanced TAS diagram: {str(e)}")
        else:
            st.error("❌ Required columns missing: SiO2, Na2O, K2O")
    
    with col2:
        if 'pyro_tas_plot' in st.session_state:
            st.plotly_chart(st.session_state.pyro_tas_plot, use_container_width=True)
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

with tab6:
    st.subheader("🎨 Custom Plots")
    
    # Epsilon plots
    st.subheader("📐 Epsilon Plots")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.write("**Epsilon Plot Settings:**")
        
        # Find epsilon columns
        epsilon_cols = [col for col in df.columns if col.startswith('ε')]
        
        if len(epsilon_cols) >= 2:
            epsilon_x = st.selectbox("X-axis epsilon", epsilon_cols, key="eps_x")
            epsilon_y = st.selectbox("Y-axis epsilon", epsilon_cols, index=1, key="eps_y")
            
            if st.button("Create Epsilon Plot", type="primary"):
                fig = plotter.create_epsilon_plot(df, epsilon_x, epsilon_y, color_col, style_col, color_map, symbol_map)
                st.session_state.epsilon_plot = fig
        else:
            st.warning("⚠️ Epsilon values not found. Process data first to calculate epsilon values.")
    
    with col2:
        if 'epsilon_plot' in st.session_state:
            st.plotly_chart(st.session_state.epsilon_plot, use_container_width=True)
        else:
            st.info("Configure epsilon plot settings and click 'Create Epsilon Plot'")
    
    # Custom ratio plots
    st.subheader("📊 Custom Ratio Plots")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.write("**Custom Ratio Settings:**")
        
        # Create custom ratios
        numerator = st.selectbox("Numerator", numeric_cols, key="ratio_num")
        denominator = st.selectbox("Denominator", numeric_cols, key="ratio_den")
        
        y_axis_custom = st.selectbox("Y-axis", numeric_cols, key="custom_y")
        
        if st.button("Create Custom Ratio Plot", type="primary"):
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
                st.session_state.custom_plot = fig
            else:
                st.error("Numerator and denominator must be different")
    
    with col2:
        if 'custom_plot' in st.session_state:
            st.plotly_chart(st.session_state.custom_plot, use_container_width=True)
        else:
            st.info("Configure custom ratio settings and click 'Create Custom Ratio Plot'")

# Export plots
st.header("💾 Export Plots")

col1, col2, col3 = st.columns(3)

with col1:
    if st.button("Export Current Plot as PNG", use_container_width=True):
        if 'current_plot' in st.session_state:
            # Note: In a real deployment, you would implement plot export functionality
            st.info("Plot export functionality would be implemented here")
        else:
            st.error("No current plot to export")

with col2:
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
st.header("🖼️ Plot Gallery")

plot_names = []
plots = []

for key in st.session_state.keys():
    if key.endswith('_plot'):
        plot_names.append(key.replace('_plot', '').title())
        plots.append(st.session_state[key])

if plots:
    selected_plot = st.selectbox("Select plot to view", plot_names)
    
    if selected_plot:
        plot_key = selected_plot.lower().replace(' ', '_') + '_plot'
        if plot_key in st.session_state:
            st.plotly_chart(st.session_state[plot_key], use_container_width=True)
else:
    st.info("No plots created yet. Create some plots using the tabs above!")
