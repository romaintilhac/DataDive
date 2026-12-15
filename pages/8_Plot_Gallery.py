import re

import pandas as pd
import plotly.express as px
import streamlit as st
from plotly.subplots import make_subplots

from utils.navigation import mark_workflow_step_complete, render_page_intro, render_section_description, render_sidebar_navigation, render_workflow_continue

render_sidebar_navigation()
st.title("8. Plot gallery")
render_page_intro("Collect plots from the visualization workspace, arrange them into panels, and export a consistent multi-panel figure.")
st.warning("Under development: Plot gallery and multi-panel layout features are still evolving; some plot types may not be compatible yet.")

gallery = st.session_state.setdefault("plot_gallery", {})

if not gallery:
    st.info("No plots have been added yet. Create plots in **7. Plots & diagrams**, then choose **Add to gallery** below each plot.")
    st.page_link("pages/7_Visualizations.py", label="Go to plots and diagrams", icon="📊")
    render_workflow_continue(8, completed=False)
    st.stop()

st.header("Gallery plots")
for name, entry in list(gallery.items()):
    col_name, col_plot, col_remove = st.columns([1.2, 4, 0.6])
    with col_name:
        st.markdown(f"**{name}**")
        st.caption(entry.get("dataset", ""))
    with col_plot:
        st.plotly_chart(entry["figure"], use_container_width=False, key=f"gallery_preview_{re.sub(r'[^A-Za-z0-9]+','_',name)}")
    with col_remove:
        if st.button("Remove", key=f"gallery_remove_{re.sub(r'[^A-Za-z0-9]+','_',name)}"):
            gallery.pop(name, None)
            st.rerun()

st.header("Build a panel figure")
plot_names = list(gallery)
chosen = st.multiselect("Plots to include", plot_names, default=plot_names[:min(3, len(plot_names))], key="gallery_panel_selection")
if chosen:
    ratio_signature = tuple(chosen)
    if st.session_state.get("_gallery_ratio_selection") != ratio_signature:
        source_ratios = [float(gallery[name].get("plot_area_ratio", 1.5)) for name in chosen]
        st.session_state["gallery_panel_ratio"] = round(sum(source_ratios) / len(source_ratios), 1)
        st.session_state["_gallery_ratio_selection"] = ratio_signature
    layout_col, dim_col, gap_col, ratio_col = st.columns([1.2, 0.8, 1, 1.5])
    with layout_col:
        orientation = st.radio("Panel arrangement", ["Horizontal", "Vertical", "Grid"], horizontal=False, key="gallery_orientation")
    with dim_col:
        if orientation == "Grid":
            columns = st.number_input("Columns", min_value=1, max_value=max(1, len(chosen)), value=min(2, len(chosen)), key="gallery_columns")
        else:
            columns = len(chosen) if orientation == "Horizontal" else 1
    with gap_col:
        panel_gap = st.slider("Panel spacing", min_value=0.0, max_value=0.3, value=0.06, step=0.01, key="gallery_spacing")
    with ratio_col:
        panel_ratio = st.slider(
            "Panel plot-area ratio (width ÷ height)", min_value=0.5, max_value=2.5,
            step=0.1, key="gallery_panel_ratio",
            help="Initialized from the plots you added. This ratio is applied to every panel in the combined figure.",
        )

    panels = []
    incompatible = []
    for index, name in enumerate(chosen):
        entry = gallery[name]
        fig = entry["figure"]
        frame = entry.get("data")
        with st.expander(f"Panel {chr(97 + index)} · {name}", expanded=index == 0):
            panel_mode = st.radio("Panel content", ["Saved plot", "Replot with selected axes"], key=f"gallery_mode_{index}", horizontal=True, disabled=not isinstance(frame, pd.DataFrame))
            if panel_mode == "Replot with selected axes" and isinstance(frame, pd.DataFrame):
                numeric_columns = [c for c in frame.columns if pd.api.types.is_numeric_dtype(frame[c])]
                if len(numeric_columns) >= 2:
                    x_controls = st.columns([2, 1, 1, 2])
                    x_axis = x_controls[0].selectbox("X-axis", numeric_columns, index=0, key=f"gallery_x_{index}")
                    x_unit = x_controls[1].text_input("X-axis unit", value="", key=f"gallery_x_unit_{index}")
                    log_x = x_controls[2].checkbox("Log X-axis", key=f"gallery_log_x_{index}")
                    x_label = x_controls[3].text_input("X-axis label", value=x_axis, key=f"gallery_x_label_{index}")
                    y_controls = st.columns([2, 1, 1, 2])
                    y_axis = y_controls[0].selectbox("Y-axis", numeric_columns, index=min(1, len(numeric_columns)-1), key=f"gallery_y_{index}")
                    y_unit = y_controls[1].text_input("Y-axis unit", value="", key=f"gallery_y_unit_{index}")
                    log_y = y_controls[2].checkbox("Log Y-axis", key=f"gallery_log_y_{index}")
                    y_label = y_controls[3].text_input("Y-axis label", value=y_axis, key=f"gallery_y_label_{index}")
                    metadata = [c for c in frame.columns if c in st.session_state.get("dataset_library", {}).get(entry.get("dataset"), {}).get("metadata_columns", [])]
                    color_by = st.selectbox("Color by (optional)", ["None", *metadata], key=f"gallery_color_{index}")
                    valid = frame[[x_axis, y_axis]].apply(pd.to_numeric, errors="coerce").notna().all(axis=1)
                    plot_frame = frame.loc[valid].copy()
                    plot_frame[x_axis] = pd.to_numeric(plot_frame[x_axis], errors="coerce")
                    plot_frame[y_axis] = pd.to_numeric(plot_frame[y_axis], errors="coerce")
                    x_title = f"{x_label} ({x_unit})" if x_unit.strip() else x_label
                    y_title = f"{y_label} ({y_unit})" if y_unit.strip() else y_label
                    panel_fig = px.scatter(plot_frame, x=x_axis, y=y_axis, color=None if color_by == "None" else color_by, log_x=log_x, log_y=log_y, title=name, labels={x_axis: x_title, y_axis: y_title})
                    panels.append((name, panel_fig, "xy"))
                else:
                    st.warning("This dataset needs at least two numeric columns for a new Cartesian panel.")
                    panels.append((name, fig, "saved"))
            else:
                cartesian = all(hasattr(trace, "x") and hasattr(trace, "y") and trace.x is not None and trace.y is not None for trace in fig.data)
                if cartesian:
                    panels.append((name, fig, "xy"))
                else:
                    incompatible.append(name)
                    render_section_description("This plot can be viewed here but is not yet compatible with Cartesian panel composition.")

    panel_rows = (len(panels) + int(columns) - 1) // int(columns)
    if panels:
        combined = make_subplots(rows=panel_rows, cols=int(columns), subplot_titles=[f"({chr(97+i)}) {name}" for i, (name, _, _) in enumerate(panels)], horizontal_spacing=panel_gap, vertical_spacing=min(0.25, panel_gap + 0.04))
        for i, (name, fig, kind) in enumerate(panels):
            row, col = divmod(i, int(columns))
            for trace in fig.data:
                combined.add_trace(trace, row=row + 1, col=col + 1)
            x_title = ""
            y_title = ""
            try:
                x_title = fig.layout.xaxis.title.text or ""
                y_title = fig.layout.yaxis.title.text or ""
            except Exception:
                pass
            combined.update_xaxes(title_text=x_title, row=row + 1, col=col + 1)
            combined.update_yaxes(title_text=y_title, row=row + 1, col=col + 1)
        canvas_width = min(2100, max(850, 850 * int(columns)))
        panel_width = max(420, canvas_width / int(columns) - 80)
        canvas_height = max(420, round((panel_width / panel_ratio + 80) * panel_rows))
        combined.update_layout(width=canvas_width, height=canvas_height, showlegend=True, margin=dict(l=60, r=35, t=80, b=55))
        st.plotly_chart(combined, use_container_width=False, key="gallery_combined_panel_figure")
        mark_workflow_step_complete(8)
        st.download_button("Download panel figure as HTML", combined.to_html(include_plotlyjs="cdn").encode("utf-8"), file_name="datadive_panel_figure.html", mime="text/html", type="primary")
    if incompatible:
        st.info("Ternary, spider, and other specialized plots are currently available individually; Cartesian panel composition is implemented first.")
else:
    st.info("Select plots above to arrange them as a panel figure.")
render_workflow_continue(8, completed=8 in st.session_state.get("workflow_completed_steps", []))
