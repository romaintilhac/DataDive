import pandas as pd
import plotly.express as px
import streamlit as st

from utils.dataset_registry import ensure_dataset_registry
from utils.navigation import render_page_intro, render_sidebar_navigation
from utils.plot_formatting import render_plotly_chart


def _guess_coordinate(columns, candidates):
    normalized = {
        "".join(character for character in str(column).casefold() if character.isalnum()): column
        for column in columns
    }
    for candidate in candidates:
        if candidate in normalized:
            return normalized[candidate]
    return None


render_sidebar_navigation()
st.title("🌍 Spatial distribution")
render_page_intro(
    "Map locations from a dataset in your project. Choose coordinate columns, then use metadata "
    "to color locations and numeric columns to scale markers."
)
st.warning("Under development: spatial distribution currently maps point coordinates from dataset columns.")

dataset_library = ensure_dataset_registry()
dataset_names = list(dataset_library)
if not dataset_names:
    st.info("Add a dataset with latitude and longitude columns to your project to create a map.")
    st.stop()

def _has_coordinate_pair(dataset_name):
    frame = dataset_library[dataset_name].get("data")
    return (
        isinstance(frame, pd.DataFrame)
        and _guess_coordinate(frame.columns, ("latitude", "lat", "decimal_latitude", "latitudedegrees")) is not None
        and _guess_coordinate(frame.columns, ("longitude", "lon", "long", "lng", "decimal_longitude", "longitudedegrees")) is not None
    )


default_dataset = st.session_state.get("main_dataset_name")
if default_dataset not in dataset_names or not _has_coordinate_pair(default_dataset):
    default_dataset = next((name for name in dataset_names if _has_coordinate_pair(name)), default_dataset)
dataset_index = dataset_names.index(default_dataset) if default_dataset in dataset_names else 0
selected_name = st.selectbox(
    "Dataset",
    dataset_names,
    index=dataset_index,
    key="spatial_distribution_dataset",
)
item = dataset_library[selected_name]
data = item.get("data")
if not isinstance(data, pd.DataFrame) or data.empty:
    st.info("The selected dataset has no rows to map.")
    st.stop()

columns = list(data.columns)
latitude_guess = _guess_coordinate(columns, ("latitude", "lat", "decimal_latitude", "latitudedegrees"))
longitude_guess = _guess_coordinate(columns, ("longitude", "lon", "long", "lng", "decimal_longitude", "longitudedegrees"))
if latitude_guess is None or longitude_guess is None:
    st.warning(
        "No latitude/longitude columns were recognized in this dataset. If it contains "
        "coordinates under different names, select them below; otherwise choose a dataset "
        "with coordinate data."
    )
latitude_col, longitude_col = st.columns(2)
with latitude_col:
    latitude = st.selectbox(
        "Latitude column",
        columns,
        index=columns.index(latitude_guess) if latitude_guess in columns else 0,
        key="spatial_distribution_latitude",
    )
with longitude_col:
    longitude = st.selectbox(
        "Longitude column",
        columns,
        index=columns.index(longitude_guess) if longitude_guess in columns else min(1, len(columns) - 1),
        key="spatial_distribution_longitude",
    )

if latitude == longitude:
    st.warning("Choose different columns for latitude and longitude.")
    st.stop()

metadata_columns = item.get("metadata_columns", [])
metadata_columns = [column for column in metadata_columns if column in data.columns]
color_options = [
    column for column in metadata_columns
    if 1 < data[column].nunique(dropna=True) <= 40
]
numeric_options = [
    column for column in data.columns
    if column not in {latitude, longitude}
    and pd.api.types.is_numeric_dtype(data[column])
    and data[column].nunique(dropna=True) > 1
]
preferred_color = next(
    (column for column in color_options if str(column).casefold() in {"environment", "type", "region"}),
    color_options[0] if color_options else "None",
)
preferred_size = next(
    (column for column in numeric_options if str(column).casefold() == "measured samples"),
    "None",
)
color_col, size_col = st.columns(2)
with color_col:
    color_by = st.selectbox(
        "Color by metadata",
        ["None", *color_options],
        index=["None", *color_options].index(preferred_color),
        key="spatial_distribution_color",
    )
with size_col:
    size_by = st.selectbox(
        "Marker size by numeric column",
        ["None", *numeric_options],
        index=["None", *numeric_options].index(preferred_size),
        key="spatial_distribution_size",
    )

map_data = data.copy()
map_data[latitude] = pd.to_numeric(map_data[latitude], errors="coerce")
map_data[longitude] = pd.to_numeric(map_data[longitude], errors="coerce")
map_data = map_data.dropna(subset=[latitude, longitude])
map_data = map_data[
    map_data[latitude].between(-90, 90)
    & map_data[longitude].between(-180, 180)
]
if map_data.empty:
    st.stop()

locality_col = _guess_coordinate(columns, ("locality", "location", "site", "place", "sample"))
hover_name = locality_col if locality_col and locality_col in map_data.columns else None
hover_columns = [
    column for column in metadata_columns
    if column not in {latitude, longitude, hover_name} and map_data[column].nunique(dropna=True) <= 40
][:8]
hover_data = {column: True for column in hover_columns}
hover_data[latitude] = ":.3f"
hover_data[longitude] = ":.3f"

plot_options = {"lat": latitude, "lon": longitude, "hover_data": hover_data}
if hover_name:
    plot_options["hover_name"] = hover_name
if color_by != "None":
    plot_options["color"] = color_by
if size_by != "None":
    plot_options["size"] = size_by
    plot_options["size_max"] = 22

figure = px.scatter_geo(
    map_data,
    projection="natural earth",
    **plot_options,
)
figure.update_traces(
    marker={"opacity": 0.8, "line": {"width": 0.5, "color": "white"}},
)
figure.update_geos(
    showland=True,
    landcolor="#f1f3f4",
    showcountries=True,
    countrycolor="#cbd3da",
    showocean=True,
    oceancolor="#edf5fa",
)
figure.update_layout(
    template="plotly_white",
    height=560,
    margin={"l": 10, "r": 10, "t": 35, "b": 10},
    font={"family": "Arial, sans-serif", "size": 13, "color": "#23384a"},
    paper_bgcolor="white",
)
render_plotly_chart(figure, width="stretch", key="spatial_distribution_map")
st.caption(f"Mapped {len(map_data):,} of {len(data):,} rows with valid coordinates.")
if item.get("source"):
    st.caption(f"Dataset source: {item['source']}")
