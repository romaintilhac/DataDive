import streamlit as st
import pandas as pd
import numpy as np
from utils.data_processing import DataProcessor
from utils.calculations import GeochemicalCalculator
from utils.visualizations import GeochemicalPlotter

# Page configuration
st.set_page_config(
    page_title="Data Dive",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if 'data_processor' not in st.session_state:
    st.session_state.data_processor = DataProcessor()
if 'calculator' not in st.session_state:
    st.session_state.calculator = GeochemicalCalculator()
if 'plotter' not in st.session_state:
    st.session_state.plotter = GeochemicalPlotter()
if 'main_data' not in st.session_state:
    st.session_state.main_data = None
if 'processed_data' not in st.session_state:
    st.session_state.processed_data = None

# Main page
st.title("🧪 DataDive")
st.markdown("""
Explore geochemical data through five coordinated workspaces:
- **1. Data upload and online databases**: import local files and data from online sources
- **2. M3G database handling**: inspect and maintain M3G reference libraries
- **3. Dataset query**: filter one dataset or search the whole library together
- **4. Data processing and validation**: inspect, clean, transform, and calculate derived parameters
- **5. Visualizations and statistics**: create plots and compare groups with statistical tools
""")

# Sidebar navigation
st.sidebar.title("Navigation")
st.sidebar.markdown("Use the pages in the sidebar to navigate through different analysis steps.")

# Data status indicator
if st.session_state.main_data is not None:
    dataset_label = st.session_state.get("main_dataset_name", "Main analysis dataset")
    st.sidebar.success(f"✅ {dataset_label}: {len(st.session_state.main_data)} records")
    comparison_names = st.session_state.get("comparison_dataset_names", [])
    st.sidebar.write(f"**Comparison datasets:** {len(comparison_names)}")
    
    # Show basic data info
    st.sidebar.markdown("### Data Summary")
    st.sidebar.write(f"**Samples**: {len(st.session_state.main_data)}")
    
    if 'Sample' in st.session_state.main_data.columns:
        unique_samples = st.session_state.main_data['Sample'].nunique()
        st.sidebar.write(f"**Unique Samples**: {unique_samples}")
    
    if 'Lithology' in st.session_state.main_data.columns:
        unique_lithologies = st.session_state.main_data['Lithology'].nunique()
        st.sidebar.write(f"**Lithologies**: {unique_lithologies}")
    
    if 'Zone' in st.session_state.main_data.columns:
        unique_zones = st.session_state.main_data['Zone'].nunique()
        st.sidebar.write(f"**Zones**: {unique_zones}")
else:
    st.sidebar.info("📁 No main dataset selected. Start at Step 1 to import data.")

# Main content area
col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    st.subheader("1. Data upload and online databases")
    st.markdown("Import named datasets from files and online sources.")
    if st.button("Open Step 1", use_container_width=True):
        st.switch_page("pages/1_Data_Upload_and_Database_Handling.py")

with col2:
    st.subheader("2. M3G database handling")
    st.markdown("Inspect, create, and safely update M3G reference libraries.")
    if st.button("Open Step 2", use_container_width=True):
        st.switch_page("pages/2_M3G_Database_Handling.py")

with col3:
    st.subheader("3. Dataset query")
    st.markdown("Filter one dataset or query the full dataset library together.")
    if st.button("Open Step 3", use_container_width=True):
        st.switch_page("pages/3_Dataset_Query.py")

with col4:
    st.subheader("4. Data processing and validation")
    st.markdown("Validate, clean, transform, and calculate derived geochemical parameters.")
    if st.button("Open Step 4", use_container_width=True):
        st.switch_page("pages/4_Data_Processing_and_Validation.py")

with col5:
    st.subheader("5. Visualizations and statistics")
    st.markdown("Create interactive plots and compare groups with statistical analyses.")
    if st.button("Open Step 5", use_container_width=True):
        st.switch_page("pages/5_Visualizations_and_Statistics.py")

# Quick start section
st.markdown("---")
st.subheader("🚀 Quick Start Guide")

with st.expander("How to use this application"):
    st.markdown("""
    1. **Import and assign roles**: Add datasets, choose one for the main analysis, and optionally flag comparison datasets
    2. **Query datasets**: Filter a single dataset or query all datasets as a combined table
    3. **Process and validate**: Inspect data quality, clean data, and calculate derived parameters
    4. **Visualize and analyze**: Create plots, explore groups, and run statistics
    """)

with st.expander("Supported Data Formats"):
    st.markdown("""
    **File Types**: CSV, Excel (.xlsx, .xls)
    
    **Required Columns**:
    - Sample: Sample identifier
    - Major elements: SiO2, TiO2, Al2O3, FeO, MnO, MgO, CaO, Na2O, K2O, P2O5
    - Trace elements: REE, transition metals, HFSE
    - Isotope ratios: 87Sr/86Sr, 143Nd/144Nd, 176Hf/177Hf (optional)
    
    **Optional Columns**:
    - Lithology: Rock type classification
    - Zone: Geological zone or unit
    - Coordinates: Lat, Long for spatial analysis
    """)

# Footer
st.markdown("---")
st.markdown("**Geochemical Data Analysis Platform** | Built with Streamlit")
