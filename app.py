import streamlit as st

st.set_page_config(page_title="DataDive", page_icon="🧪", layout="wide")

# The public Community Cloud app sets this secret and only serves bundled
# reference data. A local run without the secret gets the full DataDive app.
try:
    public_reference_mode = st.secrets.get("DATADIVE_PUBLIC_MODE", False) is True
except Exception:
    public_reference_mode = False

if public_reference_mode:
    st.navigation(
        [st.Page("public_app.py", title="Reference data", default=True)],
        position="hidden",
    ).run()
    st.stop()

navigation = st.navigation(
    {
        "Home": [st.Page("pages/0_Home.py", title="Home", icon="🏠", default=True)],
        "Import": [
            st.Page("pages/1_Data_Import.py", title="1. File upload", icon="📁"),
            st.Page("pages/2_Online_Search.py", title="2. Online search · under development", icon="🌐"),
            st.Page("pages/3_Database_Handling.py", title="3. Manage library", icon="🧪"),
        ],
        "Process": [
            st.Page("pages/4_Data_Mapping.py", title="4. Data mapping", icon="🧭"),
            st.Page("pages/5_Data_Processing_and_Validation.py", title="5. Data processing", icon="⚙️"),
            st.Page("pages/6_Data_Query.py", title="6. Data query", icon="🔎"),
        ],
        "Visualize": [
            st.Page("pages/7_Visualizations.py", title="7. Plots & diagrams", icon="📊"),
            st.Page("pages/8_Plot_Gallery.py", title="8. Plot gallery", icon="🗂️"),
            st.Page("pages/8_Statistical_Analysis.py", title="9. Statistical analysis", icon="📈"),
        ],
        "Documentation": [
            st.Page("pages/10_User_Guide.py", title="User guide", icon="📘"),
            st.Page("pages/9_Teaching_Example.py", title="Teaching example", icon="🎓"),
        ],
    },
    position="hidden",
    expanded=True,
)
navigation.run()
