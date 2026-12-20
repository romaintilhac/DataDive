import streamlit as st

st.set_page_config(page_title="DataDive", page_icon="📚", layout="wide", initial_sidebar_state="collapsed")

navigation = st.navigation(
    {
        "Home": [st.Page("pages/0_Home.py", title="Home", icon="🏠", default=True)],
        "Project": [st.Page("pages/12_Project.py", title="Project workspace", icon="📁")],
        "Datasets": [
            st.Page("pages/3_Database_Handling.py", title="Datasets", icon="📊"),
            st.Page("pages/11_Relational_Database.py", title="Create dataset / database", icon="📊"),
            st.Page("pages/4_Edit_Datasets.py", title="Edit datasets", icon="✏️"),
            st.Page("pages/1_Data_Import.py", title="File upload", icon="📁"),
            st.Page("pages/2_Online_Search.py", title="Online search", icon="🌐"),
            st.Page("pages/4_Data_Mapping.py", title="Data mapping", icon="🧭"),
            st.Page("pages/5_Data_Processing_and_Validation.py", title="Data processing", icon="⚙️"),
            st.Page("pages/6_Data_Query.py", title="Data query", icon="🔎"),
        ],
        "Visualize": [
            st.Page("pages/7_Visualizations.py", title="7. Plots & diagrams", icon="📊"),
            st.Page("pages/13_HfNd_Examples.py", title="Spatial distribution", icon="🌍"),
            st.Page("pages/8_Batch_Plotting.py", title="Batch plotting", icon="🧩"),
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
