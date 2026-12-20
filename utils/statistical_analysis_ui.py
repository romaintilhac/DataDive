"""Statistical analysis renderer for the unified Explore and Analyze page."""

import streamlit as st
from utils.plot_formatting import format_oxide_formula, render_dataframe, render_plotly_chart
from utils.navigation import render_section_description

from utils.data_status_ui import render_current_data_status
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import scipy.stats as stats
from scipy.stats import pearsonr, spearmanr, kendalltau
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from utils.plot_styles import (
    add_separate_encoding_legends,
    apply_plot_style,
    render_plot_style_controls,
    sanitize_plot_dataframe,
)


if "main_data" not in st.session_state:
    st.session_state.main_data = None
if "processed_data" not in st.session_state:
    st.session_state.processed_data = None



def render_statistical_analysis(*, color_col=None, style_col=None, color_map=None, symbol_map=None):
    st.title("📈 Statistical Analysis")

    # Check if data is loaded
    if st.session_state.main_data is None:
        st.warning("⚠️ No data loaded. Please upload data first.")
        if st.button("Go to Data Upload"):
            st.switch_page("pages/1_Data_Import.py")
        st.stop()

    # Use processed data if available, otherwise use main data
    if st.session_state.get("analysis_data") is not None:
        df = st.session_state.analysis_data.copy()
        st.info(f"Using the filtered dataset from Data Upload ({len(df)} samples).")
    elif 'processed_data' in st.session_state and st.session_state.processed_data is not None:
        df = st.session_state.processed_data.copy()
        st.info("📊 Using processed data with calculated parameters")
    else:
        df = st.session_state.main_data.copy()
        st.info("📋 Using raw data - consider processing data first for additional analysis options")

    df = sanitize_plot_dataframe(df)

    render_current_data_status(df)

    plot_registry = st.session_state.setdefault("visual_plot_registry", {})
    for key in list(st.session_state.keys()):
        if key.endswith("_plot"):
            figure = st.session_state.get(key)
            if hasattr(figure, "to_plotly_json"):
                plot_registry.setdefault(key.removesuffix("_plot").replace("_", " ").title(), figure)
    def plot_button(label, key):
        action_cols = st.columns([1, 1, 2])
        with action_cols[0]:
            create_clicked = st.button("Create new plot", key=f"{key}_create", width="stretch")
        target = None
        with action_cols[1]:
            if plot_registry:
                plot_names = list(plot_registry)
                if st.session_state.get("visual_plot_target") not in plot_names:
                    st.session_state["visual_plot_target"] = plot_names[0]
                target = st.selectbox("Selected plot", plot_names, key=f"{key}_target", label_visibility="collapsed")
            update_clicked = st.button("Update selected plot", key=f"{key}_update", width="stretch", disabled=not plot_registry)
        with action_cols[2]:
            render_section_description(f"{label} · creates a new plot or replaces the selected plot.")
        if create_clicked:
            st.session_state["_pending_plot_action"] = "create"
            return True
        if update_clicked and target:
            st.session_state["visual_plot_target"] = target
            st.session_state["_pending_plot_action"] = "update"
            return True
        return False

    def record_plot(figure, plot_type, legacy_key):
        figure = apply_plot_style(figure, plot_style)
        if st.session_state.get("_pending_plot_action") == "update" and plot_registry:
            name = st.session_state.get("visual_plot_target", next(iter(plot_registry)))
            plot_registry[name] = figure
            st.success(f"Updated plot {name}.")
        else:
            base = plot_type
            name = base
            index = 2
            while name in plot_registry:
                name = f"{base} ({index})"
                index += 1
            plot_registry[name] = figure
            st.session_state["visual_plot_target"] = name
            st.success(f"Created plot {name}.")
        st.session_state[legacy_key] = figure
        st.session_state["current_plot"] = figure

    plot_style = render_plot_style_controls()
    for plot_name, figure in list(plot_registry.items()):
        plot_registry[plot_name] = apply_plot_style(figure, plot_style)

    # Get numeric and categorical columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

    # Statistical analysis tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["Summary Statistics", "Correlation Analysis", "Hypothesis Testing", "Multivariate Analysis", "Advanced Analytics"])

    with tab1:
        st.subheader("📊 Summary Statistics")
    
        # Basic statistics
        st.subheader("🔢 Descriptive Statistics")
    
        col1, col2 = st.columns([1, 2])
    
        with col1:
            st.write("**Statistics Settings:**")
        
            # Column selection
            selected_columns = st.multiselect(
                "Select columns for analysis",
                numeric_cols,
                default=numeric_cols[:5] if len(numeric_cols) > 5 else numeric_cols,
                format_func=format_oxide_formula,
            )
        
            # Group by option
            group_options = ['None'] + categorical_cols
            selected_group = st.session_state.get('analysis_group_column')
            group_by = st.selectbox("Group by", group_options, index=group_options.index(selected_group) if selected_group in group_options else 0, key="stats_group_by", format_func=format_oxide_formula)
        
            # Statistics to include
            include_stats = st.multiselect(
                "Include statistics",
                ['count', 'mean', 'std', 'min', '25%', '50%', '75%', 'max', 'skew', 'kurtosis'],
                default=['count', 'mean', 'std', 'min', '25%', '50%', '75%', 'max']
            )
        
            if st.button("Calculate Statistics", type="primary"):
                if selected_columns:
                    if group_by != 'None':
                        # Grouped statistics
                        stats_df = df.groupby(group_by)[selected_columns].describe()
                    
                        # Add skewness and kurtosis if requested
                        if 'skew' in include_stats:
                            skew_df = df.groupby(group_by)[selected_columns].skew()
                            for col in selected_columns:
                                stats_df[(col, 'skew')] = skew_df[col]
                    
                        if 'kurtosis' in include_stats:
                            kurt_df = df.groupby(group_by)[selected_columns].apply(lambda x: x.kurtosis())
                            for col in selected_columns:
                                stats_df[(col, 'kurtosis')] = kurt_df[col]
                    
                        st.session_state.summary_stats = stats_df
                    else:
                        # Overall statistics
                        stats_df = df[selected_columns].describe()
                    
                        # Add skewness and kurtosis if requested
                        if 'skew' in include_stats:
                            skew_row = df[selected_columns].skew()
                            stats_df.loc['skew'] = skew_row
                    
                        if 'kurtosis' in include_stats:
                            kurt_row = df[selected_columns].kurtosis()
                            stats_df.loc['kurtosis'] = kurt_row
                    
                        st.session_state.summary_stats = stats_df
                
                    st.success("✅ Statistics calculated!")
                else:
                    st.error("Please select at least one column")
    
        with col2:
            if 'summary_stats' in st.session_state:
                st.write("**Summary Statistics:**")
                render_dataframe(st.session_state.summary_stats, width="stretch")
            else:
                st.info("Configure settings and click 'Calculate Statistics'")
    
        # Distribution analysis
        st.subheader("📊 Distribution Analysis")
    
        col1, col2 = st.columns([1, 2])
    
        with col1:
            st.write("**Distribution Settings:**")
        
            dist_column = st.selectbox("Select column", numeric_cols, key="dist_col", format_func=format_oxide_formula)
            distribution_plot_type = st.selectbox(
                "Plot type", ["Histogram", "Box plot"], key="distribution_plot_type",
            )
            group_options = ['None'] + categorical_cols
            selected_group = st.session_state.get('analysis_group_column')
            group_by_dist = st.selectbox("Group by", group_options, index=group_options.index(selected_group) if selected_group in group_options else 0, key="dist_group", format_func=format_oxide_formula)
            histogram_bins = st.slider("Histogram bins", 5, 100, 30, key="distribution_histogram_bins", disabled=distribution_plot_type != "Histogram")
        
            # Normality tests
            test_normality = st.checkbox("Test for normality", value=True)
        
            if plot_button("Analyze Distribution", "create_distribution_plot"):
                if dist_column in df.columns:
                    if distribution_plot_type == "Box plot":
                        if group_by_dist != "None":
                            fig = px.box(
                                df, x=group_by_dist, y=dist_column, color=group_by_dist,
                                title=f"{dist_column} by {group_by_dist}",
                            )
                        else:
                            fig = px.box(df, y=dist_column, title=f"Distribution of {dist_column}")
                        plot_name = f"Box plot · {dist_column}"
                    else:
                        fig = px.histogram(
                            df,
                            x=dist_column,
                            color=None if group_by_dist == "None" else group_by_dist,
                            nbins=histogram_bins,
                            marginal="box",
                            title=f"Distribution of {dist_column}" + (f" by {group_by_dist}" if group_by_dist != "None" else ""),
                        )
                        plot_name = f"Histogram · {dist_column}"
                
                    fig.update_layout(template='plotly_white')
                    record_plot(fig, plot_name, "dist_plot")
                
                    # Normality tests
                    if test_normality:
                        # Shapiro-Wilk test (for sample size < 5000)
                        if len(df[dist_column].dropna()) < 5000:
                            stat_sw, p_sw = stats.shapiro(df[dist_column].dropna())
                            st.session_state.normality_results = {
                                'shapiro_stat': stat_sw,
                                'shapiro_p': p_sw,
                                'shapiro_normal': p_sw > 0.05
                            }
                    
                        # D'Agostino's test
                        stat_da, p_da = stats.normaltest(df[dist_column].dropna())
                        st.session_state.normality_results.update({
                            'dagostino_stat': stat_da,
                            'dagostino_p': p_da,
                            'dagostino_normal': p_da > 0.05
                        })
                
                    st.success("✅ Distribution analysis completed!")
                else:
                    st.error("Selected column not found")
    
        with col2:
            if 'dist_plot' in st.session_state:
                render_plotly_chart(st.session_state.dist_plot, width="stretch", key="stats_distribution")
            
                # Show normality test results
                if 'normality_results' in st.session_state:
                    st.write("**Normality Test Results:**")
                    results = st.session_state.normality_results
                
                    if 'shapiro_stat' in results:
                        st.write(f"**Shapiro-Wilk Test:**")
                        st.write(f"- Statistic: {results['shapiro_stat']:.4f}")
                        st.write(f"- p-value: {results['shapiro_p']:.4f}")
                        st.write(f"- Normal distribution: {'Yes' if results['shapiro_normal'] else 'No'}")
                
                    st.write(f"**D'Agostino's Test:**")
                    st.write(f"- Statistic: {results['dagostino_stat']:.4f}")
                    st.write(f"- p-value: {results['dagostino_p']:.4f}")
                    st.write(f"- Normal distribution: {'Yes' if results['dagostino_normal'] else 'No'}")
            else:
                st.info("Configure distribution settings and click 'Analyze Distribution'")

    with tab2:
        st.subheader("🔗 Correlation Analysis")
    
        # Correlation matrix
        st.subheader("📊 Correlation Matrix")
    
        col1, col2 = st.columns([1, 2])
    
        with col1:
            st.write("**Correlation Settings:**")
        
            # Column selection
            corr_columns = st.multiselect(
                "Select columns for correlation",
                numeric_cols,
                default=numeric_cols[:8] if len(numeric_cols) > 8 else numeric_cols,
                format_func=format_oxide_formula,
            )
        
            # Correlation method
            corr_method = st.selectbox("Correlation method", ['pearson', 'spearman', 'kendall'])
        
            # Significance level
            alpha = st.slider("Significance level (α)", 0.01, 0.10, 0.05, 0.01)
        
            if plot_button("Calculate Correlations", "create_stat_correlation_plot"):
                if len(corr_columns) >= 2:
                    # Calculate correlation matrix
                    corr_matrix = df[corr_columns].corr(method=corr_method)
                
                    # Calculate p-values
                    p_values = np.zeros((len(corr_columns), len(corr_columns)))
                    for i, col1 in enumerate(corr_columns):
                        for j, col2 in enumerate(corr_columns):
                            if i != j:
                                if corr_method == 'pearson':
                                    _, p_val = pearsonr(df[col1].dropna(), df[col2].dropna())
                                elif corr_method == 'spearman':
                                    _, p_val = spearmanr(df[col1].dropna(), df[col2].dropna())
                                else:  # kendall
                                    _, p_val = kendalltau(df[col1].dropna(), df[col2].dropna())
                                p_values[i, j] = p_val
                
                    # Create significance mask
                    significant_mask = p_values < alpha
                
                    # Store results
                    st.session_state.corr_matrix = corr_matrix
                    st.session_state.p_values = p_values
                    st.session_state.significant_mask = significant_mask
                
                    # Create correlation heatmap
                    fig = px.imshow(
                        corr_matrix,
                        text_auto=True,
                        aspect="auto",
                        title=f"{corr_method.title()} Correlation Matrix",
                        color_continuous_scale='RdBu_r',
                        zmin=-1,
                        zmax=1
                    )
                
                    fig.update_layout(width=600, height=600, template='plotly_white')
                    record_plot(fig, "Statistical correlation heatmap", "corr_heatmap")
                
                    st.success("✅ Correlation analysis completed!")
                else:
                    st.error("Please select at least 2 columns")
    
        with col2:
            if 'corr_heatmap' in st.session_state:
                render_plotly_chart(st.session_state.corr_heatmap, width="stretch", key="stats_correlation_heatmap")
            
                # Show significant correlations
                if 'corr_matrix' in st.session_state:
                    st.write("**Significant Correlations:**")
                
                    corr_matrix = st.session_state.corr_matrix
                    p_values = st.session_state.p_values
                    significant_mask = st.session_state.significant_mask
                
                    significant_corrs = []
                    for i in range(len(corr_matrix.columns)):
                        for j in range(i+1, len(corr_matrix.columns)):
                            if significant_mask[i, j]:
                                significant_corrs.append({
                                    'Variable 1': corr_matrix.columns[i],
                                    'Variable 2': corr_matrix.columns[j],
                                    'Correlation': corr_matrix.iloc[i, j],
                                    'p-value': p_values[i, j]
                                })
                
                    if significant_corrs:
                        sig_df = pd.DataFrame(significant_corrs)
                        sig_df = sig_df.sort_values('Correlation', key=abs, ascending=False)
                        render_dataframe(sig_df, width="stretch")
                    else:
                        st.info("No significant correlations found at the selected significance level")
            else:
                st.info("Configure correlation settings and click 'Calculate Correlations'")
    
        # Pairwise analysis
        st.subheader("🔍 Pairwise Analysis")
    
        col1, col2 = st.columns([1, 2])
    
        with col1:
            st.write("**Pairwise Settings:**")
        
            var1 = st.selectbox("Variable 1", numeric_cols, key="pair_var1", format_func=format_oxide_formula)
            var2 = st.selectbox("Variable 2", numeric_cols, index=1 if len(numeric_cols) > 1 else 0, key="pair_var2", format_func=format_oxide_formula)

            if plot_button("Analyze Pair", "create_pair_plot"):
                if var1 != var2:
                    # Create scatter plot
                    fig = px.scatter(
                        df, 
                        x=var1, 
                        y=var2, 
                        color=color_col,
                        symbol=style_col,
                        color_discrete_map=color_map or {},
                        symbol_map=symbol_map or {},
                        trendline="ols",
                        title=f"{var2} vs {var1}"
                    )
                
                    add_separate_encoding_legends(
                        fig, df, color_col=color_col, style_col=style_col,
                        color_map=color_map, symbol_map=symbol_map,
                    )
                    fig.update_layout(template='plotly_white')
                    record_plot(fig, f"{var2} vs {var1}", "pair_plot")
                
                    # Calculate correlation and regression statistics
                    correlation, p_value = pearsonr(df[var1].dropna(), df[var2].dropna())
                
                    # Linear regression
                    slope, intercept, r_value, p_value_reg, std_err = stats.linregress(df[var1].dropna(), df[var2].dropna())
                
                    st.session_state.pair_stats = {
                        'correlation': correlation,
                        'p_value': p_value,
                        'r_squared': r_value**2,
                        'slope': slope,
                        'intercept': intercept,
                        'std_error': std_err
                    }
                
                    st.success("✅ Pairwise analysis completed!")
                else:
                    st.error("Please select different variables")
    
        with col2:
            if 'pair_plot' in st.session_state:
                render_plotly_chart(st.session_state.pair_plot, width="stretch", key="stats_pair_plot")
            
                # Show regression statistics
                if 'pair_stats' in st.session_state:
                    st.write("**Regression Statistics:**")
                    stats_data = st.session_state.pair_stats
                
                    st.write(f"**Correlation coefficient (r):** {stats_data['correlation']:.4f}")
                    st.write(f"**p-value:** {stats_data['p_value']:.4f}")
                    st.write(f"**R-squared:** {stats_data['r_squared']:.4f}")
                    st.write(f"**Slope:** {stats_data['slope']:.4f}")
                    st.write(f"**Intercept:** {stats_data['intercept']:.4f}")
                    st.write(f"**Standard error:** {stats_data['std_error']:.4f}")
            else:
                st.info("Configure pairwise settings and click 'Analyze Pair'")

    with tab3:
        st.subheader("🧪 Hypothesis Testing")
    
        # t-tests
        st.subheader("📊 t-Tests")
    
        col1, col2 = st.columns([1, 2])
    
        with col1:
            st.write("**t-Test Settings:**")
        
            test_type = st.selectbox("Test type", ["One-sample t-test", "Two-sample t-test", "Paired t-test"])
            test_variable = st.selectbox("Test variable", numeric_cols, key="ttest_var", format_func=format_oxide_formula)
        
            if test_type == "One-sample t-test":
                test_value = st.number_input("Test value (μ₀)", value=0.0)
            elif test_type == "Two-sample t-test":
                group_variable = st.selectbox("Group variable", categorical_cols, index=categorical_cols.index(st.session_state.analysis_group_column) if st.session_state.get("analysis_group_column") in categorical_cols else 0, key="ttest_group")
                if group_variable in df.columns:
                    unique_groups = df[group_variable].unique()
                    if len(unique_groups) >= 2:
                        group1 = st.selectbox("Group 1", unique_groups, key="ttest_group1")
                        group2 = st.selectbox("Group 2", unique_groups, index=1 if len(unique_groups) > 1 else 0, key="ttest_group2")
                    else:
                        st.warning("Selected group variable has fewer than 2 unique values")
            else:  # Paired t-test
                variable2 = st.selectbox("Second variable", numeric_cols, key="ttest_var2", format_func=format_oxide_formula)
        
            alpha_test = st.slider("Significance level", 0.01, 0.10, 0.05, 0.01, key="ttest_alpha")
        
            if st.button("Perform t-Test", type="primary"):
                try:
                    if test_type == "One-sample t-test":
                        data = df[test_variable].dropna()
                        t_stat, p_value = stats.ttest_1samp(data, test_value)
                    
                        result = {
                            'test_type': test_type,
                            't_statistic': t_stat,
                            'p_value': p_value,
                            'significant': p_value < alpha_test,
                            'mean': data.mean(),
                            'test_value': test_value,
                            'n': len(data)
                        }
                
                    elif test_type == "Two-sample t-test":
                        group1_data = df[df[group_variable] == group1][test_variable].dropna()
                        group2_data = df[df[group_variable] == group2][test_variable].dropna()
                    
                        t_stat, p_value = stats.ttest_ind(group1_data, group2_data)
                    
                        result = {
                            'test_type': test_type,
                            't_statistic': t_stat,
                            'p_value': p_value,
                            'significant': p_value < alpha_test,
                            'group1_mean': group1_data.mean(),
                            'group2_mean': group2_data.mean(),
                            'group1_n': len(group1_data),
                            'group2_n': len(group2_data),
                            'group1_name': group1,
                            'group2_name': group2
                        }
                
                    else:  # Paired t-test
                        data1 = df[test_variable].dropna()
                        data2 = df[variable2].dropna()
                    
                        # Align data by index
                        common_index = data1.index.intersection(data2.index)
                        data1_aligned = data1.loc[common_index]
                        data2_aligned = data2.loc[common_index]
                    
                        t_stat, p_value = stats.ttest_rel(data1_aligned, data2_aligned)
                    
                        result = {
                            'test_type': test_type,
                            't_statistic': t_stat,
                            'p_value': p_value,
                            'significant': p_value < alpha_test,
                            'mean_diff': (data1_aligned - data2_aligned).mean(),
                            'n_pairs': len(common_index),
                            'var1_name': test_variable,
                            'var2_name': variable2
                        }
                
                    st.session_state.ttest_result = result
                    st.success("✅ t-Test completed!")
                
                except Exception as e:
                    st.error(f"Error performing t-test: {str(e)}")
    
        with col2:
            if 'ttest_result' in st.session_state:
                st.write("**t-Test Results:**")
                result = st.session_state.ttest_result
            
                st.write(f"**Test type:** {result['test_type']}")
                st.write(f"**t-statistic:** {result['t_statistic']:.4f}")
                st.write(f"**p-value:** {result['p_value']:.4f}")
                st.write(f"**Significant:** {'Yes' if result['significant'] else 'No'}")
            
                if result['test_type'] == "One-sample t-test":
                    st.write(f"**Sample mean:** {result['mean']:.4f}")
                    st.write(f"**Test value:** {result['test_value']:.4f}")
                    st.write(f"**Sample size:** {result['n']}")
                elif result['test_type'] == "Two-sample t-test":
                    st.write(f"**{result['group1_name']} mean:** {result['group1_mean']:.4f}")
                    st.write(f"**{result['group2_name']} mean:** {result['group2_mean']:.4f}")
                    st.write(f"**{result['group1_name']} n:** {result['group1_n']}")
                    st.write(f"**{result['group2_name']} n:** {result['group2_n']}")
                else:  # Paired t-test
                    st.write(f"**Mean difference:** {result['mean_diff']:.4f}")
                    st.write(f"**Number of pairs:** {result['n_pairs']}")
                    st.write(f"**Variable 1:** {result['var1_name']}")
                    st.write(f"**Variable 2:** {result['var2_name']}")
            else:
                st.info("Configure t-test settings and click 'Perform t-Test'")
    
        # ANOVA
        st.subheader("📊 Analysis of Variance (ANOVA)")
    
        col1, col2 = st.columns([1, 2])
    
        with col1:
            st.write("**ANOVA Settings:**")
        
            anova_variable = st.selectbox("Dependent variable", numeric_cols, key="anova_var", format_func=format_oxide_formula)
            anova_group = st.selectbox("Group variable", categorical_cols, index=categorical_cols.index(st.session_state.analysis_group_column) if st.session_state.get("analysis_group_column") in categorical_cols else 0, key="anova_group")
        
            if st.button("Perform ANOVA", type="primary"):
                try:
                    if anova_group in df.columns:
                        groups = []
                        group_names = []
                    
                        for group_name in df[anova_group].unique():
                            if pd.notna(group_name):
                                group_data = df[df[anova_group] == group_name][anova_variable].dropna()
                                if len(group_data) > 0:
                                    groups.append(group_data)
                                    group_names.append(group_name)
                    
                        if len(groups) >= 2:
                            f_stat, p_value = stats.f_oneway(*groups)
                        
                            # Calculate group statistics
                            group_stats = []
                            for i, group_data in enumerate(groups):
                                group_stats.append({
                                    'Group': group_names[i],
                                    'N': len(group_data),
                                    'Mean': group_data.mean(),
                                    'Std Dev': group_data.std(),
                                    'Min': group_data.min(),
                                    'Max': group_data.max()
                                })
                        
                            result = {
                                'f_statistic': f_stat,
                                'p_value': p_value,
                                'significant': p_value < 0.05,
                                'group_stats': pd.DataFrame(group_stats),
                                'n_groups': len(groups)
                            }
                        
                            st.session_state.anova_result = result
                            st.success("✅ ANOVA completed!")
                        else:
                            st.error("Need at least 2 groups with data for ANOVA")
                    else:
                        st.error("Group variable not found")
                except Exception as e:
                    st.error(f"Error performing ANOVA: {str(e)}")
    
        with col2:
            if 'anova_result' in st.session_state:
                st.write("**ANOVA Results:**")
                result = st.session_state.anova_result
            
                st.write(f"**F-statistic:** {result['f_statistic']:.4f}")
                st.write(f"**p-value:** {result['p_value']:.4f}")
                st.write(f"**Significant:** {'Yes' if result['significant'] else 'No'}")
                st.write(f"**Number of groups:** {result['n_groups']}")
            
                st.write("**Group Statistics:**")
                render_dataframe(result['group_stats'], width="stretch")
            else:
                st.info("Configure ANOVA settings and click 'Perform ANOVA'")

    with tab4:
        st.subheader("🎯 Multivariate Analysis")
    
        # Principal Component Analysis
        st.subheader("🔍 Principal Component Analysis (PCA)")
    
        col1, col2 = st.columns([1, 2])
    
        with col1:
            st.write("**PCA Settings:**")
        
            pca_columns = st.multiselect(
                "Select variables for PCA",
                numeric_cols,
                default=numeric_cols[:5] if len(numeric_cols) > 5 else numeric_cols,
                format_func=format_oxide_formula,
            )
        
            standardize = st.checkbox("Standardize variables", value=True)

            if plot_button("Perform PCA", "create_pca_plot"):
                if len(pca_columns) >= 2:
                    try:
                        # Prepare data
                        pca_data = df[pca_columns].dropna()
                    
                        if standardize:
                            scaler = StandardScaler()
                            pca_data_scaled = scaler.fit_transform(pca_data)
                        else:
                            pca_data_scaled = pca_data.values
                    
                        # Perform PCA
                        pca = PCA()
                        pca_result = pca.fit_transform(pca_data_scaled)
                    
                        # Create results dataframe
                        pca_df = pd.DataFrame(pca_result, columns=[f'PC{i+1}' for i in range(pca_result.shape[1])])
                        pca_df.index = pca_data.index
                    
                        # Add original categorical columns
                        for col in categorical_cols:
                            if col in df.columns:
                                pca_df[col] = df.loc[pca_data.index, col]
                    
                        # Store results
                        st.session_state.pca_result = pca_df
                        st.session_state.pca_explained_variance = pca.explained_variance_ratio_
                        st.session_state.pca_components = pd.DataFrame(
                            pca.components_.T,
                            columns=[f'PC{i+1}' for i in range(pca.components_.shape[0])],
                            index=pca_columns
                        )
                    
                        # Create PCA plot
                        fig = px.scatter(
                            pca_df, 
                            x='PC1', 
                            y='PC2',
                            color=color_col,
                            symbol=style_col,
                            color_discrete_map=color_map or {},
                            symbol_map=symbol_map or {},
                            title='PCA Plot (PC1 vs PC2)'
                        )
                    
                        add_separate_encoding_legends(
                            fig, pca_df, color_col=color_col, style_col=style_col,
                            color_map=color_map, symbol_map=symbol_map,
                        )
                        fig.update_layout(template='plotly_white')
                        record_plot(fig, "PCA plot", "pca_plot")
                    
                        st.success("✅ PCA completed!")
                    
                    except Exception as e:
                        st.error(f"Error performing PCA: {str(e)}")
                else:
                    st.error("Please select at least 2 variables")
    
        with col2:
            if 'pca_plot' in st.session_state:
                render_plotly_chart(st.session_state.pca_plot, width="stretch", key="stats_pca_plot")
            
                # Show explained variance
                if 'pca_explained_variance' in st.session_state:
                    st.write("**Explained Variance:**")
                    explained_var = st.session_state.pca_explained_variance
                
                    var_df = pd.DataFrame({
                        'Component': [f'PC{i+1}' for i in range(len(explained_var))],
                        'Explained Variance': explained_var,
                        'Cumulative Variance': np.cumsum(explained_var)
                    })
                
                    render_dataframe(var_df.head(10), width="stretch")
            else:
                st.info("Configure PCA settings and click 'Perform PCA'")
    
        # Show component loadings
        if 'pca_components' in st.session_state:
            st.subheader("📊 Component Loadings")
        
            components_df = st.session_state.pca_components
        
            # Create loadings heatmap
            fig = px.imshow(
                components_df.T,
                text_auto=True,
                aspect="auto",
                title="PCA Component Loadings",
                color_continuous_scale='RdBu_r'
            )
        
            fig.update_layout(width=800, height=400, template='plotly_white')
            if plot_button("Save/update PCA loadings plot", "save_pca_loadings_plot"):
                record_plot(fig, "PCA loadings heatmap", "pca_loadings_plot")
            render_plotly_chart(fig, width="stretch", key="stats_pca_loadings_plot")
        
            # Show loadings table
            render_dataframe(components_df, width="stretch")
    
        # Cluster Analysis
        st.subheader("🎯 Cluster Analysis")
    
        col1, col2 = st.columns([1, 2])
    
        with col1:
            st.write("**Clustering Settings:**")
        
            cluster_columns = st.multiselect(
                "Select variables for clustering",
                numeric_cols,
                default=numeric_cols[:3] if len(numeric_cols) > 3 else numeric_cols,
                format_func=format_oxide_formula,
            )
        
            n_clusters = st.slider("Number of clusters", 2, 10, 3)
            standardize_cluster = st.checkbox("Standardize variables", value=True, key="cluster_std")
        
            if plot_button("Perform Clustering", "create_cluster_plot"):
                if len(cluster_columns) >= 2:
                    try:
                        # Prepare data
                        cluster_data = df[cluster_columns].dropna()
                    
                        if standardize_cluster:
                            scaler = StandardScaler()
                            cluster_data_scaled = scaler.fit_transform(cluster_data)
                        else:
                            cluster_data_scaled = cluster_data.values
                    
                        # Perform K-means clustering
                        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
                        cluster_labels = kmeans.fit_predict(cluster_data_scaled)
                    
                        # Calculate silhouette score
                        silhouette = silhouette_score(cluster_data_scaled, cluster_labels)
                    
                        # Create results dataframe
                        cluster_df = cluster_data.copy()
                        cluster_df['Cluster'] = cluster_labels
                        cluster_df['Cluster'] = cluster_df['Cluster'].astype(str)
                    
                        # Store results
                        st.session_state.cluster_result = cluster_df
                        st.session_state.silhouette_score = silhouette
                    
                        # Create cluster plot
                        if len(cluster_columns) >= 2:
                            fig = px.scatter(
                                cluster_df, 
                                x=cluster_columns[0], 
                                y=cluster_columns[1],
                                color='Cluster',
                                title=f'K-means Clustering (k={n_clusters})'
                            )
                        
                            fig.update_layout(template='plotly_white')
                            record_plot(fig, "Cluster plot", "cluster_plot")
                    
                        st.success("✅ Clustering completed!")
                    
                    except Exception as e:
                        st.error(f"Error performing clustering: {str(e)}")
                else:
                    st.error("Please select at least 2 variables")
    
        with col2:
            if 'cluster_plot' in st.session_state:
                render_plotly_chart(st.session_state.cluster_plot, width="stretch", key="stats_cluster_plot")
            
                # Show clustering statistics
                if 'silhouette_score' in st.session_state:
                    st.write("**Clustering Statistics:**")
                    st.write(f"**Silhouette Score:** {st.session_state.silhouette_score:.4f}")
                
                    # Show cluster summary
                    if 'cluster_result' in st.session_state:
                        cluster_summary = st.session_state.cluster_result.groupby('Cluster').agg({
                            cluster_columns[0]: ['count', 'mean', 'std'],
                            cluster_columns[1]: ['mean', 'std'] if len(cluster_columns) > 1 else ['mean']
                        }).round(4)
                    
                        st.write("**Cluster Summary:**")
                        render_dataframe(cluster_summary, width="stretch")
            else:
                st.info("Configure clustering settings and click 'Perform Clustering'")

    with tab5:
        st.subheader("🔬 Advanced Analytics")
    
        # Outlier Detection
        st.subheader("🎯 Outlier Detection")
    
        col1, col2 = st.columns([1, 2])
    
        with col1:
            st.write("**Outlier Detection Settings:**")
        
            outlier_column = st.selectbox("Select variable", numeric_cols, key="outlier_var", format_func=format_oxide_formula)
            outlier_method = st.selectbox("Detection method", ["Z-score", "IQR", "Modified Z-score"])
        
            if outlier_method == "Z-score":
                z_threshold = st.slider("Z-score threshold", 1.0, 4.0, 2.0, 0.1)
            elif outlier_method == "IQR":
                iqr_multiplier = st.slider("IQR multiplier", 1.0, 3.0, 1.5, 0.1)
            else:  # Modified Z-score
                modified_z_threshold = st.slider("Modified Z-score threshold", 2.0, 5.0, 3.5, 0.1)
        
            if plot_button("Detect Outliers", "create_outlier_plot"):
                try:
                    data = df[outlier_column].dropna()
                
                    if outlier_method == "Z-score":
                        z_scores = np.abs(stats.zscore(data))
                        outliers = data[z_scores > z_threshold]
                        outlier_indices = data.index[z_scores > z_threshold]
                    
                    elif outlier_method == "IQR":
                        Q1 = data.quantile(0.25)
                        Q3 = data.quantile(0.75)
                        IQR = Q3 - Q1
                        lower_bound = Q1 - iqr_multiplier * IQR
                        upper_bound = Q3 + iqr_multiplier * IQR
                        outliers = data[(data < lower_bound) | (data > upper_bound)]
                        outlier_indices = outliers.index
                    
                    else:  # Modified Z-score
                        median = data.median()
                        mad = np.median(np.abs(data - median))
                        modified_z_scores = 0.6745 * (data - median) / mad
                        outliers = data[np.abs(modified_z_scores) > modified_z_threshold]
                        outlier_indices = outliers.index
                
                    # Create outlier plot
                    outlier_status = ['Outlier' if idx in outlier_indices else 'Normal' for idx in data.index]
                
                    plot_df = pd.DataFrame({
                        outlier_column: data,
                        'Status': outlier_status,
                        'Index': data.index
                    })
                
                    fig = px.scatter(
                        plot_df,
                        x='Index',
                        y=outlier_column,
                        color='Status',
                        title=f'Outlier Detection - {outlier_column} ({outlier_method})'
                    )
                
                    fig.update_layout(template='plotly_white')
                    record_plot(fig, "Outlier detection plot", "outlier_plot")
                
                    # Store outlier information
                    st.session_state.outlier_info = {
                        'n_outliers': len(outliers),
                        'outlier_percentage': (len(outliers) / len(data)) * 100,
                        'outlier_values': outliers.tolist(),
                        'outlier_indices': outlier_indices.tolist()
                    }
                
                    st.success("✅ Outlier detection completed!")
                
                except Exception as e:
                    st.error(f"Error detecting outliers: {str(e)}")
    
        with col2:
            if 'outlier_plot' in st.session_state:
                render_plotly_chart(st.session_state.outlier_plot, width="stretch", key="stats_outlier_plot")
            
                # Show outlier statistics
                if 'outlier_info' in st.session_state:
                    info = st.session_state.outlier_info
                
                    st.write("**Outlier Statistics:**")
                    st.write(f"**Number of outliers:** {info['n_outliers']}")
                    st.write(f"**Percentage of outliers:** {info['outlier_percentage']:.2f}%")
                
                    if info['n_outliers'] > 0:
                        st.write("**Outlier values:**")
                        outlier_df = pd.DataFrame({
                            'Index': info['outlier_indices'],
                            'Value': info['outlier_values']
                        })
                        render_dataframe(outlier_df, width="stretch")
            else:
                st.info("Configure outlier detection settings and click 'Detect Outliers'")
    
        # Data Quality Assessment
        st.subheader("📊 Data Quality Assessment")
    
        if st.button("Assess Data Quality", type="primary"):
            try:
                quality_report = {}
            
                # Missing values
                missing_counts = df.isnull().sum()
                missing_percentages = (missing_counts / len(df)) * 100
            
                quality_report['missing_data'] = pd.DataFrame({
                    'Column': missing_counts.index,
                    'Missing Count': missing_counts.values,
                    'Missing Percentage': missing_percentages.values
                })
            
                # Duplicate rows
                duplicate_count = df.duplicated().sum()
                quality_report['duplicates'] = duplicate_count
            
                # Data types
                quality_report['data_types'] = df.dtypes.value_counts()
            
                # Unique values for categorical columns
                categorical_info = []
                for col in categorical_cols:
                    if col in df.columns:
                        unique_count = df[col].nunique()
                        categorical_info.append({
                            'Column': col,
                            'Unique Values': unique_count,
                            'Most Common': df[col].mode().iloc[0] if not df[col].mode().empty else 'N/A'
                        })
            
                quality_report['categorical_info'] = pd.DataFrame(categorical_info)
            
                # Numeric data ranges
                numeric_info = []
                for col in numeric_cols:
                    if col in df.columns:
                        numeric_info.append({
                            'Column': col,
                            'Min': df[col].min(),
                            'Max': df[col].max(),
                            'Mean': df[col].mean(),
                            'Std Dev': df[col].std(),
                            'Zeros': (df[col] == 0).sum(),
                            'Negative': (df[col] < 0).sum()
                        })
            
                quality_report['numeric_info'] = pd.DataFrame(numeric_info)
            
                st.session_state.quality_report = quality_report
                st.success("✅ Data quality assessment completed!")
            
            except Exception as e:
                st.error(f"Error assessing data quality: {str(e)}")
    
        # Display quality report
        if 'quality_report' in st.session_state:
            report = st.session_state.quality_report
        
            st.write("**Data Quality Report:**")
        
            # Missing data
            st.write("**Missing Data:**")
            missing_data = report['missing_data']
            missing_data = missing_data[missing_data['Missing Count'] > 0]
            if not missing_data.empty:
                render_dataframe(missing_data, width="stretch")
            else:
                st.success("No missing data found!")
        
            # Duplicates
            st.write(f"**Duplicate Rows:** {report['duplicates']}")
        
            # Data types
            st.write("**Data Types Distribution:**")
            render_dataframe(report['data_types'].reset_index(), width="stretch")
        
            # Categorical information
            if not report['categorical_info'].empty:
                st.write("**Categorical Variables:**")
                render_dataframe(report['categorical_info'], width="stretch")
        
            # Numeric information
            if not report['numeric_info'].empty:
                st.write("**Numeric Variables:**")
                render_dataframe(report['numeric_info'], width="stretch")

    # Export statistical results
    st.header("💾 Export Statistical Results")

    if st.button("Generate Statistical Report", type="primary"):
        report_data = {}
    
        # Collect all analysis results
        for key in st.session_state.keys():
            if any(x in key for x in ['_result', '_stats', '_report', 'corr_matrix']):
                try:
                    value = st.session_state[key]
                    if isinstance(value, pd.DataFrame):
                        report_data[key] = value
                    elif isinstance(value, dict):
                        # Convert dict to DataFrame if possible
                        try:
                            report_data[key] = pd.DataFrame([value])
                        except:
                            report_data[key] = str(value)
                except:
                    pass
    
        if report_data:
            # Create Excel file with multiple sheets
            import io
            output = io.BytesIO()
            with pd.ExcelWriter(output, engine='openpyxl') as writer:
                for sheet_name, data in report_data.items():
                    if isinstance(data, pd.DataFrame):
                        sheet_name_clean = sheet_name.replace('_', ' ').title()[:31]  # Excel sheet name limit
                        data.to_excel(writer, sheet_name=sheet_name_clean, index=False)
        
            excel_data = output.getvalue()
        
            st.download_button(
                label="Download Statistical Report (Excel)",
                data=excel_data,
                file_name="statistical_analysis_report.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            )
        
            st.success("✅ Statistical report generated!")
        else:
            st.info("No statistical results to export. Perform some analyses first!")

