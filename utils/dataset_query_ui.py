"""Interactive dataset query section for the import workspace."""

import hashlib

import pandas as pd
import streamlit as st

from utils.data_status_ui import render_current_data_status
from utils.dataset_registry import ensure_dataset_registry, register_dataset
from utils.navigation import mark_workflow_step_complete, render_section_description


def _prefill_text_filter(text_key, detected_key):
    selected = st.session_state.get(detected_key)
    if selected and selected != "Choose a detected entry…":
        st.session_state[text_key] = selected


def render_dataset_query():
    """Filter one saved dataset or the whole library and optionally save a result."""
    st.header("Query a dataset")
    render_section_description("Query one dataset or search the full library. Save the filtered result as another named dataset to preserve this step's output.")
    library = ensure_dataset_registry()
    dataset_names = list(library)
    if not dataset_names:
        st.info("No datasets are available yet. Import or map data above, or add M3G references in Step 2.")
        return

    scope_options = dataset_names + ["All datasets"]
    default_scope = st.session_state.get("dataset_query_scope", dataset_names[0])
    if default_scope not in scope_options:
        default_scope = dataset_names[0]
    if st.session_state.get("dataset_query_scope") not in scope_options:
        st.session_state.dataset_query_scope = default_scope
    scope = st.selectbox(
        "Dataset to query",
        scope_options,
        index=scope_options.index(default_scope),
        key="dataset_query_scope",
        help="Choose one dataset, or All datasets to query across the full dataset library.",
    )

    if scope == "All datasets":
        frames = []
        query_dataset_names = dataset_names
        query_metadata_columns = {
            column
            for name in dataset_names
            for column in library[name].get("metadata_columns", [])
        }
        for name in dataset_names:
            frame = library[name]["data"].copy()
            frame["Dataset_Name"] = name
            frames.append(frame)
        source_df = pd.concat(frames, ignore_index=True, sort=False)
    else:
        query_dataset_names = [scope]
        query_metadata_columns = set(library[scope].get("metadata_columns", []))
        source_df = library[scope]["data"].copy()
        source_df["Dataset_Name"] = scope

    st.write(f"**Query source:** {scope} · {len(source_df):,} rows · {len(source_df.columns):,} fields")
    render_section_description("Add one rule per field. Each rule narrows the previous result by default (AND); choose OR to keep rows matching any rule.")

    if "query_filter_rules" not in st.session_state:
        st.session_state.query_filter_rules = [1]
        st.session_state.query_filter_next_id = 2
    if "query_filter_match" not in st.session_state:
        st.session_state.query_filter_match = "All filters (AND)"

    columns = list(source_df.columns)
    default_column = next(
        (column for column in columns if not pd.api.types.is_numeric_dtype(source_df[column]) and source_df[column].nunique(dropna=True) <= 100),
        columns[0] if columns else None,
    )

    action_col, match_col, reset_col = st.columns([1, 2, 1])
    with action_col:
        if st.button("＋ Add filter", key="query_add_filter"):
            st.session_state.query_filter_rules.append(st.session_state.query_filter_next_id)
            st.session_state.query_filter_next_id += 1
            st.rerun()
    with match_col:
        match_mode = st.selectbox(
            "Combine filters", ["All filters (AND)", "Any filter (OR)"], key="query_filter_match",
            help="AND narrows rows step by step. OR keeps rows matching at least one rule.",
        )
    with reset_col:
        if st.button("Reset filters", key="query_clear_all"):
            st.session_state.query_filter_rules = []
            st.session_state.pop("analysis_data", None)
            st.session_state.pop("processed_data", None)
            st.session_state.query_dataset_names = []
            st.session_state.pop("_query_result_cache", None)
            st.session_state.pop("_query_scope_cache", None)
            st.rerun()

    rule_masks = []
    progressive_df = source_df
    active_rules = list(st.session_state.query_filter_rules)
    for position, rule_id in enumerate(active_rules, start=1):
        column_key = f"query_filter_column_{rule_id}"
        if st.session_state.get(column_key) not in columns:
            st.session_state.pop(column_key, None)
        if column_key not in st.session_state and default_column is not None:
            st.session_state[column_key] = default_column
        with st.container(border=True):
            col_rule, col_field, col_remove = st.columns([0.45, 3, 0.7])
            col_rule.markdown(f"**Filter {position}**")
            with col_field:
                column = st.selectbox("Column", columns, key=column_key)
            with col_remove:
                if st.button("Remove", key=f"query_remove_filter_{rule_id}"):
                    st.session_state.query_filter_rules.remove(rule_id)
                    st.rerun()

            series = source_df[column]
            operator_key = f"query_filter_operator_{rule_id}_{column}"
            if pd.api.types.is_numeric_dtype(series):
                operators = ["between", "greater than or equal", "less than or equal", "equals", "is missing", "is not missing"]
                operator = st.selectbox("Rule", operators, key=operator_key)
                numeric_values = pd.to_numeric(series, errors="coerce").dropna()
                if operator == "is missing":
                    mask = series.isna()
                elif operator == "is not missing":
                    mask = series.notna()
                elif numeric_values.empty:
                    st.warning(f"{column} has no numeric values to filter.")
                    mask = pd.Series(False, index=source_df.index)
                elif operator == "between":
                    lower, upper = float(numeric_values.min()), float(numeric_values.max())
                    if lower < upper:
                        low, high = st.slider(f"{column} range", lower, upper, (lower, upper), key=f"query_filter_range_{rule_id}_{column}")
                    else:
                        low = high = lower
                        st.caption(f"All non-missing values are {lower:g}.")
                    mask = pd.to_numeric(series, errors="coerce").between(low, high)
                else:
                    value = st.number_input(
                        f"{column} value", value=float(numeric_values.median()),
                        key=f"query_filter_value_{rule_id}_{column}_{operator}",
                    )
                    values = pd.to_numeric(series, errors="coerce")
                    if operator == "greater than or equal":
                        mask = values >= value
                    elif operator == "less than or equal":
                        mask = values <= value
                    else:
                        mask = values == value
            else:
                options = series.dropna().unique().tolist()
                operators = ["is any of", "is not any of", "contains text", "equals", "is missing", "is not missing"] if len(options) <= 500 else ["contains text", "equals", "is missing", "is not missing"]
                operator = st.selectbox("Rule", operators, key=operator_key)
                if operator == "is missing":
                    mask = series.isna()
                elif operator == "is not missing":
                    mask = series.notna()
                elif operator == "contains text":
                    text_key = f"query_filter_text_{rule_id}_{column}"
                    if len(options) <= 200:
                        detected_key = f"query_filter_detected_{rule_id}_{column}"
                        detected_values = list(dict.fromkeys(str(value) for value in options))
                        suggestion_col, text_col = st.columns([1, 1])
                        with suggestion_col:
                            st.selectbox(
                                "Detected values · select to prefill",
                                ["Choose a detected value…", *detected_values],
                                key=detected_key,
                                on_change=_prefill_text_filter,
                                args=(text_key, detected_key),
                                help="Select a value detected in this column. It will be copied into the text field, where you can edit it.",
                            )
                        with text_col:
                            text_value = st.text_input("Text contains", key=text_key)
                    else:
                        st.caption(f"This column has {len(options):,} unique values, so the suggestion list is hidden. Enter text to search.")
                        text_value = st.text_input("Text contains", key=text_key)
                    mask = series.astype("string").str.contains(text_value, case=False, na=False)
                elif operator in {"is any of", "is not any of"}:
                    values = st.multiselect(f"{column} values", options, default=options, key=f"query_filter_values_{rule_id}_{column}")
                    mask = series.isin(values)
                    if operator == "is not any of":
                        mask = ~mask
                elif options:
                    if len(options) <= 500:
                        value = st.selectbox(f"{column} equals", options, key=f"query_filter_equals_{rule_id}_{column}")
                        mask = series.eq(value)
                    else:
                        value = st.text_input(f"Exact {column} value", key=f"query_filter_equals_{rule_id}_{column}")
                        mask = series.astype("string").eq(value)
                else:
                    mask = pd.Series(False, index=source_df.index)

            mask = mask.fillna(False).astype(bool)
            rule_masks.append(mask)
            if match_mode == "All filters (AND)":
                progressive_df = progressive_df.loc[progressive_df.index.intersection(mask[mask].index)]
                st.caption(f"Rows after this step: {len(progressive_df):,}")

    if not rule_masks:
        filtered_df = source_df.copy()
    elif match_mode == "All filters (AND)":
        combined_mask = rule_masks[0].copy()
        for mask in rule_masks[1:]:
            combined_mask &= mask
        filtered_df = source_df.loc[combined_mask]
    else:
        combined_mask = rule_masks[0].copy()
        for mask in rule_masks[1:]:
            combined_mask |= mask
        filtered_df = source_df.loc[combined_mask]

    previous_result = st.session_state.get("_query_result_cache")
    same_query = (
        isinstance(previous_result, pd.DataFrame)
        and previous_result.equals(filtered_df)
        and st.session_state.get("_query_scope_cache") == scope
    )
    if same_query and st.session_state.get("processed_data") is not None:
        # Returning to the query section without changing filters should not discard
        # the result already produced by the processing workspace.
        st.session_state.analysis_data = None
    else:
        if not same_query:
            st.session_state.processed_data = None
        st.session_state.analysis_data = filtered_df.copy()
    st.session_state.query_dataset_names = query_dataset_names
    st.session_state._query_result_cache = filtered_df.copy()
    st.session_state._query_scope_cache = scope
    st.success(f"Query result: {len(filtered_df):,} of {len(source_df):,} rows")
    render_current_data_status(filtered_df)
    with st.expander("Preview matching rows", expanded=True):
        st.dataframe(filtered_df.head(30), use_container_width=True, hide_index=True)

    query_name_key = f"query_result_name_{hashlib.sha1(scope.encode('utf-8')).hexdigest()[:10]}"
    st.markdown("**Save query result**")
    query_name = st.text_input("Name this query subdataset", value=f"{scope} — query result", key=query_name_key)
    download_col, save_col = st.columns(2)
    with download_col:
        st.download_button(
            "Download query result",
            filtered_df.to_csv(index=False).encode("utf-8"),
            "dataset_query.csv",
            "text/csv",
            key="download_dataset_query",
            use_container_width=True,
        )
    with save_col:
        if st.button(
            "Save query result as a dataset", type="primary",
            key="save_query_result_dataset", use_container_width=True,
            disabled=not query_name.strip(),
        ):
            saved_name = register_dataset(
                filtered_df.copy(),
                query_name,
                f"Query result from {scope}",
                metadata_columns=list(query_metadata_columns | {"Dataset_Name"}),
            )
            mark_workflow_step_complete(6)
            st.success(f"Saved **{saved_name}** with {len(filtered_df):,} rows. It is now available in the shared dataset library.")
