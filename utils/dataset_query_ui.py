"""Interactive dataset query section for the import workspace."""

import hashlib

import pandas as pd
import streamlit as st
from utils.plot_formatting import render_dataframe

from utils.data_status_ui import render_current_data_status
from utils.dataset_registry import dataset_display_name, ensure_dataset_registry, register_dataset
from utils.dataset_library_ui import export_dataset_bytes
from utils.navigation import render_section_description
from utils.name_prompt import render_name_prompt, request_name_prompt


def _prefill_text_filter(text_key, detected_key):
    selected = st.session_state.get(detected_key)
    if selected and selected != "Choose a detected entry…":
        st.session_state[text_key] = selected


def _query_filter_choice(rule_id, column):
    """Return a compact, readable description of one active filter choice."""
    if column is None:
        return None
    operator = st.session_state.get(f"query_filter_operator_{rule_id}_{column}")
    if not operator:
        return str(column)

    value = None
    if operator == "between":
        value = st.session_state.get(f"query_filter_range_{rule_id}_{column}")
        if value:
            value = f"{value[0]:g}–{value[1]:g}"
    elif operator in {"greater than or equal", "less than or equal", "equals"}:
        value = st.session_state.get(f"query_filter_value_{rule_id}_{column}_{operator}")
        if value is None:
            value = st.session_state.get(f"query_filter_equals_{rule_id}_{column}")
    elif operator in {"is any of", "is not any of"}:
        selected = st.session_state.get(f"query_filter_values_{rule_id}_{column}", [])
        if selected:
            value = ", ".join(str(item) for item in selected[:2])
            if len(selected) > 2:
                value += f" +{len(selected) - 2}"
    elif operator == "contains text":
        value = st.session_state.get(f"query_filter_text_{rule_id}_{column}")

    if value not in (None, ""):
        return f"{column} {operator} {value}"
    return f"{column} {operator}"


def render_dataset_query():
    """Filter one saved dataset or the whole library and optionally save a result."""
    st.header("Query a dataset")
    render_section_description("Query one dataset or search the full library. Save the filtered result as another named dataset to preserve this step's output.")
    library = ensure_dataset_registry()
    dataset_names = list(library)
    if not dataset_names:
        st.info("No datasets are available yet. Import a file, search an online source, or map an existing dataset first.")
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
        format_func=lambda name: dataset_display_name(name, library) if name in library else name,
    )

    if scope == "All datasets":
        frames = []
        query_dataset_names = dataset_names
        query_metadata_columns = {
            column
            for name in dataset_names
            for column in library[name].get("metadata_columns", [])
        }
        query_metadata_columns.add("Dataset_Name")
        for name in dataset_names:
            frame = library[name]["data"].copy().reset_index(drop=True)
            frame["Dataset_Name"] = name
            frames.append(frame)
        source_df = pd.concat(frames, ignore_index=True, sort=False)
    else:
        query_dataset_names = [scope]
        query_metadata_columns = set(library[scope].get("metadata_columns", []))
        query_metadata_columns.add("Dataset_Name")
        source_df = library[scope]["data"].copy().reset_index(drop=True)
        source_df["Dataset_Name"] = scope

    st.write(f"**Query source:** {scope} · {len(source_df):,} rows · {len(source_df.columns):,} fields")
    render_section_description("Add one rule per field. Each rule narrows the previous result by default (AND); choose OR to keep rows matching any rule.")

    if "query_filter_rules" not in st.session_state:
        st.session_state.query_filter_rules = [1]
        st.session_state.query_filter_next_id = 2
    if "query_filter_match" not in st.session_state:
        st.session_state.query_filter_match = "All filters (AND)"

    columns = list(source_df.columns)
    metadata_columns = [column for column in columns if column in query_metadata_columns]
    data_columns = [column for column in columns if column not in query_metadata_columns]
    st.markdown(
        """<style>
        .st-key-query_add_metadata_filter button { background:#dcebfa !important; color:#23384d !important; border-color:#a9c7e2 !important; }
        .st-key-query_add_metadata_filter button:hover { background:#c9def1 !important; border-color:#85afd5 !important; }
        .st-key-query_add_data_filter button { background:#e2f0d9 !important; color:#31432a !important; border-color:#b4cda7 !important; }
        .st-key-query_add_data_filter button:hover { background:#d1e5c4 !important; border-color:#98bc84 !important; }
        </style>""",
        unsafe_allow_html=True,
    )

    def default_for(candidates):
        return next(
            (column for column in candidates if not pd.api.types.is_numeric_dtype(source_df[column]) and source_df[column].nunique(dropna=True) <= 100),
            candidates[0] if candidates else None,
        )

    _, reset_col = st.columns([5, 1])
    with reset_col:
        if st.button("↺ Reset filters", key="query_clear_all", type="secondary", width="stretch"):
            st.session_state.query_filter_rules = []
            st.session_state.pop("analysis_data", None)
            st.session_state.pop("processed_data", None)
            st.session_state.query_dataset_names = []
            st.session_state.pop("_query_result_cache", None)
            st.session_state.pop("_query_scope_cache", None)
            st.rerun()

    add_filters_col, match_col = st.columns([2.4, 2])
    with add_filters_col:
        st.caption("Add filter")
        with st.container(horizontal=True, gap="small"):
            add_metadata_filter = st.button("＋ Metadata", key="query_add_metadata_filter", type="secondary", help="Add a metadata filter")
            add_data_filter = st.button("＋ Data", key="query_add_data_filter", type="secondary", help="Add a data filter")
    if add_metadata_filter:
        st.session_state.query_filter_rules.append(st.session_state.query_filter_next_id)
        st.session_state[f"query_filter_kind_{st.session_state.query_filter_next_id}"] = "metadata"
        st.session_state.query_filter_next_id += 1
        st.rerun()
    if add_data_filter:
        st.session_state.query_filter_rules.append(st.session_state.query_filter_next_id)
        st.session_state[f"query_filter_kind_{st.session_state.query_filter_next_id}"] = "data"
        st.session_state.query_filter_next_id += 1
        st.rerun()
    with match_col:
        match_mode = st.selectbox(
            "Combine filters", ["All filters (AND)", "Any filter (OR)"], key="query_filter_match",
            help="AND narrows rows step by step. OR keeps rows matching at least one rule.",
        )
    rule_masks = []
    progressive_df = source_df
    active_rules = list(st.session_state.query_filter_rules)
    for position, rule_id in enumerate(active_rules, start=1):
        kind_key = f"query_filter_kind_{rule_id}"
        if st.session_state.get(kind_key) not in {"metadata", "data"}:
            st.session_state[kind_key] = "metadata"
        kind = st.session_state[kind_key]
        available_columns = metadata_columns if kind == "metadata" else data_columns
        card_background, card_border = (
            ("#dcebfa", "#a9c7e2") if kind == "metadata" else ("#e2f0d9", "#b4cda7")
        )
        st.markdown(
            f"<style>.st-key-query_filter_card_{rule_id} {{ background:{card_background}; border-color:{card_border}; border-radius:.7rem; }}</style>",
            unsafe_allow_html=True,
        )
        column_key = f"query_filter_column_{rule_id}"
        if st.session_state.get(column_key) not in available_columns:
            st.session_state.pop(column_key, None)
        if column_key not in st.session_state:
            default_column = default_for(available_columns)
            if default_column is not None:
                st.session_state[column_key] = default_column
        with st.container(border=True, key=f"query_filter_card_{rule_id}"):
            col_rule, col_field, col_switch, col_remove = st.columns([0.45, 2.4, 1.1, 0.7])
            col_rule.markdown(f"**Filter {position}**")
            with col_field:
                if available_columns:
                    column = st.selectbox("Metadata column" if kind == "metadata" else "Data column", available_columns, key=column_key)
                else:
                    column = None
                    st.caption(f"No {kind} columns are available in this query source.")
            with col_switch:
                st.caption("Filter type")
                if st.button("Use data" if kind == "metadata" else "Use metadata", key=f"query_filter_switch_{rule_id}"):
                    st.session_state[kind_key] = "data" if kind == "metadata" else "metadata"
                    st.session_state.pop(column_key, None)
                    st.rerun()
            with col_remove:
                if st.button("Remove", key=f"query_remove_filter_{rule_id}"):
                    st.session_state.query_filter_rules.remove(rule_id)
                    st.rerun()

            if column is None:
                continue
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
        render_dataframe(filtered_df.head(30), width="stretch", hide_index=True)

    query_name_key = f"query_result_name_{hashlib.sha1(scope.encode('utf-8')).hexdigest()[:10]}"
    filter_choices = [
        choice
        for rule_id in active_rules
        if (choice := _query_filter_choice(
            rule_id,
            st.session_state.get(f"query_filter_column_{rule_id}"),
        ))
    ]
    filter_description = "; ".join(filter_choices) if filter_choices else "all rows"
    default_query_name = f"{scope} — {filter_description}"
    if len(default_query_name) > 100:
        default_query_name = default_query_name[:97].rstrip(" ,;—") + "…"
    name_default_signature = hashlib.sha1(default_query_name.encode("utf-8")).hexdigest()
    if st.session_state.get(f"{query_name_key}_default_signature") != name_default_signature:
        st.session_state[query_name_key] = default_query_name
        st.session_state[f"{query_name_key}_default_signature"] = name_default_signature
    query_action_token = hashlib.sha1(
        (scope + filtered_df.to_csv(index=False)).encode("utf-8")
    ).hexdigest()[:10]
    st.markdown("**Actions**")
    delete_col, duplicate_col, save_col = st.columns(3)
    with delete_col:
        with st.container(border=True):
            st.markdown("**❌ Delete matching rows**")
            if scope == "All datasets":
                st.caption("Choose one dataset above to delete rows from it.")
            elif not active_rules:
                st.caption("Add at least one filter to select rows for deletion.")
            elif len(filtered_df) == len(source_df):
                st.caption("Narrow the filters so they select fewer than all source rows.")
            else:
                st.caption(f"Remove the {len(filtered_df):,} matching row(s) from **{scope}**.")
                confirm_delete = st.checkbox(
                    "I understand this changes the source dataset",
                    key=f"query_confirm_delete_{query_action_token}",
                    disabled=filtered_df.empty,
                )
                if st.button(
                    "❌ Delete matching rows", key=f"query_delete_rows_{query_action_token}",
                    type="secondary", width="stretch",
                    disabled=(scope == "All datasets" or not active_rules or filtered_df.empty
                              or len(filtered_df) == len(source_df) or not confirm_delete),
                ):
                    original = library[scope]["data"].copy().reset_index(drop=True)
                    remaining = original.drop(index=filtered_df.index).reset_index(drop=True)
                    library[scope]["data"] = remaining
                    st.session_state.pop("analysis_data", None)
                    st.session_state.pop("processed_data", None)
                    st.session_state.pop("_query_result_cache", None)
                    st.session_state.pop("_query_scope_cache", None)
                    st.success(f"Deleted {len(filtered_df):,} matching row(s) from **{scope}**.")
                    st.rerun()
    with duplicate_col:
        with st.container(border=True):
            st.markdown("**Duplicate source dataset**")
            if scope == "All datasets":
                st.caption("Choose one dataset above to duplicate it.")
            else:
                st.caption("Create a full copy of the selected source dataset.")
                duplicate_clicked = st.button(
                    "Duplicate dataset", key=f"query_duplicate_{query_name_key}",
                    type="secondary", width="stretch",
                    disabled=scope == "All datasets",
                )
                duplicate_prompt = f"query_duplicate_{query_name_key}"
                if duplicate_clicked:
                    request_name_prompt(duplicate_prompt, f"{scope} (copy)")
                def save_duplicate(name):
                    saved_name = register_dataset(
                        library[scope]["data"].copy(), name,
                        f"Duplicate of {scope}",
                        metadata_columns=list(library[scope].get("metadata_columns", [])),
                    )
                    return f"Created **{saved_name}** as a copy of **{scope}**."
                notice = render_name_prompt(duplicate_prompt, title="Duplicate dataset", label="Copy name", default_name=f"{scope} (copy)", on_submit=save_duplicate)
                if notice:
                    st.success(notice)
    with save_col:
        with st.container(border=True):
            st.markdown("**Save matching rows as new**")
            st.caption("Keep this filtered subset as a separate dataset.")
            query_clicked = st.button(
                "Save as new dataset", type="primary",
                key=f"save_query_result_dataset_{query_name_key}", width="stretch",
            )
            query_prompt = f"query_result_{query_name_key}"
            if query_clicked:
                request_name_prompt(query_prompt, default_query_name)
            def save_query_result(name):
                saved_name = register_dataset(
                    filtered_df.copy(), name,
                    f"Query result from {scope}",
                    metadata_columns=list(query_metadata_columns | {"Dataset_Name"}),
                )
                return f"Saved **{saved_name}** with {len(filtered_df):,} rows. It is now available in the shared dataset library."
            notice = render_name_prompt(query_prompt, title="Save query result", label="Dataset name", default_name=default_query_name, on_submit=save_query_result)
            if notice:
                st.success(notice)
            with st.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center", gap="small"):
                export_format = st.selectbox(
                    "Export format", ["CSV", "Excel"],
                    key=f"query_export_format_{query_name_key}", label_visibility="collapsed", width=110,
                )
                export_data, export_ext, export_mime = export_dataset_bytes(filtered_df, export_format)
                st.download_button(
                    "Export", export_data,
                    f"query_result.{export_ext}", export_mime,
                    key=f"download_dataset_query_{query_name_key}",
                    width=110,
                )
