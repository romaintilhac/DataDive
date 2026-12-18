"""Portable, settings-only plot recipe files."""

from __future__ import annotations

import json
import math


RECIPE_FORMAT = "datadive.plot-recipe"
RECIPE_VERSION = 1

_EXACT_KEYS = {
    "visualization_plot_mode",
    "explore_color_by",
    "explore_style_by",
    "explore_color_palette",
    "visualization_source_datasets",
}
_KEY_PREFIXES = (
    "appearance_color_",
    "appearance_symbol_",
    "scatter_",
    "ternary_",
    "ree_",
    "multi_",
    "standard_ree_",
    "tas_",
    "afm_",
    "epsilon_",
    "custom_",
    "eps_",
    "pyro_",
    "plot_style_",
    "source_",
)


def _is_recipe_key(key: str) -> bool:
    return key in _EXACT_KEYS or key.startswith(_KEY_PREFIXES)


def _json_value(value):
    if isinstance(value, float) and not math.isfinite(value):
        return _UNSUPPORTED
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, (list, tuple)):
        converted = [_json_value(item) for item in value]
        return converted if all(item is not _UNSUPPORTED for item in converted) else _UNSUPPORTED
    return _UNSUPPORTED


_UNSUPPORTED = object()


def build_plot_recipe(
    session_state,
    *,
    dataset_name: str,
    source_mode: str,
    row_count: int,
    columns: list[str],
    numeric_columns: list[str],
    encoding_fields: list[str],
    comparison_datasets: list[str],
    query_datasets: list[str],
) -> bytes:
    """Serialize whitelisted plot controls and the dataset context as JSON."""
    settings = {}
    for key in session_state.keys():
        if not isinstance(key, str) or not _is_recipe_key(key):
            continue
        value = _json_value(session_state.get(key))
        if value is not _UNSUPPORTED:
            settings[key] = value

    recipe = {
        "format": RECIPE_FORMAT,
        "version": RECIPE_VERSION,
        "dataset": dataset_name,
        "source_mode": source_mode,
        "row_count": int(row_count),
        "columns": [str(column) for column in columns],
        "numeric_columns": [str(column) for column in numeric_columns],
        "encoding_fields": [str(column) for column in encoding_fields],
        "comparison_datasets": list(comparison_datasets),
        "query_datasets": list(query_datasets),
        "settings": settings,
    }
    return json.dumps(recipe, ensure_ascii=False, indent=2).encode("utf-8")


def read_plot_recipe(recipe_bytes: bytes) -> dict:
    """Parse a recipe while refusing unsupported keys and malformed settings."""
    try:
        recipe = json.loads(recipe_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("This file is not valid UTF-8 plot recipe JSON.") from exc

    if not isinstance(recipe, dict) or recipe.get("format") != RECIPE_FORMAT:
        raise ValueError("This file is not a DataDive plot recipe.")
    if recipe.get("version") != RECIPE_VERSION:
        raise ValueError("This plot recipe uses an unsupported format version.")
    if not isinstance(recipe.get("dataset"), str) or not isinstance(recipe.get("settings"), dict):
        raise ValueError("This plot recipe is missing its dataset or settings.")
    for key, value in recipe["settings"].items():
        if not isinstance(key, str) or not _is_recipe_key(key):
            raise ValueError("This plot recipe contains an unsupported setting.")
        if _json_value(value) is _UNSUPPORTED:
            raise ValueError("This plot recipe contains an unsupported setting value.")
    if not isinstance(recipe.get("columns"), list) or not all(isinstance(item, str) for item in recipe["columns"]):
        raise ValueError("This plot recipe has an invalid column list.")
    for key in ("numeric_columns", "encoding_fields", "comparison_datasets", "query_datasets"):
        if not isinstance(recipe.get(key, []), list) or not all(isinstance(item, str) for item in recipe.get(key, [])):
            raise ValueError("This plot recipe has an invalid dataset context.")
    return recipe


def apply_plot_recipe(recipe: dict, session_state) -> int:
    """Restore only plotting controls; the active data and saved plots are untouched."""
    for key, value in recipe["settings"].items():
        session_state[key] = value
    return len(recipe["settings"])
