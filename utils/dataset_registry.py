"""Session-scoped named datasets and their analysis/comparison roles."""

from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path
import re
import zipfile
from datetime import datetime, timezone

import pandas as pd
import streamlit as st
from .deployment import is_ephemeral_hosted_mode


LIBRARY_FORMAT_VERSION = 1
PYROLITE_REFERENCE_DATASET_NAME = "Pyrolite Compositions"
PYROLITE_REFERENCE_DATASET_SOURCE = "Bundled Pyrolite reference compositions"
_LEGACY_PYROLITE_REFERENCE_DATASET_NAME = "Pyrolite Reference Compositions"


def local_dataset_library_path() -> Path:
    """Persistent per-user library snapshot used across app sessions."""
    return Path.home() / ".datadive" / "dataset_library.zip"


def serialize_dataset_library(library: dict | None = None) -> bytes:
    """Build a portable ZIP archive containing CSV datasets and metadata."""
    library = ensure_dataset_registry() if library is None else library
    output = BytesIO()
    manifest = {
        "format_version": LIBRARY_FORMAT_VERSION,
        "library_name": st.session_state.get("dataset_library_name", "My DataDive library"),
        "removed_default_datasets": st.session_state.get("removed_default_datasets", []),
        "datasets": [],
        "relational_databases": [],
    }
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for index, (name, item) in enumerate(library.items()):
            data = item.get("data")
            if not isinstance(data, pd.DataFrame):
                continue
            data_path = f"datasets/{index:04d}.csv"
            archive.writestr(data_path, data.to_csv(index=False).encode("utf-8"))
            manifest["datasets"].append({
                "name": name,
                "data_path": data_path,
                "columns": [str(column) for column in data.columns],
                "source": item.get("source", ""),
                "filename": item.get("filename", ""),
                "metadata_columns": item.get("metadata_columns", []),
                "lineage": item.get("lineage", []),
            })
        for index, (name, item) in enumerate(st.session_state.get("relational_database_library", {}).items()):
            content = item.get("content")
            if not isinstance(content, bytes):
                continue
            data_path = f"relational_databases/{index:04d}.gpkg"
            archive.writestr(data_path, content)
            manifest["relational_databases"].append({
                "name": name,
                "data_path": data_path,
                "filename": item.get("filename", f"{name}.gpkg"),
            })
        archive.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
    return output.getvalue()


def _read_dataset_library(path: Path | bytes) -> tuple[dict, str, list[str], dict]:
    """Read a saved library archive without loading executable objects."""
    datasets = {}
    source = BytesIO(path) if isinstance(path, bytes) else path
    with zipfile.ZipFile(source, "r") as archive:
        manifest = json.loads(archive.read("manifest.json").decode("utf-8"))
        if manifest.get("format_version") != LIBRARY_FORMAT_VERSION:
            raise ValueError("This library archive uses an unsupported format version.")
        for item in manifest.get("datasets", []):
            csv_bytes = archive.read(item["data_path"])
            if csv_bytes.strip():
                metadata_columns = item.get("metadata_columns", [])
                data = pd.read_csv(
                    BytesIO(csv_bytes),
                    dtype={column: "string" for column in metadata_columns if column in item.get("columns", [])},
                )
            else:
                data = pd.DataFrame(columns=item.get("columns", []))
            datasets[item["name"]] = {
                "data": data,
                "source": item.get("source", ""),
                "filename": item.get("filename", ""),
                "metadata_columns": [
                    column for column in item.get("metadata_columns", [])
                    if column in data.columns
                ],
                "lineage": item.get("lineage", []) if isinstance(item.get("lineage", []), list) else [],
            }
        relational_databases = {
            item["name"]: {
                "content": archive.read(item["data_path"]),
                "filename": item.get("filename", f"{item['name']}.gpkg"),
            }
            for item in manifest.get("relational_databases", [])
        }
    removed_defaults = manifest.get("removed_default_datasets", [])
    return (
        datasets,
        str(manifest.get("library_name") or "My DataDive library"),
        [name for name in removed_defaults if isinstance(name, str)],
        relational_databases,
    )


def load_dataset_library_archive(archive_bytes: bytes, *, merge: bool = False) -> tuple[int, str]:
    """Load a portable library into the current session, replacing or merging."""
    imported, imported_name, removed_defaults, imported_relational = _read_dataset_library(archive_bytes)
    if not imported and not imported_relational:
        raise ValueError("The selected archive contains no datasets.")

    library = ensure_dataset_registry()
    relational_library = st.session_state.setdefault("relational_database_library", {})
    if merge:
        for name, item in imported.items():
            target_name = name
            suffix = 2
            while target_name in library:
                target_name = f"{name} ({suffix})"
                suffix += 1
            library[target_name] = item
        for name, item in imported_relational.items():
            target_name = name
            suffix = 2
            while target_name in relational_library:
                target_name = f"{name} ({suffix})"
                suffix += 1
            relational_library[target_name] = item
        current_removed = st.session_state.setdefault("removed_default_datasets", [])
        st.session_state["removed_default_datasets"] = list(dict.fromkeys(current_removed + removed_defaults))
    else:
        library.clear()
        library.update(imported)
        relational_library.clear()
        relational_library.update(imported_relational)
        st.session_state["removed_default_datasets"] = removed_defaults
        st.session_state["_pending_dataset_library_name"] = imported_name

    st.session_state["comparison_dataset_names"] = []
    st.session_state.pop("processed_data", None)
    st.session_state.pop("analysis_data", None)
    st.session_state.pop("_query_result_cache", None)
    st.session_state.pop("_query_scope_cache", None)
    st.session_state["query_dataset_names"] = []
    if library:
        activate_main_dataset(next(iter(library)))
    else:
        st.session_state["main_dataset_name"] = None
        st.session_state["main_data"] = None
    return len(imported) + len(imported_relational), imported_name


def add_relational_database(name: str, content: bytes, filename: str = "") -> str:
    """Store a portable relational GeoPackage as a library item."""
    library = st.session_state.setdefault("relational_database_library", {})
    base = re.sub(r"\s+", " ", (name or "Relational database").strip()) or "Relational database"
    actual = base
    suffix = 2
    while actual in library:
        actual = f"{base} ({suffix})"
        suffix += 1
    library[actual] = {"content": bytes(content), "filename": filename or f"{actual}.gpkg"}
    return actual


def _shipped_pyrolite_dataset() -> tuple[pd.DataFrame, list[str]]:
    """Load DataDive's snapshot of the reference compositions bundled by Pyrolite."""
    path = Path(__file__).resolve().parent / "data" / "pyrolite_reference_compositions.csv"
    data = pd.read_csv(path)
    metadata = ["Composition", "Reference", "Reservoir", "Source", "Units", "Citation", "DOI"]
    return data, [column for column in metadata if column in data.columns]


def save_dataset_library_locally() -> Path:
    """Persist the current library to the default local archive path."""
    if is_ephemeral_hosted_mode():
        raise RuntimeError("Hosted sessions can download a backup but cannot save to shared server storage.")
    path = local_dataset_library_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(".zip.tmp")
    temporary_path.write_bytes(serialize_dataset_library())
    temporary_path.replace(path)
    return path


def reset_dataset_library_locally() -> None:
    """Clear the session library and remove its persistent local snapshot."""
    path = local_dataset_library_path()
    if not is_ephemeral_hosted_mode() and path.exists():
        path.unlink()
    st.session_state["dataset_library"] = {}
    st.session_state["relational_database_library"] = {}
    for key in (
        "main_dataset_name", "main_data", "processed_data", "analysis_data",
        "dataset_query_scope", "query_dataset_names", "_query_result_cache",
        "_query_scope_cache",
    ):
        st.session_state.pop(key, None)
    st.session_state["comparison_dataset_names"] = []
    st.session_state["_pending_dataset_library_name"] = "My DataDive library"
    st.session_state["removed_default_datasets"] = []
    st.session_state["_dataset_library_autoload_attempted"] = True
    st.session_state["_pyrolite_reference_seed_attempted"] = False


def _infer_metadata_columns(data: pd.DataFrame) -> list[str]:
    """Use text fields and the conventional sample identifier as raw metadata."""
    sample_identifiers = {
        "sample", "samplename", "sampleid", "samplenum", "samplenumber",
        "specimen", "specimenid", "igsn",
    }
    return [
        column for column in data.columns
        if not pd.api.types.is_numeric_dtype(data[column])
        or "".join(character for character in str(column).casefold() if character.isalnum()) in sample_identifiers
    ]


def ensure_unique_column_names(data: pd.DataFrame) -> pd.DataFrame:
    """Return a dataframe whose column labels are unique after string conversion."""
    used = set()
    occurrences = {}
    names = []
    changed = False
    for column in data.columns:
        base = str(column)
        count = occurrences.get(base, 0) + 1
        candidate = base if count == 1 else f"{base}.{count}"
        while candidate in used:
            count += 1
            candidate = f"{base}.{count}"
        occurrences[base] = count
        used.add(candidate)
        names.append(candidate)
        changed = changed or candidate != column
    if not changed:
        return data
    result = data.copy()
    result.columns = names
    return result


def ensure_dataset_registry() -> dict:
    """Initialize the library and migrate a pre-existing active dataset once."""
    library = st.session_state.setdefault("dataset_library", {})
    st.session_state.setdefault("removed_default_datasets", [])
    if not st.session_state.get("_dataset_library_autoload_attempted"):
        st.session_state["_dataset_library_autoload_attempted"] = True
        saved_path = local_dataset_library_path()
        if not is_ephemeral_hosted_mode() and not library and saved_path.is_file():
            try:
                saved_library, saved_name, removed_defaults, saved_relational = _read_dataset_library(saved_path)
                library.update(saved_library)
                st.session_state["dataset_library_name"] = saved_name
                st.session_state["removed_default_datasets"] = removed_defaults
                st.session_state.setdefault("relational_database_library", {}).update(saved_relational)
            except Exception as exc:
                st.session_state["dataset_library_load_error"] = str(exc)
    st.session_state.setdefault("dataset_library_name", "My DataDive library")
    if not library and isinstance(st.session_state.get("main_data"), pd.DataFrame):
        legacy = st.session_state.main_data
        library["Imported dataset"] = {
            "data": legacy.copy(), "source": "Previously loaded dataset", "filename": "",
            "metadata_columns": _infer_metadata_columns(legacy),
        }
        st.session_state.setdefault("main_dataset_name", "Imported dataset")
    for item in library.values():
        data = item.get("data") if isinstance(item, dict) else None
        if isinstance(data, pd.DataFrame):
            data = ensure_unique_column_names(data)
            item["data"] = data
            metadata = item.get("metadata_columns")
            if not isinstance(metadata, list):
                item["metadata_columns"] = _infer_metadata_columns(data)
            else:
                item["metadata_columns"] = [column for column in metadata if column in data.columns]

    # Keep libraries created before the Pyrolite dataset rename intact and
    # avoid seeding a second copy under the new display name.
    legacy_pyrolite = library.get(_LEGACY_PYROLITE_REFERENCE_DATASET_NAME)
    if isinstance(legacy_pyrolite, dict) and legacy_pyrolite.get("source") == PYROLITE_REFERENCE_DATASET_SOURCE:
        if PYROLITE_REFERENCE_DATASET_NAME not in library:
            library[PYROLITE_REFERENCE_DATASET_NAME] = legacy_pyrolite
        library.pop(_LEGACY_PYROLITE_REFERENCE_DATASET_NAME, None)
        for key in ("main_dataset_name", "main_dataset_selector", "edit_workspace_dataset", "dataset_query_scope"):
            if st.session_state.get(key) == _LEGACY_PYROLITE_REFERENCE_DATASET_NAME:
                st.session_state[key] = PYROLITE_REFERENCE_DATASET_NAME
        st.session_state["comparison_dataset_names"] = [
            PYROLITE_REFERENCE_DATASET_NAME if name == _LEGACY_PYROLITE_REFERENCE_DATASET_NAME else name
            for name in st.session_state.get("comparison_dataset_names", [])
        ]
    st.session_state["removed_default_datasets"] = [
        PYROLITE_REFERENCE_DATASET_NAME if name == _LEGACY_PYROLITE_REFERENCE_DATASET_NAME else name
        for name in st.session_state.get("removed_default_datasets", [])
    ]

    if not st.session_state.get("_pyrolite_reference_seed_attempted"):
        st.session_state["_pyrolite_reference_seed_attempted"] = True
        removed_defaults = st.session_state.get("removed_default_datasets", [])
        if (
            PYROLITE_REFERENCE_DATASET_NAME not in library
            and PYROLITE_REFERENCE_DATASET_NAME not in removed_defaults
        ):
            try:
                data, metadata = _shipped_pyrolite_dataset()
                library[PYROLITE_REFERENCE_DATASET_NAME] = {
                    "data": data,
                    "source": PYROLITE_REFERENCE_DATASET_SOURCE,
                    "filename": "",
                    "metadata_columns": metadata,
                }
            except Exception as exc:
                st.session_state["pyrolite_reference_load_error"] = str(exc)
    main_name = st.session_state.get("main_dataset_name")
    preferred_default = (
        PYROLITE_REFERENCE_DATASET_NAME
        if PYROLITE_REFERENCE_DATASET_NAME in library
        else next(iter(library), None)
    )
    if main_name not in library and preferred_default is not None:
        main_name = preferred_default
        st.session_state["main_dataset_name"] = main_name
        st.session_state["main_data"] = library[main_name]["data"].copy()
        st.session_state["main_dataset_selector"] = main_name
        if st.session_state.get("dataset_query_scope") not in library:
            st.session_state["dataset_query_scope"] = main_name
        st.session_state.pop("processed_data", None)
        st.session_state.pop("analysis_data", None)
        st.session_state.pop("_query_result_cache", None)
        st.session_state.pop("_query_scope_cache", None)
    active_name = st.session_state.get("main_dataset_name")
    active_data = st.session_state.get("main_data")
    if active_name in library and isinstance(active_data, pd.DataFrame) and not is_default_dataset(library[active_name]):
        # Processing can update the active frame; keep its catalog entry in sync
        # when the user returns to the upload/database workspace.
        active_data = ensure_unique_column_names(active_data)
        st.session_state.main_data = active_data
        library[active_name]["data"] = active_data.copy()
    if "comparison_dataset_names" not in st.session_state:
        st.session_state.comparison_dataset_names = []
    else:
        st.session_state.comparison_dataset_names = [
            name for name in st.session_state.comparison_dataset_names if name in library
        ]
    return library


def include_builtin_pyrolite_reference_dataset() -> None:
    """Explicitly add the bundled Pyrolite reference table to a new project."""
    st.session_state["_pyrolite_reference_seed_attempted"] = True
    library = ensure_dataset_registry()
    if PYROLITE_REFERENCE_DATASET_NAME not in library:
        data, metadata = _shipped_pyrolite_dataset()
        library[PYROLITE_REFERENCE_DATASET_NAME] = {
            "data": data,
            "source": PYROLITE_REFERENCE_DATASET_SOURCE,
            "filename": "",
            "metadata_columns": metadata,
        }
    removed_defaults = st.session_state.setdefault("removed_default_datasets", [])
    st.session_state["removed_default_datasets"] = [
        name for name in removed_defaults if name != PYROLITE_REFERENCE_DATASET_NAME
    ]
    activate_main_dataset(PYROLITE_REFERENCE_DATASET_NAME)


def is_default_dataset(item: dict | None) -> bool:
    """Whether an entry is a bundled reference dataset that must stay read-only."""
    return isinstance(item, dict) and item.get("source") in {
        PYROLITE_REFERENCE_DATASET_SOURCE,
    }


def dataset_display_name(name: str, library: dict | None = None) -> str:
    """Return a user-facing dataset label, marking bundled defaults as read-only."""
    library = ensure_dataset_registry() if library is None else library
    return f"{name} (read only)" if is_default_dataset(library.get(name)) else name


def register_dataset(
    data: pd.DataFrame,
    name: str,
    filename: str = "",
    metadata_columns: list[str] | None = None,
) -> str:
    """Save a copy under a unique, readable name and return the actual name."""
    library = ensure_dataset_registry()
    base = re.sub(r"\s+", " ", (name or "Imported dataset").strip()) or "Imported dataset"
    actual = base
    suffix = 2
    while actual in library:
        actual = f"{base} ({suffix})"
        suffix += 1
    metadata = _infer_metadata_columns(data) if metadata_columns is None else metadata_columns
    library[actual] = {
        "data": data.copy(),
        "filename": filename,
        "metadata_columns": [column for column in metadata if column in data.columns],
        "lineage": [{
            "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "action": "Dataset added to the library",
            "details": filename or "Created in DataDive",
        }],
    }
    if (
        not st.session_state.get("main_dataset_name")
    ):
        # Activate before changing main_dataset_name. activate_main_dataset calls
        # ensure_dataset_registry(), which first syncs the *previous* active frame.
        # Setting the name first would make that sync overwrite this new entry.
        activate_main_dataset(actual)
    return actual


def replace_dataset(
    name: str,
    data: pd.DataFrame,
    metadata_columns: list[str] | None = None,
) -> str:
    """Replace one library entry while retaining its name and provenance."""
    library = ensure_dataset_registry()
    if name not in library:
        raise KeyError(f"Dataset {name!r} is no longer in the library.")
    previous = library[name]
    if is_default_dataset(previous):
        raise ValueError("Bundled default datasets are read-only. Duplicate the dataset before replacing it.")
    st.session_state.pop("quality_review_result", None)
    metadata = previous.get("metadata_columns", []) if metadata_columns is None else metadata_columns
    library[name] = {
        **previous,
        "data": data.copy(),
        "metadata_columns": [column for column in metadata if column in data.columns],
        "lineage": [
            *(previous.get("lineage", []) if isinstance(previous.get("lineage", []), list) else []),
            {
                "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "action": "Dataset values replaced",
                "details": f"{len(data):,} rows × {len(data.columns):,} columns",
            },
        ],
    }
    st.session_state.pop("analysis_data", None)
    st.session_state.pop("_query_result_cache", None)
    st.session_state.pop("_query_scope_cache", None)
    if st.session_state.get("main_dataset_name") == name:
        st.session_state.main_data = data.copy()
        st.session_state.processed_data = None
    return name


def rename_dataset(name: str, new_name: str) -> str:
    """Rename one library entry and update session references to it."""
    library = ensure_dataset_registry()
    if name not in library:
        raise KeyError(f"Dataset {name!r} is no longer in the library.")
    clean_name = re.sub(r"\s+", " ", (new_name or "").strip())
    if not clean_name:
        raise ValueError("Enter a name for the dataset.")
    if clean_name != name and clean_name in library:
        raise ValueError(f"A dataset named {clean_name!r} already exists.")
    if is_default_dataset(library[name]):
        raise ValueError("Bundled default datasets are read-only. Duplicate the dataset before renaming it.")
    if clean_name == name:
        return name

    renamed_library = {}
    for existing_name, item in library.items():
        renamed_library[clean_name if existing_name == name else existing_name] = item
    library.clear()
    library.update(renamed_library)

    for key in ("main_dataset_name", "main_dataset_selector", "edit_workspace_dataset", "dataset_query_scope"):
        if st.session_state.get(key) == name:
            st.session_state[key] = clean_name
    for key in ("comparison_dataset_names", "query_dataset_names", "library_combine_sources"):
        if key in st.session_state:
            st.session_state[key] = [clean_name if value == name else value for value in st.session_state[key]]
    if isinstance(st.session_state.get("library_pending_delete"), list):
        st.session_state.library_pending_delete = [
            clean_name if value == name else value for value in st.session_state.library_pending_delete
        ]
    if st.session_state.get("main_dataset_name") == clean_name:
        st.session_state.main_data = library[clean_name]["data"].copy()
        st.session_state.processed_data = None
        st.session_state.analysis_data = None
    st.session_state.pop("_query_result_cache", None)
    st.session_state.pop("_query_scope_cache", None)
    return clean_name


def duplicate_dataset(name: str) -> str:
    """Create a uniquely named copy of one dataset in the current library."""
    library = ensure_dataset_registry()
    if name not in library:
        raise KeyError(f"Dataset {name!r} is no longer in the library.")
    item = library[name]
    duplicate_name = register_dataset(
        item["data"], f"{name} (copy)", item.get("filename", ""),
        metadata_columns=item.get("metadata_columns", []),
    )
    library[duplicate_name]["source"] = f"Duplicated from {name}"
    return duplicate_name


def activate_main_dataset(name: str) -> None:
    library = ensure_dataset_registry()
    if name not in library:
        return
    st.session_state.main_dataset_name = name
    st.session_state.main_data = library[name]["data"].copy()
    st.session_state.processed_data = None
    st.session_state.analysis_data = None
    st.session_state.query_dataset_names = []
    st.session_state.pop("_query_result_cache", None)
    st.session_state.pop("_query_scope_cache", None)
    st.session_state.dataset_query_scope = name


def remove_dataset(name: str) -> None:
    library = ensure_dataset_registry()
    item = library.get(name, {})
    if is_default_dataset(item):
        raise ValueError("Bundled default datasets are read-only and cannot be deleted. Duplicate one to create a removable copy.")
    if item.get("source") == PYROLITE_REFERENCE_DATASET_SOURCE:
        removed_defaults = st.session_state.setdefault("removed_default_datasets", [])
        if name not in removed_defaults:
            removed_defaults.append(name)
    library.pop(name, None)
    st.session_state.comparison_dataset_names = [
        item for item in st.session_state.comparison_dataset_names if item != name
    ]
    if st.session_state.get("main_dataset_name") == name:
        st.session_state.pop("main_dataset_name", None)
        st.session_state.main_data = None
        st.session_state.processed_data = None
        st.session_state.analysis_data = None
        if library:
            activate_main_dataset(next(iter(library)))
