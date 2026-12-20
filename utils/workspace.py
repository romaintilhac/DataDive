"""Portable and persistent DataDive project archives."""

from __future__ import annotations

from io import BytesIO, StringIO
import json
from pathlib import Path
import re
import zipfile

import pandas as pd
import plotly.io as pio
import streamlit as st

from utils.dataset_registry import load_dataset_library_archive, serialize_dataset_library
from utils.deployment import is_ephemeral_hosted_mode


WORKSPACE_FORMAT_VERSION = 2


def _project_slug(project_name: str | None) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", (project_name or "").strip()).strip(".-_")
    return slug or "datadive-project"


def project_archive_filename(project_name: str | None) -> str:
    return f"{_project_slug(project_name)}.zip"


def local_workspace_path(project_name: str | None = None) -> Path:
    """Return a named local project path, or the legacy snapshot path."""
    if project_name:
        return Path.home() / ".datadive" / "projects" / project_archive_filename(project_name)
    return Path.home() / ".datadive" / "workspace.zip"


def _is_batch_figure(figure) -> bool:
    meta = getattr(getattr(figure, "layout", None), "meta", None)
    return isinstance(meta, dict) and bool(meta.get("datadive_batch_figure"))


def _collect_project_plot_gallery() -> dict:
    """Combine legacy saved gallery entries with current visual and batch stacks."""
    gallery = dict(st.session_state.get("plot_gallery", {}))
    registries = (
        ("visual", st.session_state.get("visual_plot_registry", {})),
        ("batch", st.session_state.get("batch_plot_registry", {})),
    )
    for kind, registry in registries:
        if not isinstance(registry, dict):
            continue
        for name, figure in registry.items():
            if not hasattr(figure, "to_json"):
                continue
            existing = gallery.get(name)
            if isinstance(existing, dict) and existing.get("figure") is figure:
                existing["kind"] = kind
                continue
            target_name = name
            if target_name in gallery:
                target_name = f"{name} ({kind.title()})"
                suffix = 2
                while target_name in gallery:
                    target_name = f"{name} ({kind.title()} {suffix})"
                    suffix += 1
            gallery[target_name] = {
                "figure": figure,
                "data": None,
                "dataset": "",
                "plot_type": "Batch plot" if kind == "batch" else "Plot",
                "plot_area_ratio": 1.5,
                "kind": kind,
            }
    return gallery


def _install_plot_gallery(gallery: dict) -> None:
    """Restore saved figures to the matching editable plot stacks."""
    visual_registry = {}
    batch_registry = {}
    for name, entry in gallery.items():
        figure = entry.get("figure") if isinstance(entry, dict) else None
        if not hasattr(figure, "to_json"):
            continue
        kind = entry.get("kind") if isinstance(entry, dict) else None
        if kind not in {"visual", "batch"}:
            kind = "batch" if _is_batch_figure(figure) else "visual"
        (batch_registry if kind == "batch" else visual_registry)[name] = figure
    st.session_state["plot_gallery"] = gallery
    st.session_state["visual_plot_registry"] = visual_registry
    st.session_state["batch_plot_registry"] = batch_registry
    st.session_state["visual_plot_target"] = next(iter(visual_registry), None)
    st.session_state["latest_plot_name"] = next(iter(visual_registry), None)
    st.session_state["batch_plot_target"] = next(iter(batch_registry), None)
    st.session_state["latest_batch_plot_name"] = next(iter(batch_registry), None)


def serialize_workspace(gallery: dict | None = None, project_name: str | None = None) -> bytes:
    """Serialize a project with flat dataset, relational database, and figure folders."""
    gallery = _collect_project_plot_gallery() if gallery is None else gallery
    project_name = (project_name or st.session_state.get("project_name") or "DataDive project").strip()
    library_archive = serialize_dataset_library()
    with zipfile.ZipFile(BytesIO(library_archive), "r") as library_zip:
        manifest = json.loads(library_zip.read("manifest.json").decode("utf-8"))
    output = BytesIO()
    manifest["project_name"] = project_name
    manifest["project_format_version"] = WORKSPACE_FORMAT_VERSION
    manifest["plots"] = []

    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        with zipfile.ZipFile(BytesIO(library_archive), "r") as library_zip:
            for path in library_zip.namelist():
                if path != "manifest.json":
                    archive.writestr(path, library_zip.read(path))
        for index, (name, entry) in enumerate(gallery.items()):
            figure = entry.get("figure")
            if figure is None or not hasattr(figure, "to_json"):
                continue

            figure_path = f"figures/{index:04d}.json"
            archive.writestr(figure_path, figure.to_json())
            data_path = None
            data = entry.get("data")
            if isinstance(data, pd.DataFrame):
                data_path = f"figures/data/{index:04d}.json"
                archive.writestr(
                    data_path,
                    data.to_json(orient="table", date_format="iso", index=False),
                )

            manifest["plots"].append({
                "name": str(name),
                "figure_path": figure_path,
                "data_path": data_path,
                "dataset": entry.get("dataset", ""),
                "plot_type": entry.get("plot_type", ""),
                "plot_area_ratio": float(entry.get("plot_area_ratio", 1.5)),
                "kind": entry.get("kind", ""),
            })

        archive.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))

    return output.getvalue()


def save_workspace_locally(archive_bytes: bytes | None = None, project_name: str | None = None) -> Path:
    """Save the current project to a named local archive and mark it as active."""
    if is_ephemeral_hosted_mode():
        raise RuntimeError("Hosted sessions can download a backup but cannot save to shared server storage.")
    project_name = (project_name or st.session_state.get("project_name") or "DataDive project").strip()
    path = local_workspace_path(project_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(".zip.tmp")
    temporary_path.write_bytes(serialize_workspace(project_name=project_name) if archive_bytes is None else archive_bytes)
    temporary_path.replace(path)
    (path.parent.parent / "active_project.txt").write_text(project_archive_filename(project_name), encoding="utf-8")
    return path


def _read_workspace_archive(source) -> tuple[dict, bytes | None, str]:
    """Read a flat project archive or a legacy archive with a nested library ZIP."""
    archive_source = BytesIO(source) if isinstance(source, bytes) else source
    with zipfile.ZipFile(archive_source, "r") as archive:
        manifest = json.loads(archive.read("manifest.json").decode("utf-8"))
        project_version = manifest.get("project_format_version")
        is_legacy_archive = "dataset_library.zip" in archive.namelist()
        if project_version != WORKSPACE_FORMAT_VERSION and not (
            is_legacy_archive and manifest.get("format_version") == 1
        ):
            raise ValueError("This workspace uses an unsupported format version.")

        gallery = {}
        for item in manifest.get("plots", []):
            figure = pio.from_json(archive.read(item["figure_path"]).decode("utf-8"))
            data = None
            data_path = item.get("data_path")
            if data_path:
                data = pd.read_json(StringIO(archive.read(data_path).decode("utf-8")), orient="table")
            gallery[item["name"]] = {
                "figure": figure,
                "data": data,
                "dataset": item.get("dataset", ""),
                "plot_type": item.get("plot_type", ""),
                "plot_area_ratio": float(item.get("plot_area_ratio", 1.5)),
                "kind": item.get("kind", ""),
            }
        if is_legacy_archive:
            library_archive = archive.read("dataset_library.zip")
        elif manifest.get("datasets") or manifest.get("relational_databases"):
            library_archive = source if isinstance(source, bytes) else Path(source).read_bytes()
        else:
            library_archive = None
        project_name = str(manifest.get("project_name") or "DataDive project")
    return gallery, library_archive, project_name


def restore_workspace_archive(archive_bytes: bytes) -> int:
    """Restore plots and the included library from a downloaded project."""
    gallery, library_archive, project_name = _read_workspace_archive(archive_bytes)
    if library_archive is None:
        raise ValueError("This project file does not contain a dataset library.")
    load_dataset_library_archive(library_archive)
    _install_plot_gallery(gallery)
    st.session_state["_workspace_gallery_autoload_attempted"] = True
    st.session_state["_dataset_library_autoload_attempted"] = True
    st.session_state["_pending_project_name"] = project_name
    return len(gallery)


def create_new_project() -> None:
    """Clear the active session project while keeping saved files untouched."""
    st.session_state["dataset_library"] = {}
    st.session_state["comparison_dataset_names"] = []
    st.session_state["relational_database_library"] = {}
    st.session_state["removed_default_datasets"] = []
    st.session_state["plot_gallery"] = {}
    st.session_state["visual_plot_registry"] = {}
    st.session_state["batch_plot_registry"] = {}
    for key in (
        "main_dataset_name", "main_dataset_selector", "main_data", "processed_data",
        "analysis_data", "dataset_query_scope", "query_dataset_names",
        "_query_result_cache", "_query_scope_cache", "edit_workspace_dataset",
        "pending_dataset_import", "manage_upload_frame", "manage_upload_name",
        "library_persistence_mode", "manage_open_section", "manage_edit_mode",
    ):
        st.session_state.pop(key, None)
    for key in list(st.session_state):
        if key.startswith(("query_filter_", "query_result_name_", "query_duplicate_name_")):
            st.session_state.pop(key, None)
    st.session_state["_dataset_library_autoload_attempted"] = True
    # A newly created project starts empty; the user can opt into the bundled
    # reference dataset explicitly from the project creation dialog.
    st.session_state["_pyrolite_reference_seed_attempted"] = True
    st.session_state["_workspace_gallery_autoload_attempted"] = True
    st.session_state.pop("_workspace_backup_download", None)
    st.session_state.pop("_workspace_backup_download_name", None)


def load_local_workspace_gallery() -> None:
    """Restore the active local project once per app session, if available."""
    if is_ephemeral_hosted_mode():
        st.session_state["_workspace_gallery_autoload_attempted"] = True
        return
    if st.session_state.get("_workspace_gallery_autoload_attempted"):
        return
    st.session_state["_workspace_gallery_autoload_attempted"] = True

    project_pointer = Path.home() / ".datadive" / "active_project.txt"
    path = None
    if project_pointer.is_file():
        filename = project_pointer.read_text(encoding="utf-8").strip()
        if filename and Path(filename).name == filename:
            candidate = Path.home() / ".datadive" / "projects" / filename
            if candidate.is_file():
                path = candidate
    if path is None:
        legacy_path = local_workspace_path()
        path = legacy_path if legacy_path.is_file() else None
    if path is None or st.session_state.get("plot_gallery"):
        return

    try:
        gallery, library_archive, project_name = _read_workspace_archive(path)
        if library_archive is not None:
            load_dataset_library_archive(library_archive)
            st.session_state["_dataset_library_autoload_attempted"] = True
        _install_plot_gallery(gallery)
        st.session_state["project_name"] = project_name
    except Exception as exc:
        st.session_state["workspace_load_error"] = str(exc)
