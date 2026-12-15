"""Portable and persistent DataDive plot workspaces."""

from __future__ import annotations

from io import BytesIO, StringIO
import json
from pathlib import Path
import zipfile

import pandas as pd
import plotly.io as pio
import streamlit as st

from utils.dataset_registry import load_dataset_library_archive, serialize_dataset_library
from utils.deployment import is_ephemeral_hosted_mode


WORKSPACE_FORMAT_VERSION = 1


def local_workspace_path() -> Path:
    """Return the default workspace snapshot path on this app host."""
    return Path.home() / ".datadive" / "workspace.zip"


def serialize_workspace(gallery: dict | None = None) -> bytes:
    """Serialize gallery figures, their source data, and the current library."""
    gallery = st.session_state.get("plot_gallery", {}) if gallery is None else gallery
    output = BytesIO()
    manifest = {"format_version": WORKSPACE_FORMAT_VERSION, "plots": []}

    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for index, (name, entry) in enumerate(gallery.items()):
            figure = entry.get("figure")
            if figure is None or not hasattr(figure, "to_json"):
                continue

            figure_path = f"plots/{index:04d}.json"
            archive.writestr(figure_path, figure.to_json())
            data_path = None
            data = entry.get("data")
            if isinstance(data, pd.DataFrame):
                data_path = f"data/{index:04d}.json"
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
            })

        archive.writestr("dataset_library.zip", serialize_dataset_library())
        archive.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))

    return output.getvalue()


def save_workspace_locally(archive_bytes: bytes | None = None) -> Path:
    """Save the current plots and library to the app host's workspace snapshot."""
    if is_ephemeral_hosted_mode():
        raise RuntimeError("Hosted sessions can download a backup but cannot save to shared server storage.")
    path = local_workspace_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(".zip.tmp")
    temporary_path.write_bytes(serialize_workspace() if archive_bytes is None else archive_bytes)
    temporary_path.replace(path)
    return path


def _read_workspace_archive(source) -> tuple[dict, bytes | None]:
    """Read workspace JSON and figure data without extracting archive paths."""
    with zipfile.ZipFile(source, "r") as archive:
        manifest = json.loads(archive.read("manifest.json").decode("utf-8"))
        if manifest.get("format_version") != WORKSPACE_FORMAT_VERSION:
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
            }
        library_archive = archive.read("dataset_library.zip") if "dataset_library.zip" in archive.namelist() else None
    return gallery, library_archive


def restore_workspace_archive(archive_bytes: bytes) -> int:
    """Restore plots and the included library from a downloaded workspace."""
    gallery, library_archive = _read_workspace_archive(BytesIO(archive_bytes))
    if library_archive is None:
        raise ValueError("This workspace backup does not contain a dataset library.")
    load_dataset_library_archive(library_archive)
    st.session_state["plot_gallery"] = gallery
    st.session_state["_workspace_gallery_autoload_attempted"] = True
    return len(gallery)


def load_local_workspace_gallery() -> None:
    """Restore saved gallery figures once per app session, if available."""
    if is_ephemeral_hosted_mode():
        st.session_state["_workspace_gallery_autoload_attempted"] = True
        return
    if st.session_state.get("_workspace_gallery_autoload_attempted"):
        return
    st.session_state["_workspace_gallery_autoload_attempted"] = True

    path = local_workspace_path()
    if not path.is_file() or st.session_state.get("plot_gallery"):
        return

    try:
        gallery, _ = _read_workspace_archive(path)
        st.session_state["plot_gallery"] = gallery
    except Exception as exc:
        st.session_state["workspace_load_error"] = str(exc)
