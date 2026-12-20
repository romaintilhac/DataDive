"""Bundled, opt-in Hf–Nd reference database."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from .dataset_registry import add_relational_database, ensure_dataset_registry, register_dataset
from .relational_database import (
    create_database,
    import_data,
    import_entities,
    levels,
    validate_database,
)


HFND_DATABASE_NAME = "Global Hf–Nd isotope database"
HFND_DATABASE_SOURCE = (
    "Tilhac, R., Begg, G.C., O’Reilly, S.Y. & Griffin, W.L. (2022). "
    "A global review of Hf-Nd isotopes: new perspectives on the chicken-and-egg "
    "problem of ancient mantle signatures. Chemical Geology, 609, 121039. "
    "https://doi.org/10.1016/j.chemgeo.2022.121039"
)
_DATA_DIR = Path(__file__).resolve().parent / "data"


def include_builtin_hfnd_database() -> str:
    """Build and add the bundled Hf–Nd data as a linked relational GeoPackage."""
    catalogue_path = _DATA_DIR / "Hf-Nd_catalogue.csv"
    data_path = _DATA_DIR / "Hf-Nd_database.csv"
    catalogue = pd.read_csv(catalogue_path, dtype={"Locality": "string"})
    isotope_data = pd.read_csv(data_path, dtype={"Locality": "string"})
    for frame in (catalogue, isotope_data):
        frame["Locality"] = frame["Locality"].str.strip()

    locality_counts = isotope_data.groupby("Locality").agg(
        **{
            "Measured rows": ("Sample", "size"),
            "Measured samples": ("Sample", "nunique"),
            "Rows with Nd": ("143Nd/144Nd", "count"),
            "Rows with Hf": ("176Hf/177Hf", "count"),
        }
    )
    map_catalogue = catalogue.join(locality_counts, on="Locality")
    count_columns = ["Measured rows", "Measured samples", "Rows with Nd", "Rows with Hf"]
    map_catalogue[count_columns] = map_catalogue[count_columns].fillna(0).astype("int64")

    if catalogue["Locality"].isna().any() or catalogue["Locality"].duplicated().any():
        raise ValueError("The bundled Hf–Nd catalogue must contain one named record per locality.")
    if isotope_data["Locality"].isna().any():
        raise ValueError("Some bundled Hf–Nd data rows do not identify a locality.")
    missing_localities = sorted(set(isotope_data["Locality"]) - set(catalogue["Locality"]))
    if missing_localities:
        raise ValueError(
            "Some bundled Hf–Nd data rows refer to localities missing from the catalogue: "
            + ", ".join(missing_localities[:10])
        )

    with TemporaryDirectory(prefix="datadive-hfnd-") as temporary_directory:
        gpkg_path = Path(temporary_directory) / "global_hf_nd_isotope_database.gpkg"
        create_database(
            gpkg_path,
            title=HFND_DATABASE_NAME,
            levels=["Catalogue"],
        )
        catalogue_level = levels(gpkg_path)[0]
        catalogue_count, errors = import_entities(
            gpkg_path,
            catalogue_level,
            catalogue,
            name_column="Locality",
            parent_column=None,
            selected_columns=[column for column in catalogue.columns if column != "Locality"],
            source_name=HFND_DATABASE_SOURCE,
        )
        if errors or catalogue_count != len(catalogue):
            raise ValueError("Could not load the bundled Hf–Nd locality catalogue: " + "; ".join(errors))

        data_count, errors = import_data(
            gpkg_path,
            isotope_data,
            parent_column="Locality",
            selected_columns=list(isotope_data.columns),
            source_name=HFND_DATABASE_SOURCE,
        )
        if errors or data_count != len(isotope_data):
            raise ValueError("Could not link all bundled Hf–Nd rows to catalogue localities: " + "; ".join(errors))

        valid, reason = validate_database(gpkg_path)
        if not valid:
            raise ValueError(f"The bundled Hf–Nd GeoPackage failed validation: {reason}")
        content = gpkg_path.read_bytes()

    database_name = add_relational_database(
        HFND_DATABASE_NAME,
        content,
        filename="global_hf_nd_isotope_database.gpkg",
    )
    map_dataset_name = register_dataset(
        map_catalogue,
        "Hf–Nd locality catalogue",
        filename=catalogue_path.name,
        metadata_columns=[
            column for column in map_catalogue.columns
            if column not in {"Latitude", "Longitude", *count_columns}
        ],
    )
    ensure_dataset_registry()[map_dataset_name]["source"] = HFND_DATABASE_SOURCE
    return database_name
