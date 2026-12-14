"""CSV-backed composition database and query API."""

from __future__ import annotations

from pathlib import Path
import shutil
from importlib import resources
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

from .composition import Composition


IDENTIFIER_COLUMNS = ("type", "name", "reference")


def _standard_geochemical_definition(variable: str):
    """Return a standard definition for common geochemical variables."""
    trace = set("""Li Be B C F P S Cl Sc Ti V Cr Mn Co Ni Cu Zn Ga Ge As Se Br
        Rb Sr Y Zr Nb Mo Ru Rh Pd Ag Cd In Sn Sb Te Cs Ba La Ce Pr Nd Pm
        Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Th U""".split())
    oxides = {"SiO2", "TiO2", "Al2O3", "Cr2O3", "Fe2O3", "FeO", "MnO",
              "MgO", "CaO", "Na2O", "K2O", "P2O5"}
    ratios = {
        "Sr87_Sr86": ("isotope_ratio", "dimensionless", "Strontium isotope ratio (87Sr/86Sr)"),
        "Nd143_Nd144": ("isotope_ratio", "dimensionless", "Neodymium isotope ratio (143Nd/144Nd)"),
        "Hf176_Hf177": ("isotope_ratio", "dimensionless", "Hafnium isotope ratio (176Hf/177Hf)"),
        "Se82_Se76": ("isotope_ratio", "dimensionless", "Selenium isotope ratio (82Se/76Se)"),
    }
    if variable in ratios:
        return ratios[variable]
    if variable in oxides:
        return ("major_oxide", "wt.%", f"{variable} concentration")
    if variable in trace:
        return ("trace_element", "ppm", f"{variable} concentration")
    if variable in {"Fe", "Ni", "Cu", "O", "S", "K"}:
        return ("elemental_concentration", None, f"{variable} concentration; specify dataset unit")
    return None


class CompositionDatabase:
    """Manage one or more geochemical composition CSV files.

    The unique record key is the triplet ``type, name, reference``.
    Additional non-compositional fields are metadata. Numerical composition
    columns are described by the optional variable-definitions table.

    Parameters
    ----------
    source
        CSV path, DataFrame, iterable of either, or the name of a database
        previously added with ``DatabaseManager.add_database``. If omitted,
        load the user's default or the bundled reference database.
    variable_definitions
        Optional CSV path or DataFrame with a ``variable`` column. Named and
        default databases load their paired definitions automatically. For a
        custom CSV path, pass its definitions explicitly when available.
    metadata_columns
        Explicit metadata columns. If omitted, columns not listed in the
        variable definitions are treated as metadata. This allows metadata
        columns to be textual or numeric without having to enumerate them.
    """

    def __init__(self, source=None, variable_definitions=None, *,
                 metadata_columns=None):
        # The reference CSVs ship inside the package, so the default database
        # is independent of the caller's working directory.
        if source is None:
            user_database = DatabaseManager.default_database_path()
            if user_database.exists():
                source = user_database
                user_definitions = DatabaseManager.default_definitions_path()
                if variable_definitions is None and user_definitions.exists():
                    variable_definitions = user_definitions
            else:
                source = resources.files("m3g").joinpath(
                    "data", "reference_compositions.csv"
                )
            if variable_definitions is None:
                variable_definitions = resources.files("m3g").joinpath(
                    "data", "variable_definitions.csv"
                )
        elif isinstance(source, (str, Path)) and not Path(source).exists():
            registered = DatabaseManager.database_paths(str(source))
            if registered is not None:
                source, registered_definitions = registered
                if variable_definitions is None:
                    variable_definitions = registered_definitions
        self.source = source
        self.df = self._load_sources(source)
        self.variable_definitions = self._load_definitions(variable_definitions)
        self._configure_columns(metadata_columns)
        self._validate_core()

    @classmethod
    def from_csv(
        cls,
        source,
        *,
        mapping: Mapping[str, str] | None = None,
        metadata_columns: Iterable[str] | None = None,
        variable_columns: Iterable[str] | None = None,
        variable_definitions=None,
    ) -> "CompositionDatabase":
        """Import an external CSV without changing the original file.

        Parameters
        ----------
        source
            CSV path or pandas DataFrame.
        mapping
            Mapping from M3G identifier names to source column names. The
            ``name`` and ``reference`` keys are required; ``type`` is optional
            and defaults to ``bulk`` when omitted. For example:
            ``{"name": "Sample", "reference": "Publication"}``.
        metadata_columns
            Source column names to preserve as metadata. If omitted, metadata
            are inferred from the supplied variable definitions. Without
            definitions, non-numeric columns are treated as metadata and
            numeric columns as composition variables. Specify this argument
            whenever the source contains numeric metadata.
        variable_columns
            Optional explicit list of geochemical variable columns. Use this
            when dtype-based inference would be ambiguous.
        variable_definitions
            Optional CSV path or DataFrame describing variables. If omitted,
            minimal definitions are created for the imported variables.

        Returns
        -------
        CompositionDatabase
            A validated database in memory. The original CSV is never
            modified. Import diagnostics are available as ``db.import_report``.
        """
        from .updater import ValidationReport

        frame = cls._read(source)
        original_columns = list(frame.columns)

        if mapping is None:
            mapping = {key: key for key in IDENTIFIER_COLUMNS if key in frame.columns}
            missing_standard = {"name", "reference"} - set(mapping)
            if missing_standard:
                raise ValueError(
                    "CSV must contain standard 'name' and 'reference' columns, "
                    "or provide an explicit mapping."
                )
        if not isinstance(mapping, Mapping):
            raise TypeError("mapping must be a dictionary mapping M3G identifiers to source columns.")
        allowed = set(IDENTIFIER_COLUMNS)
        unknown_targets = set(mapping) - allowed
        if unknown_targets:
            raise ValueError(f"Only identifier columns can be mapped: {sorted(unknown_targets)}")
        missing_targets = {"name", "reference"} - set(mapping)
        if missing_targets:
            raise ValueError(f"mapping must define: {sorted(missing_targets)}")

        missing_sources = [column for column in mapping.values() if column not in frame.columns]
        if missing_sources:
            raise ValueError(f"Mapped source columns not found: {missing_sources}")
        if len(set(mapping.values())) != len(mapping):
            raise ValueError("Each M3G identifier must map to a different source column.")

        rename = {source_name: target_name for target_name, source_name in mapping.items()}
        # Do not silently overwrite an already-present canonical identifier.
        for source_name, target_name in rename.items():
            if target_name in frame.columns and source_name != target_name:
                raise ValueError(
                    f"Cannot map {source_name!r} to {target_name!r}: "
                    f"the source already contains a {target_name!r} column."
                )
        frame = frame.rename(columns=rename)
        if "type" not in frame.columns:
            frame.insert(0, "type", "bulk")
        else:
            frame["type"] = frame["type"].fillna("bulk")
            blank = frame["type"].astype(str).str.strip().eq("")
            frame.loc[blank, "type"] = "bulk"

        inferred_metadata = []
        if metadata_columns is not None:
            missing_metadata = [c for c in metadata_columns if c not in frame.columns and c not in rename.values()]
            if missing_metadata:
                raise ValueError(f"Metadata columns not found: {missing_metadata}")
            inferred_metadata = list(metadata_columns)
        elif variable_columns is not None:
            missing_variables = [c for c in variable_columns if c not in frame.columns or c in IDENTIFIER_COLUMNS]
            if missing_variables:
                raise ValueError(f"Variable columns not found or invalid: {missing_variables}")
            inferred_metadata = [
                c for c in frame.columns
                if c not in IDENTIFIER_COLUMNS and c not in variable_columns
            ]
        else:
            definitions_source = variable_definitions
            if definitions_source is None:
                definitions_source = resources.files("m3g").joinpath(
                    "data", "variable_definitions.csv"
                )
            definitions_frame = cls._load_definitions(definitions_source)
            defined = set(definitions_frame["variable"].astype(str))
            inferred_metadata = [
                c for c in frame.columns
                if c not in IDENTIFIER_COLUMNS
                and c not in defined
                and (
                    variable_definitions is not None
                    or not pd.api.types.is_numeric_dtype(frame[c])
                )
            ]

        if variable_columns is not None:
            variable_columns = list(variable_columns)
            overlap = set(variable_columns).intersection(inferred_metadata)
            if overlap:
                raise ValueError(f"Columns cannot be both metadata and variables: {sorted(overlap)}")
            inferred_metadata = [
                c for c in frame.columns
                if c not in IDENTIFIER_COLUMNS and c not in variable_columns
            ]
            composition_columns = variable_columns
        else:
            composition_columns = [
                c for c in frame.columns
                if c not in IDENTIFIER_COLUMNS and c not in inferred_metadata
            ]

        if not composition_columns:
            raise ValueError(
                "No geochemical variables were identified. Supply variable_columns "
                "or check metadata_columns and variable_definitions."
            )

        # Start with the bundled registry unless the caller supplies a
        # project-specific registry. Unknown variables are retained explicitly
        # as unclassified, rather than silently receiving guessed units.
        definitions_frame = cls._load_definitions(
            variable_definitions if variable_definitions is not None else
            resources.files("m3g").joinpath("data", "variable_definitions.csv")
        )
        defined_variables = set(definitions_frame["variable"].astype(str))
        missing_definitions = [c for c in composition_columns if c not in defined_variables]
        if missing_definitions:
            additions = []
            for variable in missing_definitions:
                standard = _standard_geochemical_definition(str(variable))
                category, unit, description = standard or (
                    "unclassified", pd.NA,
                    "Definition required; please specify category, unit and description.",
                )
                additions.append({"variable": variable, "category": category,
                                  "unit": unit, "description": description})
            definitions_frame = pd.concat([definitions_frame, pd.DataFrame(additions)], ignore_index=True)

        report = ValidationReport()
        report.summary = {
            "source_columns": len(original_columns),
            "records": len(frame),
            "composition_variables": len(composition_columns),
            "metadata_columns": len(inferred_metadata),
        }
        if missing_definitions:
            report.new_variables = missing_definitions
            report.missing_definitions = missing_definitions
            report.warnings.append(
                "Definitions need to be completed for these new variables: "
                + ", ".join(missing_definitions)
            )
        incomplete = definitions_frame.set_index("variable").reindex(composition_columns)
        if any(incomplete[column].isna().any() for column in ("unit", "category", "description")):
            report.warnings.append(
                "Some imported variables have incomplete definitions; review the variable-definition table."
            )

        try:
            database = cls(frame, definitions_frame, metadata_columns=inferred_metadata)
        except (ValueError, KeyError) as exc:
            report.errors.append(str(exc))
            report.summary["import_failed"] = True
            raise ValueError(f"CSV import failed: {exc}\n\n{report}") from exc

        database.import_report = report
        database.import_source_columns = original_columns
        database.import_mapping = dict(mapping)
        return database

    @staticmethod
    def _read(source) -> pd.DataFrame:
        if isinstance(source, pd.DataFrame):
            return source.copy()
        return pd.read_csv(Path(source))

    @classmethod
    def _load_sources(cls, source) -> pd.DataFrame:
        if isinstance(source, (str, Path, pd.DataFrame)):
            sources = [source]
        else:
            sources = list(source)
        if not sources:
            raise ValueError("At least one data source is required.")
        frames = [cls._read(source) for source in sources]
        # A missing or blank type means a bulk-rock composition.
        for frame in frames:
            if "type" not in frame.columns:
                frame["type"] = "bulk"
            else:
                frame["type"] = frame["type"].fillna("bulk")
                blank_type = frame["type"].astype(str).str.strip().eq("")
                frame.loc[blank_type, "type"] = "bulk"
        return pd.concat(frames, ignore_index=True, sort=False)

    @staticmethod
    def _load_definitions(definitions) -> pd.DataFrame:
        if definitions is None:
            return pd.DataFrame(columns=["variable", "category", "unit", "description"])
        if isinstance(definitions, pd.DataFrame):
            df = definitions.copy()
        else:
            df = pd.read_csv(Path(definitions))
        if "variable" not in df.columns:
            raise ValueError("Variable definitions require a 'variable' column.")
        for col in ("category", "unit", "description"):
            if col not in df.columns:
                df[col] = pd.NA
        if df["variable"].isna().any() or df["variable"].duplicated().any():
            raise ValueError("Variable definitions contain missing or duplicate variable names.")
        return df[["variable", "category", "unit", "description"]]

    def _configure_columns(self, metadata_columns):
        missing = set(IDENTIFIER_COLUMNS) - set(self.df.columns)
        if missing:
            raise ValueError(f"Missing required identifier columns: {sorted(missing)}")

        if metadata_columns is None:
            # Definitions are the authoritative list of geochemical variables.
            # Any other non-identifier column is metadata, regardless of dtype.
            defined_variables = set(
                self.variable_definitions["variable"].dropna().astype(str)
            )
            if defined_variables:
                metadata_columns = [
                    c for c in self.df.columns
                    if c not in IDENTIFIER_COLUMNS and c not in defined_variables
                ]
            else:
                # For custom sources without definitions, retain a conservative
                # fallback: infer textual non-identifier columns as metadata.
                metadata_columns = [
                    c for c in self.df.columns
                    if c not in IDENTIFIER_COLUMNS
                    and not pd.api.types.is_numeric_dtype(self.df[c])
                ]
        self.metadata_columns = list(dict.fromkeys(metadata_columns))
        missing_meta = set(self.metadata_columns) - set(self.df.columns)
        if missing_meta:
            raise ValueError(f"Metadata columns not found: {sorted(missing_meta)}")

        excluded = set(IDENTIFIER_COLUMNS) | set(self.metadata_columns)
        self.composition_columns = [c for c in self.df.columns if c not in excluded]
        for col in self.composition_columns:
            try:
                self.df[col] = pd.to_numeric(self.df[col], errors="raise")
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Composition variable {col!r} contains non-numeric values. "
                    "Declare it as metadata or correct the source CSV."
                ) from exc

    def _validate_core(self):
        for col in IDENTIFIER_COLUMNS:
            if self.df[col].isna().any() or self.df[col].astype(str).str.strip().eq("").any():
                raise ValueError(f"Identifier column {col!r} contains missing/blank values.")
        duplicates = self.df.duplicated(list(IDENTIFIER_COLUMNS), keep=False)
        if duplicates.any():
            records = self.df.loc[duplicates, list(IDENTIFIER_COLUMNS)].to_dict("records")
            raise ValueError(f"Duplicate identifier triplets found: {records}")

    def __len__(self):
        return len(self.df)

    def __repr__(self):
        return (f"CompositionDatabase(n_records={len(self)}, "
                f"n_variables={len(self.composition_columns)}, "
                f"n_metadata={len(self.metadata_columns)})")

    def all_reference_compositions(self) -> pd.DataFrame:
        """Return all records, analogous to pyrolite's reference listing."""
        return self.df.copy()

    def available_variables(self, category: str | None = None) -> list[str]:
        if category is None:
            return self.composition_columns.copy()
        selected = self.variable_definitions.loc[
            self.variable_definitions["category"] == category, "variable"
        ].tolist()
        return [v for v in selected if v in self.composition_columns]

    def available_categories(self) -> list[str]:
        return sorted(self.variable_definitions["category"].dropna().unique().tolist())

    def available_types(self) -> list[str]:
        return sorted(self.df["type"].dropna().unique().tolist())

    def available_references(self, *, type: str | None = None) -> list[str]:
        frame = self.df if type is None else self.filter(type=type)
        return sorted(frame["reference"].dropna().unique().tolist())

    def _match(self, frame: pd.DataFrame, conditions: Mapping[str, Any]) -> pd.DataFrame:
        result = frame
        for column, value in conditions.items():
            if column not in result.columns:
                raise KeyError(f"Unknown database column: {column!r}")
            if isinstance(value, (list, tuple, set, np.ndarray, pd.Index)):
                result = result[result[column].isin(list(value))]
            elif value is None:
                result = result[result[column].isna()]
            else:
                result = result[result[column] == value]
        return result

    def filter(self, **conditions) -> pd.DataFrame:
        """Filter by identifier, metadata, or variable equality."""
        return self._match(self.df, conditions).copy()

    def get(self, type: str = "bulk", name: str | None = None,
            reference: str | None = None, *,
            variables: str | Iterable[str] | None = None, **metadata) -> Composition:
        """Retrieve a record; ``type`` defaults to ``'bulk'``.

        Both ``db.get(name='...', reference='...')`` and the explicit
        positional form ``db.get('mineral', 'Fo90', 'Author (year)')`` work.
        """
        if name is None or reference is None:
            raise TypeError("Both 'name' and 'reference' must be supplied.")
        result = self.filter(type=type, name=name, reference=reference, **metadata)
        if result.empty:
            raise KeyError(
                f"No record matches type={type!r}, name={name!r}, "
                f"reference={reference!r}, metadata={metadata!r}."
            )
        if len(result) > 1:
            raise ValueError(f"Query is ambiguous: {len(result)} records match.")
        row = result.iloc[0]
        data = row[self.composition_columns]
        if variables is not None:
            variables = [variables] if isinstance(variables, str) else list(variables)
            missing = [v for v in variables if v not in self.composition_columns]
            if missing:
                raise KeyError(f"Unknown composition variables: {missing}")
            data = data.loc[variables]
        metadata_dict = row[self.metadata_columns].to_dict()
        return Composition(str(row["type"]), str(row["name"]),
                           str(row["reference"]), data, metadata_dict)

    def get_by_reference(self, reference: str, *, type: str | None = None) -> pd.DataFrame:
        conditions = {"reference": reference}
        if type is not None:
            conditions["type"] = type
        return self.filter(**conditions)

    def get_data(self, variables: str | Iterable[str] | None = None, *,
                 include_identifiers=True, include_metadata=False, **conditions) -> pd.DataFrame:
        """Return selected variables for matching rows."""
        if variables is None:
            variables = self.composition_columns
        elif isinstance(variables, str):
            variables = [variables]
        else:
            variables = list(variables)
        missing = [v for v in variables if v not in self.composition_columns]
        if missing:
            raise KeyError(f"Unknown composition variables: {missing}")
        result = self.filter(**conditions)
        cols = []
        if include_identifiers:
            cols.extend(IDENTIFIER_COLUMNS)
        if include_metadata:
            cols.extend(self.metadata_columns)
        cols.extend(variables)
        return result.loc[:, list(dict.fromkeys(cols))].copy()

    def to_numpy(self, variables: str | Iterable[str], **conditions) -> np.ndarray:
        """Return matching data as a 2D NumPy array (records x variables)."""
        return self.get_data(variables, include_identifiers=False,
                             include_metadata=False, **conditions).to_numpy(dtype=float)

    def combine(self, other: "CompositionDatabase") -> "CompositionDatabase":
        """Combine databases, enforcing unique triplet identifiers."""
        combined = pd.concat([self.df, other.df], ignore_index=True, sort=False)
        definitions = pd.concat(
            [self.variable_definitions, other.variable_definitions],
            ignore_index=True
        ).drop_duplicates("variable", keep="first")
        metadata = list(dict.fromkeys(self.metadata_columns + other.metadata_columns))
        return CompositionDatabase(combined, definitions, metadata_columns=metadata)

    def validate(self):
        """Re-run core database validation; raises ValueError if invalid."""
        self._validate_core()
        return True

    def install_as_default(self):
        """Install this database as the user's default, preserving backups."""
        self.validate()
        manager = DatabaseManager()
        manager.install(self)
        return manager.default_database_path()

    def save(self, filename, *, index=False):
        self.df.to_csv(filename, index=index)

    def save_variable_definitions(self, filename, *, index=False):
        self.variable_definitions.to_csv(filename, index=index)

    def generate_variable_definitions(self, *, overrides=None, save_to=None):
        """Generate definitions for recognised variables, preserving existing entries.

        ``overrides`` maps variable names to dictionaries with any of the
        fields ``category``, ``unit`` and ``description``.
        """
        overrides = overrides or {}
        definitions = self.variable_definitions.set_index("variable", drop=False).copy()
        for variable in self.composition_columns:
            if variable not in definitions.index:
                standard = _standard_geochemical_definition(str(variable))
                category, unit, description = standard or (
                    "unclassified", pd.NA,
                    "Definition required; please specify category, unit and description.",
                )
                definitions.loc[variable] = [variable, category, unit, description]
            standard = _standard_geochemical_definition(str(variable))
            if standard:
                for field, value in zip(("category", "unit", "description"), standard):
                    current = definitions.at[variable, field]
                    if pd.isna(current) or current == "":
                        definitions.at[variable, field] = value
            if variable in overrides:
                for field, value in overrides[variable].items():
                    if field not in {"category", "unit", "description"}:
                        raise ValueError(f"Unsupported definition field: {field!r}")
                    definitions.at[variable, field] = value
        self.variable_definitions = definitions.reset_index(drop=True)
        if save_to is not None:
            self.save_variable_definitions(save_to)
        return self.variable_definitions.copy()


class DatabaseManager:
    """Manage the per-user default and named databases, separate from bundled data."""

    @staticmethod
    def user_data_dir() -> Path:
        # Keep the existing M3G location so a DataDive upgrade continues to
        # discover libraries created by the standalone M3G app.
        return Path.home() / ".m3g"

    @classmethod
    def default_database_path(cls) -> Path:
        return cls.user_data_dir() / "compositions.csv"

    @classmethod
    def default_definitions_path(cls) -> Path:
        return cls.user_data_dir() / "variable_definitions.csv"

    @classmethod
    def database_paths(cls, name: str):
        """Return the data and definition paths for a registered database."""
        if not isinstance(name, str):
            return None
        name = name.strip()
        if not name or name in {".", ".."} or "/" in name or "\\" in name:
            return None
        directory = cls.user_data_dir() / "databases" / name
        database_csv = directory / "compositions.csv"
        definitions_csv = directory / "variable_definitions.csv"
        if database_csv.is_file() and definitions_csv.is_file():
            return database_csv, definitions_csv
        return None

    @classmethod
    def list_databases(cls) -> list[str]:
        """List names of databases added for this user."""
        root = cls.user_data_dir() / "databases"
        if not root.is_dir():
            return []
        return sorted(
            directory.name
            for directory in root.iterdir()
            if (directory / "compositions.csv").is_file()
            and (directory / "variable_definitions.csv").is_file()
        )

    def add_database(self, name: str, database: CompositionDatabase) -> Path:
        """Save a named database and its variable definitions as a pair."""
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Database name must be a non-empty string.")
        name = name.strip()
        if name in {".", ".."} or "/" in name or "\\" in name:
            raise ValueError("Database name must be a single folder name.")
        if not isinstance(database, CompositionDatabase):
            raise TypeError("database must be a CompositionDatabase instance.")
        database.validate()

        directory = self.user_data_dir() / "databases" / name
        directory.parent.mkdir(parents=True, exist_ok=True)
        directory.mkdir(exist_ok=False)
        database_tmp = directory / "compositions.csv.tmp"
        definitions_tmp = directory / "variable_definitions.csv.tmp"
        try:
            database.df.to_csv(database_tmp, index=False)
            database.variable_definitions.to_csv(definitions_tmp, index=False)
            database_tmp.replace(directory / "compositions.csv")
            definitions_tmp.replace(directory / "variable_definitions.csv")
        except Exception:
            database_tmp.unlink(missing_ok=True)
            definitions_tmp.unlink(missing_ok=True)
            (directory / "compositions.csv").unlink(missing_ok=True)
            (directory / "variable_definitions.csv").unlink(missing_ok=True)
            directory.rmdir()
            raise
        return directory

    def install(self, database: CompositionDatabase) -> None:
        if not isinstance(database, CompositionDatabase):
            raise TypeError("database must be a CompositionDatabase instance.")
        database.validate()
        directory = self.user_data_dir()
        directory.mkdir(parents=True, exist_ok=True)
        pairs = [
            (database.df, self.default_database_path()),
            (database.variable_definitions, self.default_definitions_path()),
        ]
        staged = []
        try:
            for frame, target in pairs:
                temp = target.with_suffix(target.suffix + ".tmp")
                frame.to_csv(temp, index=False)
                staged.append((temp, target))
            for _, target in staged:
                if target.exists():
                    shutil.copy2(target, target.with_suffix(target.suffix + ".bak"))
            for temp, target in staged:
                temp.replace(target)
        finally:
            for temp, _ in staged:
                if temp.exists():
                    temp.unlink()

    def restore_backup(self) -> None:
        pairs = [
            (self.default_database_path(), self.default_database_path().with_suffix(".csv.bak")),
            (self.default_definitions_path(), self.default_definitions_path().with_suffix(".csv.bak")),
        ]
        if not all(backup.exists() for _, backup in pairs):
            raise FileNotFoundError("A complete database backup is not available.")
        for target, backup in pairs:
            shutil.copy2(backup, target)

    def use_reference_database(self) -> None:
        """Remove the user override; the next instance loads bundled data."""
        for path in (self.default_database_path(), self.default_definitions_path()):
            if path.exists():
                path.unlink()
