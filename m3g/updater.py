"""Safe staging, validation, backup and commit workflow."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import shutil
from importlib import resources

import pandas as pd

from .database import CompositionDatabase, IDENTIFIER_COLUMNS


@dataclass
class ValidationReport:
    """Structured result from validating a proposed database update."""

    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    new_variables: list[str] = field(default_factory=list)
    missing_definitions: list[str] = field(default_factory=list)
    duplicate_records: list[dict] = field(default_factory=list)
    summary: dict = field(default_factory=dict)

    @property
    def is_valid(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict:
        return {
            "is_valid": self.is_valid,
            "errors": self.errors,
            "warnings": self.warnings,
            "new_variables": self.new_variables,
            "missing_definitions": self.missing_definitions,
            "duplicate_records": self.duplicate_records,
            "summary": self.summary,
        }

    def __str__(self) -> str:
        status = "VALID" if self.is_valid else "INVALID"
        lines = [f"Validation: {status}"]
        lines += [f"ERROR: {x}" for x in self.errors]
        lines += [f"WARNING: {x}" for x in self.warnings]
        if self.new_variables:
            lines.append(f"New variables: {self.new_variables}")
        if self.missing_definitions:
            lines.append(f"Variables missing definitions: {self.missing_definitions}")
        lines.append(f"Summary: {self.summary}")
        return "\n".join(lines)


class DatabaseUpdater:
    """Prepare and safely commit updates to the main and variable CSV files.

    Workflow:
        updater.stage(new_rows)
        report = updater.validate()
        updater.commit()  # only if valid; makes timestamped backups first

    Staging/validation never changes the core CSV files. Commit is explicit.
    """

    def __init__(self, database_csv=None, definitions_csv=None, *,
                 metadata_columns=None, backup_dir=None):
        """Create an updater for explicit, writable CSV files.

        With no paths, the bundled M3G reference CSVs are selected for
        convenience. For normal use, copy them to a project-owned data
        directory first: installed package data may be read-only and should
        not normally be modified in place.
        """
        bundled_db = resources.files("m3g").joinpath("data", "reference_compositions.csv")
        bundled_defs = resources.files("m3g").joinpath("data", "variable_definitions.csv")
        if database_csv is None:
            database_csv = bundled_db
        if definitions_csv is None:
            definitions_csv = bundled_defs
        self.database_csv = Path(str(database_csv))
        self.definitions_csv = Path(str(definitions_csv))
        self.metadata_columns = metadata_columns
        self.backup_dir = Path(backup_dir) if backup_dir else self.database_csv.parent / "backups"
        if not self.database_csv.exists():
            raise FileNotFoundError(self.database_csv)
        if not self.definitions_csv.exists():
            raise FileNotFoundError(self.definitions_csv)

        self.core_df = pd.read_csv(self.database_csv)
        if "type" not in self.core_df.columns:
            self.core_df.insert(0, "type", "bulk")
        else:
            self.core_df["type"] = self.core_df["type"].fillna("bulk")
            blank_type = self.core_df["type"].astype(str).str.strip().eq("")
            self.core_df.loc[blank_type, "type"] = "bulk"
        self.definitions_df = pd.read_csv(self.definitions_csv)
        self.staged_df = pd.DataFrame()
        self.staged_definitions = pd.DataFrame()
        self.last_report = None

    def stage(self, new_rows: pd.DataFrame | str | Path, *,
              new_definitions: pd.DataFrame | str | Path | None = None,
              allow_new_variables: bool = True):
        """Stage records and optional variable definitions without writing files."""
        if isinstance(new_rows, (str, Path)):
            proposed = pd.read_csv(new_rows)
        else:
            proposed = new_rows.copy()
        # A missing or blank type is interpreted as a bulk composition.
        if "type" not in proposed.columns:
            proposed.insert(0, "type", "bulk")
        else:
            proposed["type"] = proposed["type"].fillna("bulk")
            blank_type = proposed["type"].astype(str).str.strip().eq("")
            proposed.loc[blank_type, "type"] = "bulk"
        self.staged_df = proposed
        self.allow_new_variables = allow_new_variables

        if new_definitions is None:
            self.staged_definitions = pd.DataFrame(
                columns=["variable", "category", "unit", "description"]
            )
        elif isinstance(new_definitions, (str, Path)):
            self.staged_definitions = pd.read_csv(new_definitions)
        else:
            self.staged_definitions = new_definitions.copy()
        return self.validate()

    def validate(self) -> ValidationReport:
        report = ValidationReport()
        required = list(IDENTIFIER_COLUMNS)

        for label, frame in (("core database", self.core_df),
                             ("staged data", self.staged_df)):
            missing = [c for c in required if c not in frame.columns]
            if missing:
                report.errors.append(f"{label} missing required columns: {missing}")

        if report.errors:
            self.last_report = report
            return report

        # Ensure identifiers are populated and unique within proposed records.
        for col in required:
            if self.staged_df[col].isna().any() or self.staged_df[col].astype(str).str.strip().eq("").any():
                report.errors.append(f"Staged identifier {col!r} contains missing/blank values.")

        staged_dupes = self.staged_df.duplicated(required, keep=False)
        if staged_dupes.any():
            report.duplicate_records = self.staged_df.loc[staged_dupes, required].to_dict("records")
            report.errors.append("Staged data contains duplicate type-name-reference triplets.")

        existing_keys = set(map(tuple, self.core_df[required].astype(str).to_numpy()))
        proposed_keys = set(map(tuple, self.staged_df[required].astype(str).to_numpy()))
        collisions = existing_keys.intersection(proposed_keys)
        if collisions:
            report.errors.append(
                "Records already exist in core database: "
                + repr(sorted(collisions))
            )

        core_variables = [c for c in self.core_df.columns if c not in required
                          and (self.metadata_columns is None or c not in self.metadata_columns)]
        staged_variables = [c for c in self.staged_df.columns if c not in required
                            and (self.metadata_columns is None or c not in self.metadata_columns)]
        report.new_variables = sorted(set(staged_variables) - set(core_variables))
        if report.new_variables and not getattr(self, "allow_new_variables", True):
            report.errors.append(f"New variables are not allowed: {report.new_variables}")

        # Existing variable definitions are authoritative; additions need definitions.
        if "variable" not in self.definitions_df.columns:
            report.errors.append("Variable definitions CSV must contain a 'variable' column.")
            defined = set()
        else:
            defined = set(self.definitions_df["variable"].dropna().astype(str))

        proposed_defs = self.staged_definitions
        if not proposed_defs.empty:
            if "variable" not in proposed_defs.columns:
                report.errors.append("Staged variable definitions require a 'variable' column.")
            else:
                if proposed_defs["variable"].isna().any() or proposed_defs["variable"].duplicated().any():
                    report.errors.append("Staged variable definitions contain missing or duplicate names.")
                overlap = defined.intersection(set(proposed_defs["variable"].dropna().astype(str)))
                if overlap:
                    report.errors.append(f"Definitions already exist for: {sorted(overlap)}")
                defined |= set(proposed_defs["variable"].dropna().astype(str))

        report.missing_definitions = sorted(set(report.new_variables) - defined)
        if report.missing_definitions:
            report.errors.append(
                "New variables need definitions before commit: "
                + ", ".join(report.missing_definitions)
            )

        # Validate numeric composition columns, excluding identifiers and explicitly declared metadata.
        metadata = set(self.metadata_columns or [])
        for col in staged_variables:
            if col not in metadata:
                try:
                    pd.to_numeric(self.staged_df[col], errors="raise")
                except (TypeError, ValueError):
                    report.errors.append(
                        f"Staged column {col!r} is not numeric. "
                        "Declare it as metadata or correct the values."
                    )

        # Existing columns not supplied in staged records are allowed and become NaN.
        report.summary = {
            "staged_records": len(self.staged_df),
            "core_records": len(self.core_df),
            "new_variables": len(report.new_variables),
            "staged_definitions": len(self.staged_definitions),
        }
        self.last_report = report
        return report

    def preview(self) -> pd.DataFrame:
        """Return the proposed combined table in memory; no files are written."""
        if self.staged_df.empty:
            return self.core_df.copy()
        return pd.concat([self.core_df, self.staged_df], ignore_index=True, sort=False)

    def _backup(self) -> list[Path]:
        self.backup_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        backups = []
        for source in (self.database_csv, self.definitions_csv):
            destination = self.backup_dir / f"{source.stem}_{stamp}{source.suffix}.bak"
            shutil.copy2(source, destination)
            backups.append(destination)
        return backups

    def commit(self) -> list[Path]:
        """Validate, back up both core CSVs, then atomically replace them."""
        report = self.validate()
        if not report.is_valid:
            raise ValueError("Update rejected; validation failed. Inspect updater.last_report.")

        combined = self.preview()
        # Ensure any new columns in staged data are reflected in definitions.
        definitions = pd.concat(
            [self.definitions_df, self.staged_definitions],
            ignore_index=True, sort=False
        )
        for col in ("category", "unit", "description"):
            if col not in definitions.columns:
                definitions[col] = pd.NA
        definitions = definitions[["variable", "category", "unit", "description"]]
        if definitions["variable"].duplicated().any():
            raise ValueError("Variable definitions would contain duplicate entries.")

        backups = self._backup()
        db_tmp = self.database_csv.with_suffix(self.database_csv.suffix + ".tmp")
        defs_tmp = self.definitions_csv.with_suffix(self.definitions_csv.suffix + ".tmp")
        try:
            combined.to_csv(db_tmp, index=False)
            definitions.to_csv(defs_tmp, index=False)
            # Replace only after both temporary files have been written successfully.
            db_tmp.replace(self.database_csv)
            defs_tmp.replace(self.definitions_csv)
        except Exception:
            # Restore both originals from the backups if a replacement failed.
            # The two CSVs cannot be atomically swapped as a pair on ordinary
            # filesystems, so this rollback protects against a partial commit.
            shutil.copy2(backups[0], self.database_csv)
            shutil.copy2(backups[1], self.definitions_csv)
            db_tmp.unlink(missing_ok=True)
            defs_tmp.unlink(missing_ok=True)
            raise

        self.core_df = combined
        self.definitions_df = definitions
        self.staged_df = pd.DataFrame()
        self.staged_definitions = pd.DataFrame()
        self.last_report = None
        return backups
