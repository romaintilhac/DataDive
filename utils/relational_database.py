"""Flexible GeoPackage schema for hierarchical geoscience data."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sqlite3
import uuid

import numpy as np
import pandas as pd


DATABASE_FORMAT_VERSION = 2
DATA_TABLE = "dd_data"
DATA_INDEX_TABLE = "dd_data_index"
ENTITY_TABLE = "dd_entities"
LEVEL_TABLE = "dd_levels"
FIELD_TABLE = "dd_field_definitions"
INTERNAL_DATA_COLUMNS = {"id", "uid", "parent_entity_id", "source", "created_at"}


@contextmanager
def connect(path: str | Path):
    connection = sqlite3.connect(str(path), timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        yield connection
    finally:
        connection.close()


def _quote(identifier: str) -> str:
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", identifier):
        raise ValueError(f"Unsafe SQL identifier: {identifier!r}")
    return f'"{identifier}"'


def _quote_label(label: str) -> str:
    """Quote a display label used only as a SQL result alias."""
    return '"' + str(label).replace('"', '""') + '"'


def _safe_key(label: str) -> str:
    key = re.sub(r"[^A-Za-z0-9_]+", "_", str(label).strip()).strip("_").lower()
    if not key or key[0].isdigit():
        key = f"field_{key}"
    return f"f_{key}"


def _sqlite_value(value):
    if value is None or pd.isna(value):
        return None
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (np.bool_, bool)):
        return int(value)
    return str(value)


def _sql_type(series: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(series):
        return "INTEGER"
    if pd.api.types.is_integer_dtype(series):
        return "INTEGER"
    if pd.api.types.is_numeric_dtype(series):
        return "REAL"
    return "TEXT"


def _register_attributes_table(connection, table_name: str, description: str):
    connection.execute(
        "INSERT OR REPLACE INTO gpkg_contents(table_name,data_type,identifier,description,srs_id) VALUES (?, 'attributes', ?, ?, NULL)",
        (table_name, table_name, description),
    )


def _manifest(connection):
    levels = [dict(row) for row in connection.execute("SELECT id,level_key,label,position,table_name FROM dd_levels ORDER BY position")]
    fields = [dict(row) for row in connection.execute("SELECT scope,level_id,field_key,label,ordinal,data_type FROM dd_field_definitions ORDER BY scope,level_id,ordinal")]
    return json.dumps({"format": "DataDive relational GeoPackage", "format_version": DATABASE_FORMAT_VERSION, "levels": levels, "fields": fields}, ensure_ascii=False, sort_keys=True)


def _save_manifest(connection):
    connection.execute("INSERT OR REPLACE INTO datadive_metadata(key,value) VALUES ('manifest_json', ?)", (_manifest(connection),))


def create_database(path: str | Path, title: str = "My geoscience database", levels: list[str] | None = None):
    """Create a portable database; each supplied level is optional/configurable."""
    levels = [str(label).strip() for label in (levels or []) if str(label).strip()]
    with connect(path) as connection:
        connection.executescript("""
            PRAGMA application_id = 1196444487;
            PRAGMA user_version = 10300;
            CREATE TABLE gpkg_spatial_ref_sys (
                srs_name TEXT NOT NULL, srs_id INTEGER NOT NULL PRIMARY KEY,
                organization TEXT NOT NULL, organization_coordsys_id INTEGER NOT NULL,
                definition TEXT NOT NULL, description TEXT);
            CREATE TABLE gpkg_contents (
                table_name TEXT NOT NULL PRIMARY KEY,
                data_type TEXT NOT NULL CHECK(data_type IN ('features','tiles','attributes','2d-gridded-coverage')),
                identifier TEXT UNIQUE, description TEXT DEFAULT '',
                last_change DATETIME NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
                min_x DOUBLE, min_y DOUBLE, max_x DOUBLE, max_y DOUBLE, srs_id INTEGER,
                FOREIGN KEY (srs_id) REFERENCES gpkg_spatial_ref_sys(srs_id));
            CREATE TABLE gpkg_extensions (
                table_name TEXT, column_name TEXT, extension_name TEXT NOT NULL,
                definition TEXT NOT NULL, scope TEXT NOT NULL,
                UNIQUE (table_name, column_name, extension_name));
            INSERT INTO gpkg_spatial_ref_sys VALUES
                ('Undefined Cartesian', -1, 'NONE', -1, 'undefined', 'undefined cartesian coordinate reference system'),
                ('Undefined Geographic', 0, 'NONE', 0, 'undefined', 'undefined geographic coordinate reference system'),
                ('WGS 84 geodetic', 4326, 'EPSG', 4326,
                 'GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]]',
                 'longitude/latitude coordinates in decimal degrees');
            CREATE TABLE datadive_metadata (id INTEGER PRIMARY KEY AUTOINCREMENT, key TEXT NOT NULL UNIQUE, value TEXT NOT NULL);
            CREATE TABLE dd_levels (
                id INTEGER PRIMARY KEY AUTOINCREMENT, level_key TEXT NOT NULL UNIQUE,
                label TEXT NOT NULL, position INTEGER NOT NULL UNIQUE, table_name TEXT NOT NULL UNIQUE);
            CREATE TABLE dd_entities (
                id INTEGER PRIMARY KEY AUTOINCREMENT, uid TEXT NOT NULL UNIQUE,
                level_id INTEGER NOT NULL REFERENCES dd_levels(id),
                parent_id INTEGER REFERENCES dd_entities(id),
                display_name TEXT NOT NULL, source TEXT, created_at TEXT NOT NULL);
            CREATE TABLE dd_field_definitions (
                id INTEGER PRIMARY KEY AUTOINCREMENT, scope TEXT NOT NULL,
                level_id INTEGER NOT NULL DEFAULT 0, field_key TEXT NOT NULL,
                label TEXT NOT NULL, ordinal INTEGER NOT NULL, data_type TEXT NOT NULL,
                UNIQUE(scope, level_id, field_key), UNIQUE(scope, level_id, label));
            CREATE TABLE dd_data_index (
                id INTEGER PRIMARY KEY AUTOINCREMENT, uid TEXT NOT NULL UNIQUE,
                parent_entity_id INTEGER REFERENCES dd_entities(id),
                source TEXT, created_at TEXT NOT NULL);
            CREATE TABLE dd_data (id INTEGER PRIMARY KEY REFERENCES dd_data_index(id));
        """)
        connection.execute("INSERT INTO datadive_metadata(key,value) VALUES ('format_version',?)", (str(DATABASE_FORMAT_VERSION),))
        connection.execute("INSERT INTO datadive_metadata(key,value) VALUES ('title',?)", (title.strip() or "My geoscience database",))
        for table, description in [
            ("datadive_metadata", "DataDive database metadata and JSON schema manifest"),
            (LEVEL_TABLE, "User-configured hierarchy levels"),
            (ENTITY_TABLE, "Stable entity IDs and parent links"),
            (FIELD_TABLE, "Labels and types for imported columns"),
            (DATA_INDEX_TABLE, "IDs and optional parent links for analysis data rows"),
            (DATA_TABLE, "Imported analysis data values"),
        ]:
            _register_attributes_table(connection, table, description)
        for position, label in enumerate(levels):
            level_key = f"level_{position + 1}"
            table_name = f"dd_entity_values_{position + 1}"
            cursor = connection.execute(
                "INSERT INTO dd_levels(level_key,label,position,table_name) VALUES (?,?,?,?)",
                (level_key, label, position, table_name),
            )
            connection.execute(
                f"CREATE TABLE {_quote(table_name)} (id INTEGER PRIMARY KEY REFERENCES dd_entities(id))"
            )
            _register_attributes_table(connection, table_name, f"Attributes for {label}")
        _save_manifest(connection)
        connection.commit()


def validate_database(path: str | Path) -> tuple[bool, str]:
    try:
        with connect(path) as connection:
            tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if not {"gpkg_contents", "datadive_metadata", LEVEL_TABLE, ENTITY_TABLE, DATA_TABLE}.issubset(tables):
                return False, "This file is not a flexible DataDive GeoPackage database."
            version = connection.execute("SELECT value FROM datadive_metadata WHERE key='format_version'").fetchone()
            if not version or int(version[0]) != DATABASE_FORMAT_VERSION:
                return False, "This database uses an older or unsupported schema. Create a new database with the flexible hierarchy format."
        return True, ""
    except (sqlite3.Error, ValueError, OSError) as exc:
        return False, f"Could not open this database: {exc}"


def migrate_v1_database(source_path: str | Path, destination_path: str | Path) -> bool:
    """Convert the first DataDive relational schema while retaining its records."""
    try:
        with connect(source_path) as source:
            version_row = source.execute("SELECT value FROM datadive_metadata WHERE key='format_version'").fetchone()
            tables = {row[0] for row in source.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            required = {"locality", "sample", "material", "analysis", "measurement"}
            if not version_row or version_row[0] != "1" or not required.issubset(tables):
                return False
            old_title = source.execute("SELECT value FROM datadive_metadata WHERE key='title'").fetchone()
            title = old_title[0] if old_title else "Migrated DataDive database"
            legacy = {
                table: pd.read_sql_query(f"SELECT * FROM {table} ORDER BY id", source)
                for table in ("locality", "sample", "material", "analysis", "measurement")
            }
        configured = ["Locality", "Sample index", "Material", "Analytical run"]
        create_database(destination_path, title, configured)
        target_levels = levels(destination_path)
        old_to_new = {}
        parent_columns = {"locality": None, "sample": "locality_id", "material": "sample_id", "analysis": "material_id"}
        name_columns = {"locality": "name", "sample": "sample_name", "material": "name", "analysis": "method"}
        old_tables = ["locality", "sample", "material", "analysis"]
        with connect(destination_path) as target:
            for position, old_table in enumerate(old_tables):
                old_frame = legacy[old_table]
                level = target_levels[position]
                fk_column = parent_columns[old_table]
                omitted = {"id", "uid", "created_at"} | ({fk_column} if fk_column else set())
                attributes = old_frame[[column for column in old_frame.columns if column not in omitted]].copy()
                attr_fields = _ensure_columns(target, level["table_name"], "entity", level["id"], attributes)
                old_parent_ids = old_frame[fk_column].tolist() if fk_column else [None] * len(old_frame)
                new_ids = {}
                for (_, row), old_parent in zip(old_frame.iterrows(), old_parent_ids):
                    parent_id = old_to_new[old_tables[position - 1]].get(old_parent) if position else None
                    cursor = target.execute(
                        "INSERT INTO dd_entities(uid,level_id,parent_id,display_name,source,created_at) VALUES (?,?,?,?,?,?)",
                        (str(row.get("uid")) if pd.notna(row.get("uid")) else str(uuid.uuid4()), level["id"], parent_id, str(row[name_columns[old_table]] or "Unnamed"), row.get("source"), str(row.get("created_at") or datetime.now(timezone.utc).isoformat(timespec="seconds"))),
                    )
                    new_id = cursor.lastrowid
                    values, columns = [new_id], ["id"]
                    for field in attr_fields:
                        columns.append(field["field_key"])
                        values.append(_sqlite_value(row.get(field["label"])))
                    target.execute(
                        f"INSERT INTO {_quote(level['table_name'])} ({','.join(_quote(col) for col in columns)}) VALUES ({','.join('?' for _ in columns)})",
                        values,
                    )
                    new_ids[row["id"]] = new_id
                old_to_new[old_table] = new_ids
            measurements = legacy["measurement"]
            attributes = measurements[[column for column in measurements.columns if column not in {"id", "uid", "analysis_id", "created_at"}]].copy()
            data_fields = _ensure_columns(target, DATA_TABLE, "data", 0, attributes)
            for _, row in measurements.iterrows():
                cursor = target.execute(
                    "INSERT INTO dd_data_index(uid,parent_entity_id,source,created_at) VALUES (?,?,?,?)",
                    (str(row.get("uid")) if pd.notna(row.get("uid")) else str(uuid.uuid4()), old_to_new["analysis"].get(row["analysis_id"]), row.get("source"), str(row.get("created_at") or datetime.now(timezone.utc).isoformat(timespec="seconds"))),
                )
                data_id = cursor.lastrowid
                values, columns = [data_id], ["id"]
                for field in data_fields:
                    columns.append(field["field_key"])
                    values.append(_sqlite_value(row.get(field["label"])))
                target.execute(
                    f"INSERT INTO dd_data ({','.join(_quote(col) for col in columns)}) VALUES ({','.join('?' for _ in columns)})",
                    values,
                )
            _save_manifest(target)
            target.commit()
        return True
    except (sqlite3.Error, KeyError, ValueError, TypeError):
        Path(destination_path).unlink(missing_ok=True)
        return False


def levels(path: str | Path) -> list[dict]:
    with connect(path) as connection:
        return [dict(row) for row in connection.execute("SELECT * FROM dd_levels ORDER BY position")]


def update_level(path: str | Path, level_id: int, label: str) -> None:
    label = label.strip()
    if not label:
        raise ValueError("Enter a name for this level.")
    with connect(path) as connection:
        duplicate = connection.execute(
            "SELECT id FROM dd_levels WHERE lower(label)=lower(?) AND id<>?",
            (label, int(level_id)),
        ).fetchone()
        if duplicate:
            raise ValueError("Each level needs a unique name.")
        connection.execute("UPDATE dd_levels SET label=? WHERE id=?", (label, int(level_id)))
        _save_manifest(connection)
        connection.commit()


def add_level(path: str | Path, label: str, position: int | None = None) -> None:
    label = label.strip()
    if not label:
        raise ValueError("Enter a name for the new level.")
    with connect(path) as connection:
        if connection.execute("SELECT 1 FROM dd_levels WHERE lower(label)=lower(?)", (label,)).fetchone():
            raise ValueError("Each level needs a unique name.")
        total = connection.execute("SELECT COUNT(*) FROM dd_levels").fetchone()[0]
        insert_at = total if position is None else int(position)
        if insert_at < 0 or insert_at > total:
            raise ValueError("Choose a valid position in the hierarchy.")
        connection.execute("UPDATE dd_levels SET position=-position-1 WHERE position>=?", (insert_at,))
        connection.execute("UPDATE dd_levels SET position=-position WHERE position<0")
        cursor = connection.execute(
            "INSERT INTO dd_levels(level_key,label,position,table_name) VALUES (?,?,?,?)",
            (f"level_{uuid.uuid4().hex}", label, insert_at, "pending"),
        )
        level_id = cursor.lastrowid
        table_name = f"dd_entity_values_{level_id}"
        connection.execute("UPDATE dd_levels SET table_name=? WHERE id=?", (table_name, level_id))
        connection.execute(f"CREATE TABLE {_quote(table_name)} (id INTEGER PRIMARY KEY REFERENCES dd_entities(id))")
        _register_attributes_table(connection, table_name, f"Attributes for {label}")
        _save_manifest(connection)
        connection.commit()


def remove_empty_level(path: str | Path, level_id: int) -> None:
    with connect(path) as connection:
        row = connection.execute("SELECT position,table_name,label FROM dd_levels WHERE id=?", (int(level_id),)).fetchone()
        if not row:
            raise ValueError("This hierarchy level no longer exists.")
        count = connection.execute("SELECT COUNT(*) FROM dd_entities WHERE level_id=?", (int(level_id),)).fetchone()[0]
        if count:
            raise ValueError(f"Cannot remove {row['label']}: it contains {count:,} records. Reassign or delete those records first.")
        position = row["position"]
        connection.execute("DELETE FROM dd_field_definitions WHERE scope='entity' AND level_id=?", (int(level_id),))
        connection.execute("DELETE FROM dd_levels WHERE id=?", (int(level_id),))
        connection.execute("DELETE FROM gpkg_contents WHERE table_name=?", (row["table_name"],))
        connection.execute(f"DROP TABLE {_quote(row['table_name'])}")
        connection.execute("UPDATE dd_levels SET position=-position-1 WHERE position>?", (position,))
        connection.execute("UPDATE dd_levels SET position=-position-2 WHERE position<0")
        _save_manifest(connection)
        connection.commit()


def counts(path: str | Path) -> tuple[dict[int, int], int]:
    with connect(path) as connection:
        level_counts = {
            row["id"]: connection.execute("SELECT COUNT(*) FROM dd_entities WHERE level_id=?", (row["id"],)).fetchone()[0]
            for row in connection.execute("SELECT id FROM dd_levels ORDER BY position")
        }
        data_count = connection.execute("SELECT COUNT(*) FROM dd_data_index").fetchone()[0]
    return level_counts, data_count


def _field_definitions(connection, scope: str, level_id: int = 0) -> list[dict]:
    return [dict(row) for row in connection.execute(
        "SELECT field_key,label,ordinal,data_type FROM dd_field_definitions WHERE scope=? AND level_id=? ORDER BY ordinal",
        (scope, level_id),
    )]


def _ensure_columns(connection, table_name: str, scope: str, level_id: int, frame: pd.DataFrame):
    existing = _field_definitions(connection, scope, level_id)
    by_label = {item["label"]: item for item in existing}
    used = {item["field_key"] for item in existing}
    fields = []
    for ordinal, label_value in enumerate(frame.columns):
        label = str(label_value)
        if label in by_label:
            fields.append(by_label[label])
            continue
        base = _safe_key(label)
        key, suffix = base, 2
        while key in used or key in INTERNAL_DATA_COLUMNS:
            key, suffix = f"{base}_{suffix}", suffix + 1
        used.add(key)
        data_type = _sql_type(frame[label_value])
        connection.execute(f"ALTER TABLE {_quote(table_name)} ADD COLUMN {_quote(key)} {data_type}")
        connection.execute(
            "INSERT INTO dd_field_definitions(scope,level_id,field_key,label,ordinal,data_type) VALUES (?,?,?,?,?,?)",
            (scope, level_id, key, label, ordinal, data_type),
        )
        fields.append({"field_key": key, "label": label, "ordinal": ordinal, "data_type": data_type})
    return fields


def _resolve_parent(connection, parent_level_id: int, value):
    if pd.isna(value) or not str(value).strip():
        return None, "parent value is blank"
    text = str(value).strip()
    id_text = text
    try:
        numeric_id = float(text)
        if np.isfinite(numeric_id) and numeric_id.is_integer():
            id_text = str(int(numeric_id))
    except ValueError:
        pass
    rows = connection.execute(
        "SELECT e.id FROM dd_entities e WHERE e.level_id=? AND "
        "(lower(e.display_name)=lower(?) OR CAST(e.id AS TEXT)=? OR e.uid=?)",
        (parent_level_id, text, id_text, text),
    ).fetchall()
    if len(rows) == 1:
        return rows[0]["id"], None
    return None, "parent was not found" if not rows else "parent name is ambiguous; use its database ID or UUID"


def import_entities(path: str | Path, level: dict, frame: pd.DataFrame, *, name_column: str, parent_column: str | None, selected_columns: list[str], source_name: str = "", update_matching: bool = False) -> tuple[int, list[str]]:
    if name_column not in frame.columns:
        return 0, ["Choose a CSV column for the record name or index."]
    all_levels = levels(path)
    previous = next((item for item in all_levels if item["position"] == level["position"] - 1), None)
    if previous and parent_column not in frame.columns:
        return 0, [f"Choose a CSV column that identifies its parent {previous['label']} record."]
    chosen = [column for column in selected_columns if column in frame.columns]
    attrs = frame[chosen].copy()
    with connect(path) as connection:
        errors, resolved = [], []
        for row_offset, (_, row) in enumerate(frame.iterrows(), start=2):
            display_name = row[name_column]
            if pd.isna(display_name) or not str(display_name).strip():
                errors.append(f"Row {row_offset}: record name is blank.")
                continue
            parent_id = None
            if previous:
                parent_id, problem = _resolve_parent(connection, previous["id"], row[parent_column])
                if problem:
                    errors.append(f"Row {row_offset}: {problem} ({row[parent_column]!r}).")
                    continue
            resolved.append((row_offset, row, str(display_name).strip(), parent_id))
        if errors:
            return 0, errors
        attr_fields = _ensure_columns(connection, level["table_name"], "entity", level["id"], attrs)
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        processed = 0
        for row_offset, row, display_name, parent_id in resolved:
            if update_matching:
                matches = connection.execute(
                    "SELECT id FROM dd_entities WHERE level_id=? AND parent_id IS ? AND lower(display_name)=lower(?)",
                    (level["id"], parent_id, display_name),
                ).fetchall()
                if len(matches) > 1:
                    errors.append(f"Row {row_offset}: multiple records match {display_name!r}; resolve duplicates before updating.")
                    continue
                if matches:
                    entity_id = matches[0]["id"]
                    updates = {
                        field["field_key"]: _sqlite_value(row.get(field["label"]))
                        for field in attr_fields
                        if _sqlite_value(row.get(field["label"])) is not None
                    }
                    if updates:
                        connection.execute(
                            f"UPDATE {_quote(level['table_name'])} SET {', '.join(f'{_quote(key)}=?' for key in updates)} WHERE id=?",
                            [*updates.values(), entity_id],
                        )
                    processed += 1
                    continue
            cursor = connection.execute(
                "INSERT INTO dd_entities(uid,level_id,parent_id,display_name,source,created_at) VALUES (?,?,?,?,?,?)",
                (str(uuid.uuid4()), level["id"], parent_id, display_name, source_name, now),
            )
            entity_id = cursor.lastrowid
            values = [entity_id]
            columns = ["id"]
            for field in attr_fields:
                columns.append(field["field_key"])
                values.append(_sqlite_value(row.get(field["label"])))
            connection.execute(
                f"INSERT INTO {_quote(level['table_name'])} ({','.join(_quote(col) for col in columns)}) VALUES ({','.join('?' for _ in columns)})",
                values,
            )
            processed += 1
        if errors:
            connection.rollback()
            return 0, errors
        _save_manifest(connection)
        connection.commit()
    return processed, []


def import_data(path: str | Path, frame: pd.DataFrame, *, parent_column: str | None, selected_columns: list[str], source_name: str = "", update_matching: bool = False, match_columns: list[str] | None = None) -> tuple[int, list[str]]:
    available_levels = levels(path)
    terminal = available_levels[-1] if available_levels else None
    if terminal and (parent_column not in frame.columns):
        return 0, [f"Choose a CSV column that identifies the parent {terminal['label']} record."]
    chosen = [column for column in selected_columns if column in frame.columns and column != parent_column]
    match_columns = [column for column in (match_columns or []) if column in chosen]
    if update_matching and not match_columns:
        return 0, ["Choose one or more data fields that uniquely identify each existing row to update."]
    with connect(path) as connection:
        resolved, errors = [], []
        for row_offset, (_, row) in enumerate(frame.iterrows(), start=2):
            parent_id = None
            if terminal:
                parent_id, problem = _resolve_parent(connection, terminal["id"], row[parent_column])
                if problem:
                    errors.append(f"Row {row_offset}: {problem} ({row[parent_column]!r}).")
                    continue
            resolved.append((row, parent_id))
        if errors:
            return 0, errors
        data_frame = frame[chosen].copy()
        fields = _ensure_columns(connection, DATA_TABLE, "data", 0, data_frame)
        field_by_label = {field["label"]: field for field in fields}
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        processed = 0
        for row, parent_id in resolved:
            if update_matching:
                key_values = {column: _sqlite_value(row.get(column)) for column in match_columns}
                if any(value is None for value in key_values.values()):
                    errors.append("A row has a blank match-key value; no rows were changed.")
                    continue
                where = ["parent_entity_id IS ?"]
                params = [parent_id]
                for label, value in key_values.items():
                    where.append(f"d.{_quote(field_by_label[label]['field_key'])} IS ?")
                    params.append(value)
                matches = connection.execute(
                    "SELECT i.id FROM dd_data_index i JOIN dd_data d ON d.id=i.id WHERE " + " AND ".join(where),
                    params,
                ).fetchall()
                if len(matches) > 1:
                    errors.append("A match key identifies multiple existing data rows; no rows were changed.")
                    continue
                if matches:
                    data_id = matches[0]["id"]
                    updates = {
                        field["field_key"]: _sqlite_value(row.get(field["label"]))
                        for field in fields
                        if _sqlite_value(row.get(field["label"])) is not None
                    }
                    if updates:
                        connection.execute(
                            f"UPDATE dd_data SET {', '.join(f'{_quote(key)}=?' for key in updates)} WHERE id=?",
                            [*updates.values(), data_id],
                        )
                    processed += 1
                    continue
            cursor = connection.execute(
                "INSERT INTO dd_data_index(uid,parent_entity_id,source,created_at) VALUES (?,?,?,?)",
                (str(uuid.uuid4()), parent_id, source_name, now),
            )
            data_id = cursor.lastrowid
            columns = ["id"]
            values = [data_id]
            for field in fields:
                columns.append(field["field_key"])
                values.append(_sqlite_value(row.get(field["label"])))
            connection.execute(
                f"INSERT INTO dd_data ({','.join(_quote(col) for col in columns)}) VALUES ({','.join('?' for _ in columns)})",
                values,
            )
            processed += 1
        if errors:
            connection.rollback()
            return 0, errors
        _save_manifest(connection)
        connection.commit()
    return processed, []


def entity_frame(
    path: str | Path,
    level: dict,
    limit: int | None = 200,
    *,
    parent_id: int | None = None,
    parent_ids: list[int] | None = None,
    root_only: bool = False,
) -> pd.DataFrame:
    with connect(path) as connection:
        fields = _field_definitions(connection, "entity", level["id"])
        selections = [f"a.{_quote(item['field_key'])} AS {_quote_label('Attributes · ' + item['label'])}" for item in fields]
        query = "SELECT e.id, e.uid, e.parent_id, e.display_name, e.source, e.created_at"
        if selections:
            query += ", " + ", ".join(selections)
        query += f" FROM dd_entities e LEFT JOIN {_quote(level['table_name'])} a ON a.id=e.id WHERE e.level_id=?"
        params = [level["id"]]
        if root_only:
            query += " AND e.parent_id IS NULL"
        elif parent_ids is not None:
            if not parent_ids:
                return pd.DataFrame()
            safe_parent_ids = ",".join(str(int(value)) for value in parent_ids)
            query += f" AND e.parent_id IN ({safe_parent_ids})"
        elif parent_id is not None:
            query += " AND e.parent_id=?"
            params.append(int(parent_id))
        query += " ORDER BY e.id DESC"
        if limit is not None:
            query += " LIMIT ?"
            params.append(limit)
        return pd.read_sql_query(query, connection, params=params)


def all_entities_frame(path: str | Path) -> pd.DataFrame:
    """Return every entity and its dynamic attributes for parent-chain joins."""
    records = []
    for level in levels(path):
        frame = entity_frame(path, level, limit=None)
        if frame.empty:
            continue
        frame = frame.rename(columns={
            "Attributes · " + field["label"]: f"Level {level['position'] + 1} · {level['label']} · {field['label']}"
            for field in _field_definitions_for_level(path, level["id"])
        })
        frame["level_id"] = level["id"]
        frame["level_label"] = level["label"]
        frame["level_position"] = level["position"]
        records.append(frame)
    return pd.concat(records, ignore_index=True, sort=False) if records else pd.DataFrame()


def _field_definitions_for_level(path: str | Path, level_id: int) -> list[dict]:
    with connect(path) as connection:
        return _field_definitions(connection, "entity", level_id)


def data_frame(path: str | Path, limit: int | None = 200) -> pd.DataFrame:
    with connect(path) as connection:
        fields = _field_definitions(connection, "data", 0)
        selections = [f"d.{_quote(item['field_key'])} AS {_quote_label('Data · ' + item['label'])}" for item in fields]
        query = "SELECT i.id, i.uid, i.parent_entity_id, i.source, i.created_at"
        if selections:
            query += ", " + ", ".join(selections)
        query += " FROM dd_data_index i LEFT JOIN dd_data d ON d.id=i.id ORDER BY i.id DESC"
        if limit is not None:
            query += " LIMIT ?"
            return pd.read_sql_query(query, connection, params=(limit,))
        return pd.read_sql_query(query, connection)


def update_entity(path: str | Path, level: dict, entity_id: int, display_name: str, values: dict, parent_id: int | None = None):
    with connect(path) as connection:
        definitions = _field_definitions(connection, "entity", level["id"])
        by_label = {item["label"]: item for item in definitions}
        updates = {
            by_label[label.removeprefix("Attributes · ")]["field_key"]: _sqlite_value(value)
            for label, value in values.items()
            if label.removeprefix("Attributes · ") in by_label
        }
        connection.execute(
            "UPDATE dd_entities SET display_name=?, parent_id=? WHERE id=?",
            (display_name.strip(), parent_id, int(entity_id)),
        )
        if updates:
            connection.execute(
                f"UPDATE {_quote(level['table_name'])} SET {', '.join(f'{_quote(key)} = ?' for key in updates)} WHERE id=?",
                [*updates.values(), int(entity_id)],
            )
        connection.commit()


def delete_entity(path: str | Path, level: dict, entity_id: int):
    with connect(path) as connection:
        connection.execute(f"DELETE FROM {_quote(level['table_name'])} WHERE id=?", (int(entity_id),))
        connection.execute("DELETE FROM dd_entities WHERE id=? AND level_id=?", (int(entity_id), level["id"]))
        connection.commit()


def update_data_row(path: str | Path, row_id: int, values: dict):
    with connect(path) as connection:
        definitions = _field_definitions(connection, "data", 0)
        by_label = {item["label"]: item for item in definitions}
        updates = {
            by_label[label.removeprefix("Data · ")]["field_key"]: _sqlite_value(value)
            for label, value in values.items()
            if label.removeprefix("Data · ") in by_label
        }
        if updates:
            connection.execute(
                f"UPDATE dd_data SET {', '.join(f'{_quote(key)} = ?' for key in updates)} WHERE id=?",
                [*updates.values(), int(row_id)],
            )
        connection.commit()


def delete_data_row(path: str | Path, row_id: int):
    with connect(path) as connection:
        connection.execute("DELETE FROM dd_data WHERE id=?", (int(row_id),))
        connection.execute("DELETE FROM dd_data_index WHERE id=?", (int(row_id),))
        connection.commit()


def analysis_field_options(path: str | Path) -> list[dict]:
    options = []
    with connect(path) as connection:
        for field in _field_definitions(connection, "data", 0):
            options.append({"key": f"data::{field['field_key']}", "label": f"Data · {field['label']}", "scope": "data"})
        configured = levels(path)
        for level in reversed(configured):
            prefix = f"Level {level['position'] + 1} · {level['label']}"
            options.append({"key": f"name::{level['id']}", "label": f"{prefix} · record name", "scope": "name", "level_id": level["id"]})
            for field in _field_definitions(connection, "entity", level["id"]):
                options.append({"key": f"entity::{level['id']}::{field['field_key']}", "label": f"{prefix} · {field['label']}", "scope": "entity", "level_id": level["id"], "field_key": field["field_key"]})
    return options


def analysis_frame(path: str | Path, selected_keys: list[str] | None = None) -> pd.DataFrame:
    selected_keys = set(selected_keys or [])
    base = data_frame(path, limit=None)
    if base.empty:
        return base
    options = analysis_field_options(path)
    output = base.drop(columns=["uid", "created_at"], errors="ignore").copy()
    entity_records = all_entities_frame(path)
    current_ids = output["parent_entity_id"] if "parent_entity_id" in output else pd.Series([None] * len(output))
    if not entity_records.empty:
        lookup = entity_records.set_index("id")
        for option in options:
            if option["key"] not in selected_keys or option["scope"] == "data":
                continue
            level_id = option["level_id"]
            current_at_level = current_ids.map(lookup["level_id"]) == level_id
            if option["scope"] == "name":
                values = current_ids.map(lookup["display_name"])
            else:
                values = current_ids.map(lookup[option["label"]]) if option["label"] in lookup.columns else pd.Series([None] * len(output), index=output.index)
            output[option["label"]] = values.where(current_at_level)
        # Follow stored parent links rather than assuming every row currently
        # uses the last configured level. This preserves old links when levels
        # are inserted into an existing hierarchy.
        for _ in range(max(1, len(levels(path)))):
            current_ids = current_ids.map(lookup["parent_id"])
            # Populate ancestor fields reached after this hop.
            for option in options:
                if option["key"] not in selected_keys or option["scope"] == "data":
                    continue
                level_id = option["level_id"]
                current_at_level = current_ids.map(lookup["level_id"]) == level_id
                if option["scope"] == "name":
                    values = current_ids.map(lookup["display_name"])
                else:
                    values = current_ids.map(lookup[option["label"]]) if option["label"] in lookup.columns else pd.Series([None] * len(output), index=output.index)
                output[option["label"]] = output[option["label"]].fillna(values.where(current_at_level)) if option["label"] in output else values.where(current_at_level)
    for option in options:
        if option["key"] in selected_keys and option["scope"] != "data" and option["label"] not in output.columns:
            output[option["label"]] = pd.NA
    if selected_keys:
        selected_data = [option["label"] for option in options if option["key"] in selected_keys and option["scope"] == "data"]
        selected_inherited = [option["label"] for option in options if option["key"] in selected_keys and option["scope"] != "data"]
        internal = [column for column in ["id", "parent_entity_id", "source"] if column in output.columns]
        output = output[[*internal, *selected_data, *selected_inherited]]
    return output


def library_export_frame(path: str | Path, selected_keys: list[str]) -> pd.DataFrame:
    frame = analysis_frame(path, selected_keys)
    return frame.drop(columns=["id", "parent_entity_id", "source"], errors="ignore")


def subtree_analysis_frame(
    path: str | Path,
    entity_ids: int | list[int],
    *,
    include_internal: bool = False,
    include_selected_root: bool = False,
) -> pd.DataFrame:
    """Return actual-data rows attached anywhere below one or more entities."""
    selected_ids = [int(entity_ids)] if isinstance(entity_ids, (int, np.integer)) else [int(value) for value in entity_ids]
    if not selected_ids:
        return pd.DataFrame()
    with connect(path) as connection:
        connection.execute("CREATE TEMP TABLE selected_roots (id INTEGER PRIMARY KEY)")
        connection.executemany("INSERT OR IGNORE INTO selected_roots(id) VALUES (?)", [(value,) for value in selected_ids])
        data_roots = {
            int(row[0]): int(row[1]) for row in connection.execute(
                "WITH RECURSIVE descendants(id,selected_root_id) AS ("
                "SELECT id,id FROM selected_roots UNION SELECT e.id,d.selected_root_id FROM dd_entities e JOIN descendants d ON e.parent_id=d.id) "
                "SELECT di.id,d.selected_root_id FROM dd_data_index di JOIN descendants d ON di.parent_entity_id=d.id",
            )
        }
    if not data_roots:
        return pd.DataFrame()
    all_fields = [item["key"] for item in analysis_field_options(path)]
    frame = analysis_frame(path, all_fields)
    result = frame.loc[frame["id"].isin(data_roots)].copy()
    if include_selected_root:
        result["_dd_selected_root_id"] = result["id"].map(data_roots)
    if not include_internal:
        result = result.drop(columns=["id", "parent_entity_id", "source"], errors="ignore")
    return result.reset_index(drop=True)
