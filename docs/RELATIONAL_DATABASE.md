# Relational GeoPackage database

Use the relational database when your information belongs in linked records rather than one wide analysis table. It is designed for projects that connect places, samples, materials, analytical runs, and measured values. It complements DataDive's flat dataset library: use the GeoPackage to preserve relationships, then prepare a joined table in the library for plotting and statistics.

## The model in one picture

```text
zero or more entity levels → Actual data
```

For example:

```text
Locality index → Sample index → Material / aliquot index → Analytical run index → Actual data
```

Choose only the levels your project needs. A database can contain just `Sample index → Actual data`, or an **Actual data** table on its own with no entity levels. The final **Actual data** table is always present and contains measurements or other observations.

Every record has an internal integer ID and a stable UUID. The displayed name is convenient for browsing and importing, but it can be edited without breaking the stored parent link. Extra columns imported for each level are retained as fields on that level.

## Create or open a database

In DataDive, open **GeoPackage database** from the navigation.

- To create a database, enter a name and build the hierarchy from parent to child using level names that fit your project. Example levels include `Locality index`, `Sample index`, `Material / aliquot index`, and `Analytical run index`. For each imported table, choose the column that links its rows to the parent level.
- To continue an existing project, upload its `.gpkg` file, review its hierarchy and data preview, then choose whether to add it to the library as well as open it.
- New databases are added to the relational database library. Save the DataDive library to include them in a library backup, or download the `.gpkg` directly.

GeoPackage is a SQLite-based portable container. This implementation uses GeoPackage tables and metadata, plus DataDive's schema manifest, to keep entity relationships and flexible user fields together in one file.

### Built-in Hf–Nd isotope database

When creating a new project, opt in to **Global Hf–Nd isotope database** to add the bundled catalogue and isotope measurements as a relational GeoPackage. The catalogue is the level 1 entity table, with one entity per locality; level 0 contains the isotope database rows linked to their matching locality. Browse the catalogue hierarchy in **Project → Workspace → Database navigation**, or open **GeoPackage database** for full record editing and structure tools. The source reference is Tilhac, R., Begg, G.C., O’Reilly, S.Y. & Griffin, W.L. (2022), *A global review of Hf-Nd isotopes: new perspectives on the chicken-and-egg problem of ancient mantle signatures*, Chemical Geology 609, 121039 ([DOI](https://doi.org/10.1016/j.chemgeo.2022.121039)).

## Import records

When creating a database, upload one CSV or Excel table for each configured entity level and for **Actual data**. Excel files let you choose a worksheet. A level shows a ready tick when its source is loaded, and creation stays disabled until all sources and required parent mappings are ready. The create action imports the tables in parent-to-child order and adds the finished GeoPackage to the library.

For an existing database, open **Structure & import** and choose the **Import data** tab to upload one CSV or Excel file at a time. For an Excel workbook, choose the worksheet to import. Assign the file or worksheet to its hierarchy level.

### Import an entity level

1. Assign the file or worksheet to the level it represents. DataDive proposes a level using the source name; you can change the assignment.
2. Select the field that names each record.
3. For a child level, select the source field that identifies its parent.
4. Choose which other fields to keep at this level and review the preview.

Parent matching accepts the parent's displayed name, numeric database ID, or UUID. A blank or missing parent match stops the import and displays a row-specific error. If a parent name matches more than one record, use the database ID or UUID to disambiguate it.

If the level already contains records, choose whether to add new records or update matches and add unmatched records. Entity matches use the record name together with its parent. Nonblank incoming fields update a match; unmatched records are inserted.

### Import actual data

Assign a CSV or worksheet to **Actual data**, then choose the fields to store. If the database has entity levels, link every measurement row to the final configured level. A data row without a parent cannot be imported into a hierarchical database.

When updating existing data, choose one or more match fields that identify a row. The parent link is also part of the match. Blank keys or keys that match multiple existing rows stop the import rather than making uncertain updates.

If the source has an error, the database remains unchanged and the file and mappings stay available to fix. After a successful import, the file and preview clear, and the level counts update. Import parent records before importing their children.

## Browse, export, and edit records

Open **Browse & use data**. The tabs provide these views:

- **Explore hierarchy** lets you select one or more entities and drill into their descendants. It shows the top-level record name on each lower-level row and in the first column of the data preview. Export the selected branch or add its data rows to the normal dataset library. After selecting records, **Open selected … records in Edit values** appears below the data preview and opens those records in the dataset editor.
- **Browse a table** shows one entity level or the Actual data table. Each export has a nearby CSV or Excel choice. Choose **Open … in Edit values** below the table to open a separate copy in DataDive's Edit datasets workflow; saved edits there do not change the GeoPackage.
- **Create plotting dataset** joins selected measurement fields and parent fields into a flat table for export or the dataset library.

If the database is part of a project, **Project → Workspace → Database navigation** provides a compact project-level route to browse hierarchy records, open children, export tables as CSV or Excel, and add selected records to the dataset library. Use **GeoPackage database** for database creation, imports, structural changes, and full record editing. Project backups include relational databases alongside datasets and saved plots.

Individual cell and record edits use the **Edit values** mode in the dataset workflow. The former separate record-maintenance view is removed to keep browsing and editing in one workflow.

The **Structure & import** card groups hierarchy changes with imports. Its tabs let you edit the hierarchy or import records.

## Change the hierarchy

The **Structure** tab lets you rename levels, insert a level at a position, or remove an empty level. Existing entity records retain their current parent IDs when levels are added or renamed. New imports follow the configured parent-to-child order. A level can only be removed when it has no records, which avoids silently discarding or reassigning linked records.

## How it differs from the dataset library

| GeoPackage database | Dataset library |
| --- | --- |
| Stores linked entity records and measurements in related tables. | Stores named flat tables for analysis. |
| Preserves parent IDs and hierarchy. | Keeps fields in rows and columns; relationships are not modeled. |
| Saved and reopened as a `.gpkg` file. | Saved as a library `.zip` or within a workspace backup. |
| Best for project record keeping and traceable relationships. | Best for editing, calculations, querying, plotting, and statistics. |

Use the analysis view to move a selected, flattened slice from the relational database into the dataset library. The source GeoPackage stays independent.

## Current scope and future work

The current implementation supports configurable hierarchies, CSV and Excel import, record browsing and maintenance, parent-aware analysis views, CSV and Excel table export, and portable GeoPackage download. Map layers, GPS handling, image attachments, and spatial or image-to-stage coordinate workflows are planned follow-on work; they are not currently provided by this page.

Potential future extensions include richer import templates and duplicate checks, controlled vocabularies, linked image management, spatial records for localities and outcrops, advanced query tools, and a multi-user database backend if shared concurrent editing becomes a requirement.

GeoPackage supports non-spatial attribute tables as well as spatial features. Its Related Tables extension provides a possible path for future linked media, but this version does not yet implement that workflow.

## Related standards and systems

- [OGC GeoPackage standard](https://www.geopackage.org/spec/) and [Related Tables extension](https://www.geopackage.org/spec/related-tables/)
- [EarthChem developer documentation](https://earthchem.github.io/ec-doc/)
- [ODM2 overview](https://www.odm2.org/)
- [StraboSpot field manual](https://strabospot.org/manual/field) and [REST API](https://strabospot.org/api)
- [SESAR sample search](https://app.geosamples.org/search.php)

These systems are references for interoperability and future development, not services that DataDive currently synchronizes with automatically. SESAR/IGSN identifiers may be stored in an external-identifier field when the project chooses to use them.
