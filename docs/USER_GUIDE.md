# DataDive user guide

Bring datasets together. Explore. Turn them into clear figures. It is built with Python, Streamlit, pandas, Plotly, M3G, and Pyrolite. Each workflow module can select datasets from the shared library, and steps can save outputs as named datasets for later use.

## A typical workflow

1. **File upload** — Import a CSV or Excel file. Save it as a raw dataset in the library.
2. **Online search** — Search linked geochemistry sources. This page is under development; GEOROC API access is experimental.
3. **Manage library** — Edit rows and columns, append datasets into a new or existing dataset, browse the M3G database, map and validate M3G updates, then save the library.
4. **Data mapping** — Choose a library dataset, identify its sample column, classify metadata and measurements, edit values, then either save a mapped copy or confirm replacing the source.
5. **Data processing** — Choose a dataset, review validation, run calculations or transformations, and either save a processed copy or confirm replacing the selected dataset.
6. **Data query** — Filter one dataset or the whole library. Filters combine with AND or OR. Save the result as a named subdataset.
7. **Plots & diagrams** — Choose a dataset, select axes and plot type, and group metadata with color and marker style controls. Use **Add to gallery** below a plot to collect it for a panel figure.
8. **Plot gallery** — Arrange collected Cartesian plots horizontally, vertically, or in a grid. Each panel can use its saved plot or be replotted using selected numeric axes and metadata colors. Specialized plots such as ternary and spider diagrams remain available individually for now.
9. **Statistical analysis** — Choose a dataset and run summary, correlation, group comparison, or multivariate analyses.

## Edit and combine datasets

In **3. Manage library → Edit dataset**, choose a dataset, select columns to delete, then mark rows for deletion directly in the editable table. Save the changes by replacing the dataset or creating a separately named copy.

In **Combine datasets**, choose a destination: a new DataDive dataset, an existing library dataset, or an M3G reference database. Ordinary datasets show an editable mapping table for each incoming column; align or rename fields, classify them as metadata or data, or ignore them before combining rows. Choosing M3G opens the mapping workflow for sample identifiers, reference, material type, metadata, and composition variables; validate the result, inspect the report, then confirm the update. M3G is the built-in reference database designed for Modelling Mantle Magmatism for Geochemists. The shipped original is read-only; create one named editable copy to maintain an amended reference set or a separate project collection.

## Plot gallery

Use **Add to gallery** under a plot in **7. Plots & diagrams**. Open **8. Plot gallery**, select plots, and choose a horizontal, vertical, or grid arrangement. For each Cartesian panel, select **Replot with selected axes** to choose numeric X and Y fields and an optional metadata color group. The first gallery release combines Cartesian plots; ternary, spider, and other specialized figures can still be viewed individually. PNG and PDF downloads use Plotly static export through Kaleido and require Chrome or Chromium on the computer running DataDive.

## Managing your dataset library

Datasets stay in the shared library while the current Streamlit session is open. In **3. Manage library**, choose **Save library on this computer** to save an archive at `~/.datadive/dataset_library.zip`. DataDive reloads that archive automatically when a new session starts. Download a ZIP backup to transfer or archive it, then choose **Load library…**. DataDive asks whether to replace the current session library or add the backup datasets to it; adding renames datasets whose names already exist. Save again to keep the loaded library across sessions.

By default, the library includes the shipped M3G reference dataset and **Pyrolite Reference Compositions**, a 38-row dataset of Pyrolite's bundled reference compositions standardized to ppm and retaining their reference citations and DOIs. Either default dataset can be removed from the library if not needed.

The reset option clears the current session library and removes the saved archive after you type **RESET LIBRARY**. It does not remove M3G reference libraries.

The hosted app opens the full DataDive interface and processes uploads in isolated server sessions. It does not read or write shared user library or workspace files; download backups to keep your work. For sensitive data, persistent dataset and plot saves, and editable M3G libraries, run DataDive locally. Local mode stores the library archive at `~/.datadive/dataset_library.zip` and the workspace at `~/.datadive/workspace.zip`.

## Choosing between save and replace

Data mapping and processing offer two output choices:

- **Save as a new dataset** preserves the source and adds another named dataset to the library.
- **Replace source/selected dataset** updates the existing library entry after explicit confirmation.

Keep a separate copy when you want to compare raw and transformed data later. Replacing is useful when you have reviewed the result and want the updated version to keep the original dataset name.

## Tips

- Use meaningful dataset names such as `Field samples — raw`, `Field samples — mapped`, and `Field samples — processed`.
- Map sample identifiers and metadata before plotting if a field is missing from **Color by** or **Style by**.
- Keep publication references and source information as metadata so they remain attached to the dataset.
- Use the teaching example to explore the visualization workflow without importing your own data.
- Find the teaching example beside the user guide in the **Documentation** section of the sidebar.

## Credits and acknowledgements

DataDive is maintained by [Romain Tilhac](https://romaintilhac.github.io). See the [DataDive GitHub repository](https://github.com/romaintilhac/DataDive) for source code, issues, and project acknowledgements. DataDive builds on the Python geochemistry ecosystem, including M3G and Pyrolite; consult their respective project documentation and citation guidance when using their reference data or methods.
