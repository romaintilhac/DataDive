# DataDive user guide

DataDive is a modular workspace for exploring geochemical data. Each workflow module can select datasets from the shared library, and steps can save outputs as named datasets for later use.

## A typical workflow

1. **File upload** — Import a CSV or Excel file. Save it as a raw dataset in the library.
2. **Online search** — Search linked geochemistry sources. This page is under development; GEOROC API access is experimental.
3. **Manage library** — Save or reset the DataDive dataset library, browse the M3G database, and append selected library datasets to an M3G copy.
4. **Data mapping** — Choose a library dataset, identify its sample column, classify metadata and measurements, edit values, then either save a mapped copy or confirm replacing the source.
5. **Data processing** — Choose a dataset, review validation, run calculations or transformations, and either save a processed copy or confirm replacing the selected dataset.
6. **Data query** — Filter one dataset or the whole library. Filters combine with AND or OR. Save the result as a named subdataset.
7. **Plots & diagrams** — Choose a dataset, select axes and plot type, and group metadata with color and marker style controls.
8. **Statistical analysis** — Choose a dataset and run summary, correlation, hypothesis, or multivariate analyses.

## Managing your dataset library

Datasets stay in the shared library while the current Streamlit session is open. In **3. Manage library**, choose **Save library on this computer** to save an archive at `~/.datadive/dataset_library.zip`. DataDive reloads that archive automatically when a new session starts. You can also download a ZIP backup.

The reset option clears the current session library and removes the saved archive after you type **RESET LIBRARY**. It does not remove M3G reference libraries.

For a hosted app, the saved archive is on the server and is shared between sessions. Download a backup if you need a separate personal copy.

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
