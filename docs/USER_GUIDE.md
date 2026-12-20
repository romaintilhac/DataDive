# DataDive user guide

DataDive brings geochemical tables, calculations, and figures into one workflow. New to the app? Start with the [quick start](QUICK_START.md) to import a file and make a first plot. Looking for one task? Choose a section from the cards in the guide, or scan the top-level index below.

## On this page

- [Start here](#start-here)
- [Prepare and manage data](#prepare-and-manage-data)
- [Explore and learn](#explore-and-learn)
- [Relational data](#relational-data)
- [Save, share, and run DataDive](#save-share-and-run-datadive)
- [Troubleshooting and reference](#troubleshooting-and-reference)

## Start here

### Find your way around

- **Home** links to adding data, managing the library, editing a dataset, and plotting.
- **Project → Workspace** brings together the current project's datasets and relational databases, with controls to start, save, or load a project.
- **Manage library** imports and organizes named datasets, combines records, and saves or loads the library.
- **Edit datasets** maps columns, cleans values, runs supported calculations, queries rows, and saves results.
- **Data mapping**, **Data processing**, and **Data query** expose focused versions of those steps when you prefer to work through the guided workflow.
- **Plots & diagrams** creates single figures. **Batch plotting** creates multi-panel binary or ternary figures.
- **Statistical analysis** contains descriptive and multivariate tools; this area is still evolving.
- **GeoPackage database** manages linked project records separately from the flat analysis library.
- **Teaching example** provides synthetic practice data, a guided plotting and review lesson, and a comparison exercise.

Page labels and navigation may evolve as the interface develops. Use the page title and its short introduction to confirm the task you are in.

### The basic workflow

#### Add data

From Home, choose **Add a dataset**, or open **Manage library → Add dataset**.

1. Choose a CSV, XLSX, or XLS file. The upload limit shown in the app is 200 MB.
2. For Excel files, either select one worksheet or create a dataset for each worksheet.
3. Give each dataset a clear name and save it to the library.
4. Review the preview and number of rows and fields.

The recommended layout is one sample or observation per row, with measured variables and metadata in separate columns. Common long-form exports with a sample identifier, a variable or analyte column, and a value column are reshaped to one row per sample where possible. If source headers repeat, DataDive gives the later occurrences distinct names such as `SiO2.2` so that no field is silently discarded.

For example, a tidy analysis table keeps identifiers and group labels beside numeric fields:

| Sample | Lithology | SiO2 | MgO | Reference |
| --- | --- | ---: | ---: | --- |
| EX-01 | Basalt | 50.2 | 7.8 | Example citation |

The row above only illustrates a useful layout; use your source's actual values, units, and citation.

When reshaping long-form data, repeated rows for the same pivot keys retain the first value. If your file contains replicate measurements for a sample and analyte, review the imported preview and decide how you want to represent those replicates before relying on the reshaped table.

Keep a raw copy of the import before mapping or cleaning if you need an audit trail. The original source file is not changed by DataDive.

**A common path:** `raw import → map identifiers and units → clean or calculate → query a subset → plot`. You can save a new dataset at each stage when you want to compare intermediate results.

#### Understand the dataset library

The library contains named tables available to the analysis pages. A dataset can be raw, mapped, cleaned, calculated, queried, or a reference dataset. Saving a result as a new dataset preserves its source; replacing a dataset updates that library entry after confirmation.

The bundled **Pyrolite Compositions** dataset is read-only. Duplicate it in **Manage library** if you need an editable copy.

The active dataset is the one currently selected for analysis in the library. Individual pages can also select a dataset independently. Changing a working result does not change the stored library entry until you explicitly save or replace it.

| Term | What it means | Example |
| --- | --- | --- |
| Dataset library | Named tables available to analysis pages | `Field samples — raw`, `Field samples — mapped` |
| Working result | Current unsaved edits or calculations | A cleaned table before you choose a save action |
| Plot stack | Figures created during the current session | A binary plot beside an REE spider plot |

#### Map columns

Use **Data mapping** when imported headers do not yet describe the roles of the fields clearly.

1. Select the source dataset.
2. Choose the sample identifier, if present.
3. Mark descriptive fields such as sample name, lithology, locality, reference, and units as metadata.
4. Mark measurements as data and map aliases to familiar geochemical variable names when useful.
5. Review the mapped preview and save a mapped copy or replace an editable source.

Mapping metadata explicitly helps DataDive offer those fields for plot color, marker style, grouping, and dataset joins. It also helps preserve sample identifiers as text rather than treating them as measurements.

| Source field | Suggested role | Why |
| --- | --- | --- |
| `Sample_ID` | Sample identifier / metadata | Keep identifiers as labels and use them for linked selection. |
| `Lithology` | Metadata | Use it to group, color, or filter samples. |
| `SiO2_wt_pct` | Measurement; map to `SiO2` if appropriate | Make it available as a numeric plot axis. |
| `Reference` | Metadata | Keep provenance beside each record. |

#### Edit and clean

Open **Edit datasets** to adjust field names or values, remove unwanted records or columns, and perform supported calculations. Review the working preview before saving. Choose **Save as a new dataset** to keep both versions; choose **Replace selected dataset** only when you intend to update the existing library entry.

Cleaning options include removing empty rows or columns, handling duplicate identifiers, and filling selected numeric missing values using a chosen strategy. Filling missing values changes the working result, so inspect the preview before saving it.

DataDive also provides selected geochemical calculations, isotope calculations, and element normalizations. Each operation requires its input fields. If a calculation is unavailable, check for missing columns, text values in numeric fields, incompatible units, or empty values. Consult the page's validation messages before continuing.

Treat cleaning choices as analysis decisions. For instance, removing duplicate sample identifiers may remove valid replicate analyses; filling missing values may change distributions and calculated totals. Keep the raw dataset and save a separate result when you are still deciding.

#### Query records

Use **Data query** to filter a single dataset or choose **All datasets** to query across the library. Add rules for the fields and values you want. Rules use AND by default; change a rule to OR when any one of the conditions should match. Review the resulting rows and save the subset under a new name if you want to use it elsewhere.

When querying all datasets, DataDive adds a `Dataset_Name` field so that each returned row retains its source dataset.

| Rule group | Example | Rows retained |
| --- | --- | --- |
| AND | `Lithology = Basalt` **and** `SiO2 > 48` | Basalt rows that also exceed 48 wt% SiO₂ |
| OR | `Locality = North` **or** `Locality = South` | Rows from either locality |

## Explore and learn

### Create a single plot

Open **Plots & diagrams**, select a library dataset, and choose a diagram type. A simple first plot is a binary diagram with two numeric axes. Add a metadata field to color categories or assign marker shapes. Review category assignments and plot styling before creating the figure. After creating a plot, choose PNG or PDF from the compact format menu immediately beside **Export**. Batch figures offer HTML, PNG, and PDF from the same kind of menu.

Available tools include:

- Binary and ternary diagrams, plus distribution plots: histograms (count or probability density), box and whisker plots, and violins with optional group coloring and point display.
- REE spider and multi-element plots with normalization choices.
- TAS and AFM diagrams.
- Custom column or ratio plots and isotope epsilon plots.
- Pyrolite tools for supported mineral chemistry and advanced normalization tasks.
- Optional error bars when matching uncertainty columns are present.

| Question | A useful starting point | Example fields |
| --- | --- | --- |
| How do two measurements vary together? | Binary plot | `SiO2` vs `MgO` |
| How does a group compare across three components? | Ternary plot | `Na2O`, `K2O`, `SiO2` |
| How do rare earth elements vary by sample? | REE spider plot | `La`, `Ce`, `Nd`, `Sm`, `Eu`, `Yb` |
| How do groups change across several pairs? | Batch plotting | Two or more numeric axis pairs |

These are starting points, not interpretations or classification rules. Confirm units, normalization choices, and the intended diagram before drawing geological conclusions.

Created plots are kept in the plot stack on the page. Select a plot tab to revisit it, update a figure, or download an export. Static image export depends on the plotting environment's Kaleido support; interactive HTML export is available for sharing interactive figures.

### Link sample selections

When a plotted dataset contains a `Sample` field, select one or more points with the chart's click, box, or lasso tools. DataDive shows rows whose `Sample` value matches the selection and highlights the same values in other stack plots whose traces carry sample identifiers. Use **Clear linked selection** to reset it. The selection is a visual aid: it does not filter or edit the dataset or plots. If sample labels repeat, all rows with those labels can match. This interaction is inspired by [Kaligeos' linked selection across diagrams](https://kaligeos.com/), adapted to DataDive's sample labels and plot stack.

### Save and reuse plot settings

Open the **Plot recipes** expander at the top of **Plots & diagrams**. Download the current settings as a JSON recipe, or load a recipe file for the same dataset and data view. DataDive checks the dataset name, raw/processed/filtered view, row count, fields and their numeric/metadata roles, plus selected comparison/query datasets before applying settings. If that context differs, it leaves the current controls unchanged. Applying a recipe only restores plot controls; click a plot's **Create** button when you want to add another figure. It does not update or remove plots already in the stack.

Recipes contain settings and dataset context, not dataset values. The checks compare the data view's shape and selected context; if values have changed while keeping the same fields and row count, the resulting figure can differ from the original. This feature is inspired by [Kaligeos' reproducible diagram workflow](https://kaligeos.com/), adapted to DataDive's separate dataset library and plot stack.

### Build a batch figure

Open **Batch plotting**, select one or more datasets, and choose **Binary**, **Ternary**, **REE spider**, or **Multi-element spider**. Binary and ternary plots can vary axes and datasets; spider plots create one panel per dataset using shared elements. In **Panel layout**, **Vary axes** is the default for binary and ternary plots:

- **Vary datasets** holds one axis combination fixed. **Vary axes** holds one dataset fixed. Set the panel row and column counts in either mode.
- **Vary both** creates one panel for every selected dataset and axis combination. Choose separately which dimension varies by row and which varies by column.

Use the primary and secondary grouping assignments for consistent colors and marker shapes across panels. Grid rows and columns adjust automatically when selections change and remain editable. Plot styling controls text color, title alignment, legend position, axes, grid, ticks, fonts, marker size and outline, lines, and error bars. Keep the panel count manageable; DataDive limits oversized batches. Name a new figure or replace a selected plot in the shared stack, then export it as HTML, PNG, or PDF.

### Compare with teaching data

Open **Teaching example** and inspect one of the bundled suites. Choose **Add teaching dataset to my library** to add the four illustrative suites together, with `Sample`, `Lithology`, and `Tectonic_Setting` fields. The page links to the dataset editor, single-plot page, batch plotting page, data quality review, and library history.

Suggested practice:

1. Make a binary plot of `SiO2` against `MgO` and color by `Lithology`; select samples with the chart toolbar and review the linked table.
2. Try a REE spider plot with `La`, `Ce`, `Nd`, `Sm`, `Eu`, and `Yb`.
3. Compare one of your own datasets with an example suite and inspect the means and ranges.
4. On **Data processing and validation**, select the fields that make a meaningful total for the teaching table (for example, the available major oxides reported in compatible units) and set a user-defined range in **Optional data quality review · flags only**. Inspect the flags and use the small CSV/Excel menu beside **Export quality flags** if you want a file. The teaching values are synthetic, so this is practice with the controls, not a quality assessment of real analyses.
5. In **Manage library**, expand the teaching dataset and open **Dataset history** to see its add action and bundled source details.
6. Open **Project → Workspace**. Use **Save** and choose a project name to keep the teaching dataset and plots together. Hosted sessions provide a ZIP download; local runs also save the named project on your computer.

The teaching suites use small synthetic, representative values. Their comparison score is a simple transformation of relative mean difference; it is not a statistical test, probability, or evidence that two real geological populations are equivalent. Do not cite the teaching values as analytical or authoritative reference data.

The **A guided mini lesson** section walks through inspecting, adding, plotting, reviewing, and tracing a dataset. Its worked-example format is inspired by [Pyrolite's example documentation](https://pyrolite.readthedocs.io/en/develop/examples/), adapted to DataDive's point-and-click workflow.

### Statistical analysis

Open **Statistical analysis**, choose a dataset, and select an available summary, correlation, group comparison, or multivariate tool. Review the required fields and output labels. This module is still under development, so available methods and results may change between releases. Treat statistical outputs as exploratory and verify assumptions before drawing scientific conclusions.

| If you want to… | Start with… | Check before interpreting |
| --- | --- | --- |
| Summarize a dataset | Descriptive statistics | Units, missing values, and whether groups should be summarized separately |
| Compare variables | Correlation tools | Nonlinearity, outliers, and the number of observations |
| Explore groups or dimensions | Group or multivariate tools | Scaling, sample independence, and method assumptions |

## Prepare and manage data

### Review data quality flags

On **Data processing and validation**, choose a dataset and open **Optional data quality review · flags only**. Available checks are: selected-column totals outside bounds you set; missing or non-numeric inputs for that selected total; negative values in fields you choose; repeated nonblank identifiers; blank values in a selected field; and text tokens such as `<` anywhere in the table. Click **Run selected checks** to create the report, which lists row number, rule, field, value, and a review note; use the adjacent format menu to export it as CSV or Excel. Running the checks does not modify or remove data. Choose analytes and bounds that match the table's units and purpose; no universal acceptance threshold is implied, and a report with no flags does not certify data quality. This feature is inspired by [GeoChem Studio's geochemical QA/QC and reference-material workflows](https://www.spatialtechsolutions.com/products/geochem-scientist/), adapted to DataDive's session dataset workflow.

| Row | Rule | Field | Value | How to use the flag |
| ---: | --- | --- | ---: | --- |
| 4 | Selected-column total outside user range | User-selected oxide fields | 83.1 | Check whether the selected fields are complete and the bounds suit this dataset. |
| 9 | Repeated identifier | `Sample` | EX-09 | Check whether this is a replicate, repeated analysis, or identifier issue. |

This is an illustrative report, not a result from your data. A repeated identifier is retained; a flag never deletes a row or changes a value.

### Follow dataset history

In **Manage library**, expand a dataset and open **Dataset history** to see its recorded add and replace actions, UTC timestamps, and available source details. Library ZIP backups include this history. Its focus on geochemical data management is inspired by [GCDkit](https://gcdkit.org/). This is a lightweight workflow trace, not a complete audit log: it does not record every edit, mapping choice, or calculation, and it cannot prove that source values are unchanged.

Think of the history as a short label trail attached to a dataset:

| Action | Example detail |
| --- | --- |
| Dataset added to the library | `field_samples.csv` |
| Dataset values replaced | `125 rows × 18 columns` |

Keep the raw import or a separate saved copy when you need the earlier values for comparison.

### Combine datasets

In **Manage library → Combine datasets**, select source tables and choose how to align their columns. Review the mapping table: each incoming field can be mapped to an output field, marked as metadata or data, or ignored. Confirm the preview before saving a combined result as a new dataset or replacing a target dataset.

| Source column | Output column | Review |
| --- | --- | --- |
| `SiO2_wt_pct` | `SiO2` | Same analyte and compatible units? |
| `rock_type` | `Lithology` | Same category definitions? |
| `lab_name` | Keep as metadata | Useful provenance to retain? |

Combining records does not establish that units, analytical methods, or sample definitions are scientifically compatible. Check those details before interpreting a combined table.

## Relational data

### Use the relational GeoPackage database

The GeoPackage database stores linked records, while the dataset library stores flat tables for analysis. Create a `.gpkg` database with the hierarchy you need, for example:

`Locality → Sample index → Material → Analytical run → Actual data`

For example, one basalt sample can sit under a locality, have a thin-section material record, link to an analytical run, and then to several measured elements. A flattened analysis view can bring `Sample`, `Lithology`, and selected measurements together for plotting while preserving the database's parent links.

Use only the levels that fit your project. You can also create a standalone actual-data table with no entity levels. Import parent records before their children. When importing a child table, choose its parent and map the field that identifies each parent. Ambiguous or missing parent matches are rejected with row-level errors rather than imported with uncertain links.

Use the tabs to import CSV records, browse the hierarchy, edit or delete records, prepare a joined analysis view, and adjust the structure. A parent record cannot be deleted while child records still refer to it. In the analysis view, select data fields and fields from ancestor levels; add the resulting flattened table to the normal dataset library when you want to plot or analyze it.

The relational database is separate from the flat dataset library. Download its `.gpkg` file to keep it, or save the project to include databases alongside datasets and plots. Open **Database structure & import** to create, import, edit, or restructure a database. See the [relational database guide](RELATIONAL_DATABASE.md) for the model and current limitations.

```text
Locality: North Ridge
└── Sample: NR-01 (Basalt)
    └── Analytical run: ICP-MS-2026-04
        ├── La = …
        ├── Ce = …
        └── Nd = …
```

The sketch shows relationships, not a required hierarchy. Use only the levels that match your project.

## Save, share, and run DataDive

### Save, export, and restore

### Dataset library

Use **Save library** in **Manage library** to keep the current collection. On a local run, DataDive can save an archive under `~/.datadive/dataset_library.zip`; you can also download a portable `.zip` backup. Hosted sessions offer a download and do not write user libraries to shared server storage. To restore a backup, choose **Load library**, select the `.zip`, then replace the current session library or combine it with the current one. Name conflicts are resolved by adding a suffix to the imported dataset name.

Reset clears the current library. In local mode it also removes the saved library archive after confirmation. It does not remove bundled reference data.

### Project workspace

Open **Project → Workspace** from the sidebar. Its compact action row has **New project**, **Save**, and **Load**. **Save** opens a name prompt and creates a project ZIP containing the flat dataset library, relational GeoPackage databases, and saved plot stack. Local named projects are stored under `~/.datadive/projects/`; the app remembers the active project. In hosted mode, Save prepares a downloadable ZIP rather than writing user files to shared server storage. Choose **Load**, upload a project ZIP, and confirm replacement to restore its datasets, databases, and plots.

The **Dataset overview** tab provides the project's flat dataset library. **Database navigation** browses relational databases included in the project library: select records at a hierarchy level, open their children, prepare selected records as analysis datasets, and export tables. Use the full **GeoPackage database** page to create databases, import or edit records, and change their structure.

**New project** opens a short setup dialog for the project name and optional built-in references: the Pyrolite compositions table and the Global Hf–Nd isotope database. The Hf–Nd GeoPackage places the locality catalogue at hierarchy level 1 and stores isotope records at level 0, each linked to its catalogue locality. It is based on Tilhac, R., Begg, G.C., O’Reilly, S.Y. & Griffin, W.L. (2022), *A global review of Hf-Nd isotopes: new perspectives on the chicken-and-egg problem of ancient mantle signatures*, Chemical Geology 609, 121039 ([DOI](https://doi.org/10.1016/j.chemgeo.2022.121039)). Creating a project clears the active session's datasets, relational databases, and plots; it leaves already saved project files in place. Save or download a backup before starting a new project if you want to preserve the current session.

### Individual datasets

Table exports throughout the app place a compact CSV/Excel menu immediately beside **Export** or **Download**. This applies to mapped, edited, queried, processed, and relational data, quality flags, and GEOROC results. Use these for a single table outside DataDive. Plot exports have their own format menu: PNG/PDF for single plots and HTML/PNG/PDF for batch figures. Use a library or project ZIP when you want to preserve multiple datasets and their metadata together; project ZIPs also include relational databases and saved plots.

### Hosted and local use

> **Hosted-session warning:** Uploads are sent to and processed on the DataDive server. Working data is scoped to your isolated app session and is not saved to shared server library or workspace files. Download a backup before the session ends if you want to keep your work. Run DataDive locally if files must stay on your computer during analysis.

The hosted app runs Python analysis on its server. Data you upload and results produced during use are therefore processed remotely, even though each user's working session is isolated from other sessions. Hosted saves are downloads to your computer; they do not create persistent user files on the server. Local runs process files on your own computer and can save the dataset library and workspace under `~/.datadive/`.

Run DataDive locally when you want uploads and analysis to stay on your own computer or to save your library and workspace between sessions. In local mode, library and workspace archives are stored under `~/.datadive/`; the GeoPackage is saved wherever you download it.

| Where you run DataDive | What happens to your working session | How to keep work |
| --- | --- | --- |
| Hosted app | Uploads and calculations run on the server in an isolated, temporary session. | Download a library or workspace backup before the session ends. |
| Local app | Uploads and calculations run on your computer. Local library and workspace saves are available. | Use the local archive or keep a downloaded backup. |

### Online data sources

The Online search page links to PetDB/EarthChem, the EarthChem Library, GEOROC, and GeoReM. For those portals, search and download from the source site, then use **Manage library → Add dataset** to bring the export into DataDive. Preserve record citations, dataset DOI, units, and retrieval details in the file where possible.

An experimental GEOROC 2.0 API panel can search sample records and retrieve measurements. It requires a personal DIGIS key, which the app sends to the API and keeps in the current Streamlit session. The default endpoint is described in the interface as GEOROC's testing environment, so access and results can vary. Review the returned sample list, select samples, fetch their measurements, and prepare the result for a raw import. The source remains authoritative for query details and permitted use.

## Troubleshooting and reference

### Troubleshooting

| Symptom | What to check |
| --- | --- |
| A column is missing from plot axes | Confirm it is numeric. If it is a sample label or category, it belongs in metadata and will appear in color or style controls instead. |
| A measurement column contains text | Review decimal separators, detection-limit strings, units, and other non-numeric entries. Clean or map the field before calculations. |
| No fields are available for comparison | Comparison requires numeric columns with matching names in both datasets. Map aliases or select a different pair. |
| A calculation cannot run | Check the required columns shown by the page, whether values parse as numbers, and whether the units are compatible. |
| A relational import rejects rows | Import parent records first, then check the selected parent-matching column for blank, ambiguous, or misspelled names. UUIDs or database IDs can be safer matching keys than display names. |
| Your hosted work is gone after reopening | Hosted libraries are session-scoped. Download a library or workspace backup before leaving, then load it into the new session. |

### Short glossary

- **Dataset:** one named table in the DataDive library.
- **Library:** the collection of named datasets available to the analysis pages.
- **Metadata:** descriptive fields such as sample, lithology, locality, unit, or citation; metadata can be used to group or label plots.
- **Measurement/data field:** a numeric variable such as an oxide, element, isotope ratio, or calculated value.
- **Working result:** an unsaved edit, cleaning step, or calculation. It becomes part of the library only after you save it.
- **GeoPackage:** a portable `.gpkg` file that stores relational records in SQLite tables, with explicit links between parent and child records.
- **Backup:** a downloaded library `.zip`, workspace `.zip`, or relational `.gpkg` file that you keep and can load again later.

### Credits and citations

DataDive is maintained by [Romain Tilhac](https://romaintilhac.github.io). See the [DataDive repository](https://github.com/romaintilhac/DataDive) for source code, issues, and project acknowledgements. Consult Pyrolite citation guidance when using its reference data or methods, and cite the original source for any external dataset you import.
