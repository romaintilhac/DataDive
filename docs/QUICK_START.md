# DataDive quick start

This walkthrough takes a CSV or Excel file from upload to a first plot. For a no-file practice run, use **Teaching example** instead.

## 1. Start DataDive

Open the [hosted app](https://datadive.streamlit.app/) or start a local copy:

> **Hosted-session notice:** Uploaded files are sent to and processed on the server for your isolated session. Download a library or workspace backup before the session ends to keep your work. Run DataDive locally if files must stay on your computer during analysis.

```bash
uv sync
uv run streamlit run app.py
```

Use Python 3.11 or newer. Open the local Streamlit address shown in your terminal.

## 2. Add a dataset

1. On Home, choose **Add a dataset**.
2. Select a CSV, XLSX, or XLS file. For an Excel workbook, choose one sheet or import every sheet as a separate dataset.
3. Give the dataset a recognizable name and save it to the library.
4. Review the preview and row and column counts before moving on.

DataDive works best with one sample per row and one measurement or metadata field per column. It recognizes common long-form exports with a sample, variable, and value field and reshapes them for analysis. In that automatic reshape, repeated rows with the same pivot keys keep the first value, so check the preview when your source contains replicate measurements. Keep identifiers, units, and citations as columns when they are useful to later steps.

## 3. Map fields

Open **Data mapping** and select the imported dataset. Identify the sample identifier, mark descriptive fields as metadata, and mark measured numeric fields as data. Resolve obvious column-name mismatches before saving a mapped copy. Keep the raw import if you want to compare it with the mapped version later.

## 4. Make a plot

Open **Plots & diagrams** and choose the dataset. For a first plot, use a binary diagram and select two numeric fields, such as `SiO2` and `MgO`. Color by a metadata field such as `Lithology` if the dataset contains one. Choose **Create new plot**. The small format menu beside **Export** offers PNG or PDF. Open **Plot recipes** at the top of the page to download those settings as JSON if you want to reuse them with the same data view. Use **Batch plotting** when you want several axis combinations or datasets in one panel figure; its export menu offers HTML, PNG, and PDF.

If the table has a `Sample` field, select points with the chart's click, box, or lasso tools to show matching rows and highlight the same labels in compatible plots. This visual selection does not filter or edit data; repeated sample labels can match multiple rows. For optional QC flags, open **Data processing and validation → Optional data quality review · flags only**. Choose fields and bounds deliberately; the checks only report flags. In **Manage library**, expand a dataset and open **Dataset history** to see recorded add/replace actions and source details. The [user guide](USER_GUIDE.md) explains the inspiration and limitations of each tool.

## 5. Keep your work

Use **Project → Workspace** in the sidebar. The compact action row offers **New project**, **Save**, and **Load**. **Save** asks for a project name and stores a named ZIP archive locally; in the hosted app, use the offered download to keep a copy. The project backup includes your datasets, relational GeoPackage databases, and saved plots. Choosing **Load** opens the ZIP upload and replacement confirmation.

The **Dataset overview** tab shows the flat datasets in the project. **Database navigation** lets you browse linked records from a relational database in the project and export a table or selection as CSV or Excel. The export format menu sits beside the **Export** button; other table exports use the same CSV/Excel choice.

**New project** asks for a name and lets you opt into the built-in Pyrolite reference dataset and Global Hf–Nd isotope database. The Hf–Nd GeoPackage stores the locality catalogue at hierarchy level 1 and links level 0 isotope data rows to each locality. It is based on Tilhac et al. (2022), [Chemical Geology 609, 121039](https://doi.org/10.1016/j.chemgeo.2022.121039). Creating a project clears the current session’s datasets, relational databases, and saved plots. Save or download a backup first if you need that work. Hosted work is session-scoped, so download project backups before the session ends.

For detailed workflows, see the [user guide](USER_GUIDE.md). For linked sample and measurement records, see the [relational database guide](RELATIONAL_DATABASE.md).
