# DataDive

DataDive is a desktop-friendly geochemistry workspace for organizing datasets, mapping and cleaning columns, calculating common geochemical parameters, querying records, and building interactive plots. It combines a Streamlit interface with pandas, Plotly, and Pyrolite.

## Get started

Try the hosted app at [datadive.streamlit.app](https://datadive.streamlit.app/), or run DataDive locally:

```bash
uv sync
uv run streamlit run app.py
```

DataDive requires Python 3.11 or later. If you do not have `uv`, install it from the [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/). You can also use a virtual environment and install `requirements.txt` with pip.

When Streamlit starts, open the local address it prints in the terminal. The Home page links to the main tasks. To try the workflow without preparing a file, open **Teaching example** and add its clearly labeled synthetic basalt suite to your session library.

Optional teaching and review tools include a dataset history trail (inspired by GCDkit's data-management workflow), configurable quality flags (inspired by GeoChem Studio's geochemical QA/QC tools), linked plot selections (inspired by Kaligeos), and a guided practice lesson (inspired by Pyrolite's worked examples). Inspiration is credited in the relevant pages and in the [user guide](docs/USER_GUIDE.md); these are DataDive adaptations, not reproductions of those products.

## What you can do

- Import CSV and Excel files, including one dataset per Excel sheet.
- Keep named datasets in a session library, map fields, clean or calculate values, combine datasets, and query rows.
- Make binary, ternary, REE, multi-element, TAS, AFM, custom, and isotope plots; save settings as portable plot recipes; build multi-panel binary or ternary figures.
- Explore summary statistics, correlations, group comparisons, and multivariate analysis.
- Create a relational GeoPackage database for linked project, locality, sample, material, analytical-run, and measurement records.
- Browse bundled Pyrolite reference compositions.

## Data handling

> **Hosted-session notice:** Files you upload to the hosted app are sent to and processed on the DataDive server. Your work is isolated to your app session and is not saved to shared server library or workspace files. Download a library or workspace backup before the session ends if you want to keep it. For files that must stay on your computer during analysis, run DataDive locally.

Local runs can save the dataset library and workspace under `~/.datadive/`; GeoPackage databases are downloaded as `.gpkg` files.

## Documentation

- [Quick start](docs/QUICK_START.md) — import a file and make a first plot.
- [User guide](docs/USER_GUIDE.md) — workflows, editing, analysis, export, storage, and troubleshooting.
- [Relational database guide](docs/RELATIONAL_DATABASE.md) — the GeoPackage data model and import workflow.

## Credits

Maintained by [Romain Tilhac](https://romaintilhac.github.io). See the [DataDive repository](https://github.com/romaintilhac/DataDive) for source code and project acknowledgements. Consult Pyrolite citation guidance when using its reference data or methods.
