# DataDive

DataDive is a student-friendly workspace for importing, processing, plotting, and comparing geochemical data. It combines the Streamlit exploration app with the CSV-backed M3G composition model and Pyrolite analysis tools.

## Run locally

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) once, then from this folder:

```bash
uv sync --locked
uv run streamlit run app.py
```

Open the local address printed in the terminal. The first run installs the pinned Python dependencies; later runs reuse the environment. A conventional Python installation also works with `python -m pip install -r requirements.txt` followed by `streamlit run app.py`.

## Start with your data

1. Open **Data Upload** to load CSV or Excel files.
2. Open **Composition Library** to inspect bundled reference compositions or import a cited CSV table. Map the sample name and reference columns, choose the material type, and mark metadata such as lithology or locality.
3. Validate the import, then save it as a personal library or send its records to DataDive analysis.
4. Open **Plots & diagrams** for scatter, Harker, REE, classification, and custom ternary plots. Scatter plots support editable axis labels and per-group colors.

Personal libraries use the existing M3G data directory at `~/.m3g/`, so DataDive can reopen libraries created by the standalone M3G project. Imported source files are not changed. The bundled comparison tables in the legacy upload page are teaching examples. Live PetDB, EarthChem, GEOROC, and GeoReM connectors are still planned and are not represented as working searches.

## Data privacy and sharing

For unpublished or sensitive data, run DataDive locally: the analysis stays on the computer running the app. A hosted deployment processes uploaded data on the hosting service. To share a hosted version with students, publish this repository to GitHub and deploy `app.py` with Streamlit Community Cloud; keep private or sensitive datasets out of that hosted app.

## M3G composition model

DataDive incorporates the M3G composition, database, and update APIs and bundled CSV reference tables. The standalone M3G checkout remains separate. The integrated package keeps its public Python namespace as `m3g` and existing `~/.m3g/` data directory for compatibility.
