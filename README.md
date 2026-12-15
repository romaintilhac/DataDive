# DataDive

Bring datasets together. Explore. Turn them into clear figures. It combines a Streamlit interface with pandas, Plotly, M3G reference database handling, and Pyrolite analysis tools.

## Run locally

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) once, then from this folder:

```bash
uv sync --locked
uv run streamlit run app.py
```

Open the local address printed in the terminal. The first run installs the pinned Python dependencies; later runs reuse the environment. A conventional Python installation also works with `python -m pip install -r requirements.txt` followed by `streamlit run app.py`.

## Start with your data

1. **File upload** imports CSV or Excel files as named raw datasets.
2. **Data mapping** identifies sample metadata and measurement columns and saves a mapped copy.
3. **Manage library** edits rows and columns, combines datasets, and validates M3G database updates.
4. **Data processing** cleans values and calculates geochemical parameters.
5. **Data query** saves filtered subsets as named datasets.
6. **Plots & diagrams** builds binary, ternary, REE, classification, and custom ratio plots. Add chosen plots to the gallery to assemble Cartesian multi-panel figures.
7. **Statistical analysis** explores summaries, correlations, group comparisons, and multivariate patterns.

Online database search is under development. The shipped M3G original is read-only; map and validate incoming datasets before updating an editable local or personal M3G library. See the [user guide](docs/USER_GUIDE.md) for workflow instructions.

## Data privacy and sharing

For unpublished or sensitive data, run DataDive locally: the analysis stays on the computer running the app. A hosted deployment processes uploaded data on the hosting service. To share a hosted version with students, publish this repository to GitHub and deploy `app.py` with Streamlit Community Cloud; keep private or sensitive datasets out of that hosted app.

## M3G composition model

DataDive incorporates the M3G composition, database, and update APIs and bundled CSV reference tables. The standalone M3G checkout remains separate. The integrated package keeps its public Python namespace as `m3g` and existing `~/.m3g/` data directory for compatibility.

## Credits

Maintained by Romain Tilhac. See the [DataDive GitHub repository](https://github.com/romaintilhac/DataDive) for source code and project acknowledgements. When publishing work that uses M3G or Pyrolite data and methods, follow their respective citation guidance.
