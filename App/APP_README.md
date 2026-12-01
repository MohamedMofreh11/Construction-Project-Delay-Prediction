# Construction Project Delay Analysis App

The Streamlit app is grouped in this `App` folder. Keep this folder inside the project root, alongside `data`, `src`, `reports`, `notebooks`, and `venv`.

## Files

- `app.py`: Streamlit user interface.
- `app_core.py`: data loading and historical-association risk-index logic.
- `START_APP.bat`: starts the app using the project's existing `venv`.
- `requirements_app.txt`: Streamlit dependency list.

## Start on Windows

Double-click `START_APP.bat` from this folder. The launcher resolves the project root one directory above `App`, uses the root `venv`, and loads project data from the root `data/processed` folder.

PowerShell alternative from the project root:

```powershell
$env:PYTHONPATH = (Get-Location).Path
.\venv\Scripts\python.exe -m pip install -r App\requirements_app.txt
.\venv\Scripts\python.exe -m streamlit run App\app.py
```

## Methodology note

The Project Risk Assessment is a Historical Association Risk Index based on observed group delay rates. It is not a trained machine-learning prediction or a calibrated probability. The dataset is synthetic. The revised 40% delay target was recalibrated using a composite score from selected risk indicators plus random noise; the exact selected-feature list is not archived. Results describe the simulation design, not measured industry relationships.


## Risk_Level source limitation

`Risk_Level` is present in the original feature source and is not generated from `Delayed` by the merge code. However, its original synthetic-source generation formula is not documented. The revised 40% target was generated using a composite risk score from selected indicators plus random noise, but the exact selected-feature list was not archived. Therefore, possible overlap cannot be ruled out. The app keeps `Risk_Level` in the exploratory all-50 ranking but excludes it from the primary 49-feature ranking and default assessment index.

## Synthetic scenario limitation

The project data are simulated. The 40% delay rate is a designed scenario, not an observed industry benchmark. Correlation and relative association shares describe the generated scenario; they are not causal contributions, measured industry effects, or model feature importance. Several fields describe conditions during execution, so the assessment is not validated as a forecast made at project initiation.
