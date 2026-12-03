# CIPHER — Network Threat Intelligence Lab | Day 21/60

A dark security-operations-centre styled Streamlit application for **defensive** analysis of network flow telemetry. Uses synthetic data and Isolation Forest anomaly detection; **flags are not proof of malicious activity**.

## Features
- Command Center with telemetry KPIs, traffic pulse, service exposure, and alert queue
- Traffic Explorer with filtering, duration-vs-volume plots, port activity, and flow table
- Threat Investigation with ranked alerts, selected connection details, and feature comparisons
- Data & Export with CSV upload, schema validation, and CSV/JSON reports
- 2,200 reproducible synthetic flows, no external dataset or API key required

## Setup (Windows PowerShell)
```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

If activation is blocked, run `Set-ExecutionPolicy -Scope Process Bypass` and activate again. Visit http://localhost:8501 if a browser does not open.

## CSV schema
Required numeric columns: `duration_ms`, `bytes_sent`, `bytes_received`, `packets`, `dest_port`, `failed_attempts`.

Optional columns: `timestamp`, `source_ip`, `destination_ip`, `service`, `protocol`. The app drops records with invalid required numeric fields or invalid timestamps. At least 30 valid rows are required. Do not upload sensitive production traffic unless permitted and appropriately handled.

## Methodology and limitations
The app log-transforms positive skewed volume and duration features, standardizes all six numeric features, and fits `sklearn.ensemble.IsolationForest` to the **currently active dataset**. `contamination` controls the expected proportion of flags. This is an unsupervised outlier detector, not an intrusion-classification model; scores cannot establish malicious intent or estimate attack probability. Uploaded data is processed locally by the Streamlit server.

## Notes
The application includes `.streamlit/config.toml` with a dark theme and `headless=false` to attempt opening a browser. The interface uses external Google Fonts when available and falls back to local sans-serif fonts otherwise.
