# Real-Time Forest Fire Monitoring System using Satellite Data and Machine Learning

## Project Overview
This project implements an end-to-end, research-style **real-time forest fire monitoring system** that:

- **Ingests** satellite active fire detections from **NASA FIRMS**
- **Predicts fire risk** (probability) using a **Scikit-learn Random Forest**
- **Visualizes detections on a global map** with risk-colored markers
- **Triggers alerts** (console + optional email) for high-risk detections
- Provides an interactive **Streamlit dashboard** for monitoring and analysis

## Problem Statement
Wildfires are increasing in frequency and severity. Early detection and rapid triage of potential hotspots is critical for response planning. Satellite products like NASA FIRMS provide near real-time active fire detections, but decision makers often need:

- A consolidated monitoring dashboard
- A risk score to prioritize response
- Alerts when conditions indicate high risk

This repository demonstrates a modular engineering baseline for that workflow.

## Dataset (NASA FIRMS)
**Source:** NASA FIRMS Active Fire (MODIS C6.1, Global 24h CSV).

- Example endpoint: `https://firms.modaps.eosdis.nasa.gov/data/active_fire/c6.1/csv/MODIS_C6_1_Global_24h.csv`
- Fields used in this project:
  - `latitude`, `longitude` (map location)
  - `brightness`, `scan`, `track` (model features)
  - `confidence` (used as a proxy supervision label)

### Labeling approach (research baseline)
The FIRMS `confidence` value is mapped to \([0, 1]\) as a simple proxy for “fire probability”:

\[
p = \mathrm{clip}(confidence, 0, 100) / 100
\]

A **RandomForestRegressor** is trained to predict \(p\) from \(`brightness`, `scan`, `track`\).

## Architecture (pipeline)
**Data → Weather → ML models → Spread prediction → Analytics → Alerts → Dashboard**

- **`src/fetch_satellite_data.py`**
  - Downloads the FIRMS CSV and stores it at `data/firms_data.csv`
  - Retains temporal fields (e.g. `acq_date`, `acq_time`) when available
- **`src/weather_data.py`**
  - Integrates point forecasts from OpenWeatherMap
  - Adds `weather_temp_c`, `weather_humidity`, `weather_wind_speed_ms` features
- **`src/train_model.py`**
  - Trains a Random Forest on features: `brightness`, `scan`, `track`
  - Uses `confidence` as the proxy label (mapped to \([0, 1]\))
  - Saves the model to `models/fire_risk_model.pkl`
- **`src/predict_fire_risk.py`**
  - Loads the model and generates `fire_probability` for each record
- **`src/fire_spread_prediction.py`**
  - Builds a regression-based fire spread baseline
  - Predicts effective spread radius and future coordinates with `spread_probability`
- **`src/fire_analytics.py`**
  - Computes time series and regional statistics
  - Builds Plotly charts: fires over time, distribution by region, brightness trends
- **`src/alert_system.py`**
  - Triggers console alerts when `fire_probability >= 0.9`
  - Supports **email alerts** (SMTP) and **Telegram alerts**
- **`src/report_generator.py`**
  - Generates daily PDF reports in `reports/fire_report_YYYY_MM_DD.pdf`
- **`ml_models/fire_cnn_model.py`**
  - TensorFlow-based CNN for image-level fire detection
  - Includes Grad-CAM utilities for visual explanations
- **`dashboard/app.py`**
  - Streamlit dashboard with:
    - Global **marker map** colored by risk (red/orange/green)
    - **Global heatmap** based on brightness × fire probability
    - **Predicted spread zones** (future coordinates) as indigo markers
    - Region filtering (Global, India, Brazil, Australia)
    - Weather enrichment toggle
    - Analytics tab with Plotly charts
    - Integrated alert status (console, email, Telegram)

## Repository Structure
```
fire-monitor-dashboard
│
├── data
│   └── firms_data.csv
│
├── models
│   └── fire_risk_model.pkl   # generated after training
│
├── src
│   ├── fetch_satellite_data.py
│   ├── weather_data.py
│   ├── train_model.py
│   ├── predict_fire_risk.py
│   ├── fire_spread_prediction.py
│   ├── fire_analytics.py
│   ├── alert_system.py
│   └── report_generator.py
│
├── ml_models
│   ├── __init__.py
│   └── fire_cnn_model.py
│
├── dashboard
│   └── app.py
│
├── requirements.txt
└── README.md
```

## Installation
From the **project root** (`fire-monitor-dashboard/`):

```bash
python -m venv .venv
```

Activate the environment:

- **Windows (PowerShell):**

```bash
.venv\Scripts\Activate.ps1
```

- **macOS/Linux:**

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## How to Run
### 1) Download latest satellite data
```bash
python -m src.fetch_satellite_data
```

### 2) Train the ML model
```bash
python -m src.train_model
```

This will create:
- `models/fire_risk_model.pkl`

### 3) Generate predictions (optional batch step)
```bash
python -m src.predict_fire_risk --out data/firms_with_predictions.csv
```

### 4) Launch the real-time dashboard
```bash
streamlit run dashboard/app.py
```

### 5) (Optional) Generate spread predictions as a CSV
```bash
python -m src.fire_spread_prediction --data data/firms_data.csv --out data/firms_spread_predictions.csv
```

### 6) (Optional) Generate a daily PDF report
```bash
python -m src.report_generator
```

## Alerts (Console + Email + Telegram)
The dashboard always triggers **console alerts**. High-severity external alerts (email/Telegram) are only sent when `fire_probability >= 0.9`.

Optional email alerts are supported via SMTP environment variables:

- `FIRE_ALERT_SMTP_HOST`
- `FIRE_ALERT_SMTP_PORT`
- `FIRE_ALERT_SMTP_USER`
- `FIRE_ALERT_SMTP_PASSWORD`
- `FIRE_ALERT_FROM_EMAIL`
- `FIRE_ALERT_TO_EMAIL`
- `FIRE_ALERT_USE_TLS` (optional, default `true`)

### Quick setup (Windows PowerShell)
Set environment variables for the current terminal session:

```bash
$env:FIRE_ALERT_SMTP_HOST="smtp.gmail.com"
$env:FIRE_ALERT_SMTP_PORT="587"
$env:FIRE_ALERT_SMTP_USER="your.email@gmail.com"
$env:FIRE_ALERT_SMTP_PASSWORD="your_app_password"
$env:FIRE_ALERT_FROM_EMAIL="your.email@gmail.com"
$env:FIRE_ALERT_TO_EMAIL="destination@email.com"
$env:FIRE_ALERT_USE_TLS="true"
```

Then start the dashboard and use **“Send test email”** in the sidebar:

```bash
streamlit run dashboard/app.py
```

### Telegram alerts

Set the following environment variables:

- `TELEGRAM_BOT_TOKEN`
- `TELEGRAM_CHAT_ID`

Once configured, the dashboard will include Telegram status in the sidebar and use Telegram for high-risk alerts.

### Notes for alerting
- Some email providers (e.g., Gmail) require an **App Password** and/or additional security settings to allow SMTP login.
- The dashboard deduplicates alert sends so it won’t email or message repeatedly on every Streamlit rerun unless the alert state changes.

## Example Dashboard Screenshots
Add your screenshots here after running the app:

- `docs/screenshots/map.png`
- `docs/screenshots/alerts.png`
- `docs/screenshots/stats.png`

(Tip: capture the map + histogram + alerts panel for a strong portfolio README.)

## Future Improvements
- Replace proxy label with **historical fire outcomes** or **ground truth incident datasets**
- Add **weather + vegetation + topography** covariates (wind, humidity, NDVI, elevation)
- Use **spatiotemporal modeling** (sequence models, graph models, or ConvLSTM over gridded tiles)
- Add **streaming ingestion** (scheduled polling + incremental updates + deduplication)
- Add **geofencing** and region-specific alert routing
- Add **model monitoring** (drift detection, calibration curves, reliability diagrams)

---

### Notes
- FIRMS endpoints can occasionally be rate-limited or temporarily unavailable. If download fails, re-try later or use the included small sample `data/firms_data.csv` to validate the pipeline locally.
