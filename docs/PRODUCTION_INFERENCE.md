# Production Deployment Guide

This guide covers how to deploy and use the TFT model in production: the inference API, the dashboard, and programmatic model loading.

---

## 1. Starting the API Server

```bash
# Start with a trained model from MLflow
python -m timeseries_forecasting serve --run-id <MLFLOW_RUN_ID>

# Example
python -m timeseries_forecasting serve --run-id 7bcda47c87384298ba81866bd77a1e8e

# Custom port/host
python -m timeseries_forecasting serve --run-id <ID> --port 8000 --host 0.0.0.0
```

The server loads the TFT model once at startup, then serves predictions via REST API:
- **API**: http://localhost:8000
- **Interactive docs**: http://localhost:8000/docs (Swagger UI)

### Finding the Run ID

- Check the MLflow UI: `python -m timeseries_forecasting mlflow` (http://localhost:5000)
- Look at console output after training
- Use the API: `mlflow.search_runs(experiment_names=["Load_Forecasting"])`

---

## 2. API Reference

### 2.1 Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check (model loaded, GPU status) |
| `/model/info` | GET | Model configuration, hyperparameters, features |
| `/model/features` | GET | Required input features with types and descriptions |
| `/predict` | POST | Generate predictions with quantile uncertainty |
| `/predict/batch` | POST | Batch predictions for multiple series |
| `/dashboard/series` | GET | Available series for UI dropdowns |
| `/dashboard/forecast` | POST | Plotly-ready forecast with actuals and metrics |
| `/dashboard/simulate` | POST | Demo forecast using test data (for UI testing) |
| `/dashboard/metrics/history` | GET | Historical prediction performance stats |

### 2.2 Response Format

The `/dashboard/forecast` and `/dashboard/simulate` endpoints return:

```json
{
  "chart_data": {
    "timestamps": ["2024-10-01T01:00:00", "..."],
    "predictions": [85.2, 87.1, "..."],
    "q10": [72.1, "..."],
    "q90": [101.3, "..."],
    "actuals": [84.5, null, "..."]
  },
  "summary": {
    "metrics": {"mae": 7.39, "rmse": 9.62, "mape": 8.55},
    "n_predictions": 72
  },
  "simulation_info": {
    "forecast_start": "2024-10-01T01:00:00",
    "forecast_end": "2024-10-04T00:00:00"
  },
  "window_info": {
    "current_index": 0,
    "total_windows": 890,
    "has_previous": false,
    "has_next": true
  },
  "anomalies": {"count": 2, "items": ["..."]}
}
```

### 2.3 Quick Test

```bash
# Health check
curl http://localhost:8000/health

# Model info
curl http://localhost:8000/model/info

# Available series
curl http://localhost:8000/dashboard/series

# Simulate forecast
curl -X POST "http://localhost:8000/dashboard/simulate?series_id=node1_with_weather"
```

### 2.4 Configuration

| Environment Variable | Default | Description |
|---------------------|---------|-------------|
| `TFT_RUN_ID` | - | MLflow run ID (alternative to `--run-id` flag) |
| `TFT_TRACKING_URI` | `./mlruns` | MLflow tracking URI |
| `FORECAST_API_URL` | `http://localhost:8000` | Used by dashboard to connect to API |

---

## 3. Dashboard

### 3.1 Starting the Dashboard

```bash
cd dashboard
python app.py
# Dashboard at http://localhost:8050
```

For **Live API mode**, start the API server first in a separate terminal.

### 3.2 Pages

| Page | Description |
|------|-------------|
| **Home** | Project overview and system status |
| **Data Analysis** | Exploratory data visualizations of historical consumption |
| **Model Comparison** | Side-by-side comparison of TFT vs baseline model metrics |
| **Prediction** | Interactive forecasting interface with two modes |

### 3.3 Prediction Page

The prediction page is the core feature. It supports two modes:

#### Demo Mode (No API Required)

- Uses hardcoded historical date range (2021-10-22 to 2021-10-24)
- Displays actuals as "forecasts" with computed confidence intervals
- Useful for testing dashboard layout and SLP comparison without running the API

#### Live API Mode (Requires API Server)

- Calls `/dashboard/simulate` endpoint for real TFT predictions
- Shows actual TFT quantile predictions (q10, q50, q90) as confidence bands
- Displays real-time metrics (MAE, MAPE) from the API response
- **Window Navigation**: Step through test data windows using Previous/Next buttons
  - 890 valid forecast windows with 24-hour step size
  - Window position displayed as "Window: 1 / 890"
  - Simulates production deployment with historical test data

#### SLP Comparison

Both modes support Standard Load Profile (SLP) overlay:

- **Configurable modes**: Month, DayType, Weather (multi-select)
- SLP is computed from historical data for the forecast window
- Visual overlay on the prediction chart (dashed purple line)

#### Anomaly Alerts

- **Trigger condition**: SLP drops below the lower prediction bound
  - Demo mode: SLP < computed CI lower band
  - API mode: SLP < TFT q10 quantile
- **Alert display**: Modal popup listing affected timestamps
- **Visual indicator**: Yellow highlighted hours in the chart

#### API Status Indicator

- Shows connection status: "API: Online (245ms)" or "API: Offline"
- Displays MAE and MAPE when metrics are available
- Falls back to Demo mode gracefully when API is unavailable

### 3.4 API Client Module

The dashboard communicates with the API server via `dashboard/api_client.py`:

```python
from api_client import get_client

client = get_client("http://localhost:8000")

# Check API availability
if client.is_available():
    # Get available series
    series = client.get_available_series()

    # Get forecast for a specific series
    result = client.simulate_forecast("node1_with_weather")

    # Navigate through windows
    result = client.simulate_forecast("node1_with_weather", window_index=5)
```

**Key methods**:

| Method | Description |
|--------|-------------|
| `is_available()` | Check if API server is running and model is loaded |
| `get_available_series()` | List of series IDs for dropdown |
| `simulate_forecast(series_id, window_index)` | Get forecast from test data |
| `forecast_from_data(data, series_id)` | Get forecast from provided historical data |
| `get_model_info()` | Model configuration and metadata |

---

## 4. Production Data Requirements

### 4.1 Required Input Columns

| Column | Type | Description |
|--------|------|-------------|
| `series_id` | str | Node identifier (e.g., `"node1_with_weather"`) |
| `ds` | datetime | Timestamp (hourly) |
| `kWh` | float | Target variable (can be NaN for pure forecasting) |
| `temperature_2m (°C)` | float | Air temperature |
| `cloud_cover (%)` | float | Cloud coverage |
| `wind_speed_100m (km/h)` | float | Wind speed |
| `weather_code` | int/str | Weather type (0=dry, 1=rain, 2=snow) |
| `day_of_week` | int/str | ISO weekday 1-7 (Mon=1, Sun=7) -- auto-computed if missing |
| `day_type` | int/str | 0=weekday, 1=weekend, 2=pre-holiday, 3=holiday -- auto-computed if missing |

**Note**: `day_of_week` and `day_type` are auto-computed from timestamps if not provided. Auto-computed `day_type` only distinguishes weekday (0) vs weekend (1); holiday detection requires external calendar data.

### 4.2 Encoder Window Requirement

TFT needs **336 hours (14 days)** of historical data before the first prediction.

- To predict at `2026-01-14 12:00`, provide data from `2026-01-01 00:00` onwards
- The encoder + prediction window requires 408 rows total (336 encoder + 72 decoder)

### 4.3 Time Index Consistency

A fixed global epoch ensures train/production alignment:

```python
from timeseries_forecasting.config import TIME_IDX_EPOCH
# TIME_IDX_EPOCH = pd.Timestamp("2019-01-01 00:00:00")

time_idx = int((timestamp - TIME_IDX_EPOCH).total_seconds() // 3600)
```

The `prepare_production_data()` method handles this automatically.

---

## 5. Loading Model from MLflow

```python
from timeseries_forecasting.models.tft_model import TFTForecaster
import pandas as pd

# 1. Load trained model
model = TFTForecaster.load_from_mlflow("7bcda47c87384298ba81866bd77a1e8e")

# 2. Prepare production data (handles time_idx, Fourier features, segments)
df_live = pd.read_csv("live_data.csv")
df_prepared = model.prepare_production_data(df_live)

# 3. Generate predictions with quantiles
predictions = model.predict_with_quantiles(
    {"data": df_prepared, "test_cutoff_idx": df_prepared["time_idx"].min()},
    series_id="node1_with_weather"
)

# Returns: timestamps, predictions, q10, q25, q50, q75, q90
```

### Custom Tracking URI

```python
model = TFTForecaster.load_from_mlflow(
    run_id="your-run-id",
    tracking_uri="http://mlflow-server:5000"
)
```

---

## 6. Troubleshooting

### "KeyError: time_idx"

Use `model.prepare_production_data(df)` to create `time_idx` from timestamps. Do not compute it manually.

### "No predictions returned"

Insufficient encoder history. Ensure at least 336 hours (14 days) of data before the prediction start.

### "group_id not found"

Missing `segment_id` or `group_id` columns. Use `prepare_production_data()` which creates these automatically.

### "filters should not remove entries"

Series ID format mismatch between training data and inference data. The API handles this automatically via prefix mapping. If using the model directly, check that `series_id` values match the training data format.

### API returns 500 error

Check server logs. Common causes:
- Model not loaded (check `/health` endpoint)
- Input data missing required columns
- Data window spans a gap in the time series

### Dashboard shows "API: Offline"

- Verify the API server is running (`curl http://localhost:8000/health`)
- Check `FORECAST_API_URL` environment variable matches the server address
- The dashboard falls back to Demo mode automatically
