# Changelog: Energy Load Forecasting Project

## Data Pipeline

### Segment Filtering (Fair Comparison)
- **Problem**: TFT internally filtered small segments while baselines (RF, ARIMA, ETS) saw noisy fragmented data
- **Solution**: Moved filtering to `data_combine.py` with `min_segment_hours=168` (1 week minimum)
- **Impact**: All models now see identical cleaned data
- **Files**: `dashboard/data_combine.py`, `src/timeseries_forecasting/models/tft_model.py`

### Gap-Aware Windowing
- **Problem**: Training windows could cross data gaps, causing target leakage
- **Solution**: Introduced `group_id = series_id + "_" + segment_id` to prevent windows spanning gaps
- **Files**: `dashboard/data_combine.py`, `src/timeseries_forecasting/models/tft_model.py`

### Time Index Consistency
- **Problem**: `time_idx` computed differently in training vs production would break inference
- **Solution**: Fixed global epoch `TIME_IDX_EPOCH = 2019-01-01 00:00:00` in config, `reference_start` persisted to MLflow
- **Files**: `src/timeseries_forecasting/config.py`, `src/timeseries_forecasting/models/tft_model.py`

### Outlier Detection
- **Threshold**: 500 kWh
- **Analysis**: Normal values range 15-205 kWh across all nodes
- **Node3 outliers**: 31 extreme values (up to 1,000,000 kWh) - clear sensor errors
- **Validation**: No values between 250-500 kWh exist; threshold safely separates valid data from errors
- **Files**: `dashboard/data_combine.py`

---

## TFT Model

### Future Weather as Known Covariate
- **Problem**: Weather treated as unknown (encoder-only) despite forecasts being available in production
- **Solution**: Added `TFT_USE_FUTURE_WEATHER=True` to treat weather as known future covariate
- **Rationale**: 72-hour weather forecasts are reliably available; this is production-realistic
- **Files**: `src/timeseries_forecasting/config.py`, `src/timeseries_forecasting/models/tft_model.py`

### GroupNormalizer Compatibility
- **Problem**: `GroupNormalizer(groups=...)` must be subset of `TimeSeriesDataSet(group_ids=...)`
- **Solution**: `groups=["series_id"]` normalizes per-station while `group_ids=["series_id", "group_id"]` handles gap-aware windowing
- **Files**: `src/timeseries_forecasting/models/tft_model.py`

### NaNLabelEncoder for Unseen Categories
- **Problem**: New segments in val/test caused encoder crashes
- **Solution**: `NaNLabelEncoder(add_nan=True)` for `series_id` and `group_id` categorical encoders
- **Files**: `src/timeseries_forecasting/models/tft_model.py`

### Missing Value Handling (Bug Fix)
- **Problem**: NaN values in weather/calendar columns caused inference errors
  - Categorical columns (`Wetter`, `Wochentag`, `Tag_Typ`) filled with `-1` caused "Unknown category '-1' encountered"
  - Numeric columns (`temperature_2m (°C)`, `cloud_cover (%)`, `wind_speed_100m (km/h)`) with NaN caused "NA values are not allowed"
- **Root cause**: The `-1` fill value was not seen during training; numeric NaN values rejected by TimeSeriesDataSet
- **Solution**: Changed to `ffill().bfill()` within each series for all weather/calendar columns - uses valid values from adjacent timestamps
- **Files**: `src/timeseries_forecasting/models/tft_model.py` (both `prepare_data()` and `prepare_production_data()`)

### time_idx Epoch Consistency (Critical Bug Fix)
- **Problem**: `prepare_production_data()` used `model.reference_start` (2019-01-08) for time_idx, but training CSV used `TIME_IDX_EPOCH` (2019-01-01)
- **Impact**: Same timestamp would get different time_idx values in training vs inference, causing model predictions to be misaligned
- **Root cause**: `prepare_production_data()` computed `time_idx = (ds - reference_start)` but training data used `time_idx = (ds - TIME_IDX_EPOCH)`
- **Solution**: Changed `prepare_production_data()` to use `TIME_IDX_EPOCH` directly, removing the `reference_start` parameter
- **Files**: `src/timeseries_forecasting/models/tft_model.py`, `src/timeseries_forecasting/api/inference_server.py`, `src/timeseries_forecasting/api/run_demo.py`

### Production Inference Pipeline
- **Problem**: No clear path from trained model to production deployment
- **Solution**: Added `load_from_mlflow()` and `prepare_production_data()` static methods
- **Artifacts saved**: `training_dataset.pkl`, `model_config.pkl`, `best_model.ckpt`
- **Files**: `src/timeseries_forecasting/models/tft_model.py`

---

## Inference API

### FastAPI REST Server
- **Purpose**: Production-ready API for serving TFT predictions
- **Framework**: FastAPI + Uvicorn
- **Files**: `src/timeseries_forecasting/api/inference_server.py`

### Endpoints
| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check with GPU/model status |
| `/model/info` | GET | Model config, features, prediction stats |
| `/model/features` | GET | Required input features documentation |
| `/predict` | POST | Generate predictions with quantile uncertainty |
| `/predict/batch` | POST | Batch predictions for multiple requests |

### Response Features
- **Quantile predictions**: q10, q25, q50 (median), q75, q90
- **Uncertainty interval**: `prediction_interval_width = q90 - q10`
- **Metadata**: Latency, input stats, model version
- **Monitoring**: Request counts, average latency tracking

### Usage
```bash
# Start server
python -m timeseries_forecasting.api.inference_server --run-id <MLFLOW_RUN_ID>

# Or with uvicorn
uvicorn timeseries_forecasting.api.inference_server:app --host 0.0.0.0 --port 8000
```

### Standalone Demo Script
- **Purpose**: Console-based demo that outputs structured JSON for dashboard integration
- **File**: `src/timeseries_forecasting/api/run_demo.py`
- **Features**:
  - Loads model directly from MLflow (no separate API server needed)
  - Steps through test data simulating hourly forecasts
  - Outputs JSON to `dashboard/data/` for external dashboard consumption
  - Supports `--json-only` flag for machine-readable output (piping)
  - Console output includes predictions, metrics, anomalies

```bash
# Basic usage
python -m timeseries_forecasting.api.run_demo --run-id 7bcda47c87384298ba81866bd77a1e8e

# With options
python -m timeseries_forecasting.api.run_demo \
    --run-id <RUN_ID> \
    --series node1_with_weather \
    --n-steps 5 \
    --interval 1.0

# JSON-only mode (for dashboard integration)
python -m timeseries_forecasting.api.run_demo --run-id <RUN_ID> --json-only
```

- **JSON Output Structure** (saved to `dashboard/data/latest_forecast.json`):
```json
{
  "step": 1,
  "series_id": "node1_with_weather",
  "forecast_origin": "2021-10-01 00:00:00",
  "timestamp": "2026-01-22T...",
  "summary": {
    "n_predictions": 72,
    "metrics": {"mae": 8.5, "rmse": 10.2, "mape": 9.5},
    "anomaly_count": 2
  },
  "chart_data": {
    "timestamps": ["2021-10-01T01:00:00", ...],
    "predictions": [85.2, 87.1, ...],
    "q10": [72.1, ...],
    "q90": [101.3, ...],
    "actuals": [84.5, null, ...]
  },
  "anomalies": [...]
}
```

### Real-time Simulation (Legacy)
- **Purpose**: Simulate production deployment using test data as "live" data
- **File**: `src/timeseries_forecasting/api/simulate_realtime.py`
- **Features**:
  - Steps through test data hour-by-hour
  - Makes rolling forecasts at configurable intervals (default: daily)
  - Compares predictions vs actuals in real-time
  - Detects anomalies (actuals outside q10-q90 interval)
  - Tracks accuracy by forecast horizon (1h, 6h, 12h, 24h, 48h, 72h)
  - Saves detailed logs for analysis

```bash
# Run simulation (requires API server running)
python -m timeseries_forecasting.api.simulate_realtime --n-steps 10 --step-hours 24
```

### Dashboard Integration Endpoints
- **Purpose**: Provide structured data for Plotly/Dash dashboard visualization
- **Endpoints**:

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/dashboard/series` | GET | Available series for dropdown |
| `/dashboard/forecast` | POST | Forecast with Plotly-ready chart data |
| `/dashboard/metrics/history` | GET | Aggregated prediction stats |
| `/dashboard/simulate` | POST | One-click demo forecast from test data |

- **Response structure for `/dashboard/forecast`**:
```json
{
  "chart_data": {
    "timestamps": ["2021-10-01T00:00:00", ...],
    "predictions": [85.2, 87.1, ...],
    "actuals": [84.5, null, ...],
    "q10": [72.1, ...], "q90": [101.3, ...]
  },
  "summary": {
    "metrics": {"mae": 8.5, "mape": 9.2, "coverage_90": 92.5}
  },
  "anomalies": {"count": 2, "items": [...]}
}
```

---

## Evaluation Methodology

### Forecast Horizon Fairness
- **Observation**: RF uses 1-step-ahead with precomputed lag features (oracle); TFT predicts 72 steps ahead
- **Status**: Documented as methodological difference; RF's approach is valid for rolling production forecasts
- **Note**: Direct MAPE comparison requires understanding this distinction

### Node3 Data Quality
- **Problem**: Node3 has 15 segments (vs 6 for others), 31 outliers replaced, resulting in ~29% MAPE
- **Root cause**: Excessive fragmentation from equipment/sensor issues
- **Solution**: `min_segment_hours` filtering removes tiny fragments; remaining issues are data source quality

---

## MLflow Tracking

### Experiment Organization
- **Experiment**: `Load_Forecasting`
- **TFT runs**: Parent run `TFT_Global` with nested per-series evaluation runs
- **Artifacts**: Model checkpoint, training dataset, config with `reference_start`

### Reproducibility
- **Data hash**: Logged for each run
- **Random seeds**: Global `RANDOM_STATE=42` applied to numpy, random, torch
- **Config persistence**: All hyperparameters logged as MLflow params

---

## Configuration Summary

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| `FORECAST_HORIZON` | 72 hours | 3-day ahead prediction |
| `TFT_MAX_ENCODER_LENGTH` | 336 hours | 14 days history |
| `TFT_USE_FUTURE_WEATHER` | True | Weather forecasts available |
| `TFT_USE_LAG_FEATURES` | False | Redundant for attention-based model |
| `min_segment_hours` | 168 hours | Filter segments < 1 week |
| `outlier_threshold` | 500 kWh | Catches sensor errors (max normal ~205 kWh) |
| `TIME_IDX_EPOCH` | 2019-01-01 | Fixed reference for production |
