# Changelog: Energy Load Forecasting Project

## Feature Engineering (Performance Optimization)

### Fourier Temporal Encoding
- **Problem**: Raw `hour_of_day` (0-23) and `day_of_year` (1-366) have discontinuity issues for neural networks
- **Solution**: Added Fourier encoding: `hour_sin`, `hour_cos`, `day_sin`, `day_cos`
- **Formula**: `sin(2π * value / period)` and `cos(2π * value / period)`
- **Benefit**: Preserves cyclicity (hour 23 ≈ hour 0, day 365 ≈ day 1)
- **Files**: `dashboard/data_combine.py`, `src/timeseries_forecasting/models/tft_model.py`

### Model-Specific Feature Handling
- **TFT**: Uses Fourier features (`hour_sin/cos`, `day_sin/cos`) - better for attention-based learning
- **RF**: Uses raw integers (`hour_of_day`, `day_of_year`) - tree splits handle discontinuity naturally
- **Both models**: Use categorical `day_of_week` (1-7) and `day_type` (0-3)

### Calendar Features Audit
- **`day_of_week`** (1-7): Kept as categorical - each weekday has distinct patterns
- **`day_type`** (0-3): Kept as categorical - excellent 4-level encoding:
  - 0 = regular weekday
  - 1 = weekend (Sat/Sun)
  - 2 = pre-holiday
  - 3 = holiday
- **`month`**: Dropped - redundant with Fourier `day_sin/cos` (annual cycle)
- **`is_weekend`**: Dropped - redundant with `day_type` categorical

### Lagged Weather Features - Not Added
- **Decision**: Skipped after analysis
- **Rationale**: Temperature covariate already captures seasonal driver; lagged weather adds complexity without clear benefit for 72h forecast horizon

### Weather Code Handling
- **Type**: Categorical (0, 1, 2)
- **Processing**: Converted to string for TFT embedding (`float → int → str`)
- **Classification**: Known covariate when `TFT_USE_FUTURE_WEATHER=True`

---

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

### Learning Rate Optimization
- **Problem**: Default LR=0.03 too aggressive for transformer architecture with Fourier features
- **Observation**: With LR=0.03 + Fourier features, node1 regressed (MAPE 12.95% → 13.18%)
- **Solution**: Reduced learning rate from 0.03 to 0.01
- **Experiments**:

| LR | Patience | Avg MAPE | Result |
|----|----------|----------|--------|
| 0.03 | 5 | 11.05% | ❌ Unstable (node1 regressed) |
| **0.01** | **5** | **9.87%** | ✅ **Optimal** |
| 0.001 | 10 | 12.15% | ❌ Too slow (underfit) |

- **Best results** (LR=0.01):

| Node | Baseline MAE | Baseline MAPE | Optimized MAE | Optimized MAPE | Improvement |
|------|--------------|---------------|---------------|----------------|-------------|
| node1 | 11.43 | 12.95% | 9.69 | 10.92% | -2.03% |
| node2 | 9.51 | 11.09% | 8.68 | 10.48% | -0.61% |
| node3 | 8.13 | 9.57% | 6.67 | 8.22% | -1.35% |
| **Avg** | **9.69** | **11.20%** | **8.35** | **9.87%** | **-1.33%** |

- **Files**: `src/timeseries_forecasting/config.py`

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
| `TFT_LEARNING_RATE` | 0.01 | Stable training with Fourier features |
| `TFT_USE_FUTURE_WEATHER` | True | Weather forecasts available |
| `TFT_USE_LAG_FEATURES` | False | Redundant for attention-based model |
| `min_segment_hours` | 168 hours | Filter segments < 1 week |
| `outlier_threshold` | 500 kWh | Catches sensor errors (max normal ~205 kWh) |
| `TIME_IDX_EPOCH` | 2019-01-01 | Fixed reference for production |

---

## Feature Summary

### Temporal Features
| Feature | Type | TFT | RF | Notes |
|---------|------|-----|-----|-------|
| `hour_of_day` | int [0-23] | - | ✅ | Raw integer for tree splits |
| `day_of_year` | int [1-366] | - | ✅ | Raw integer for tree splits |
| `hour_sin/cos` | float [-1,1] | ✅ | - | Fourier encoding for cyclicity |
| `day_sin/cos` | float [-1,1] | ✅ | - | Fourier encoding for cyclicity |

### Calendar Features (Both Models)
| Feature | Type | Values | Notes |
|---------|------|--------|-------|
| `day_of_week` | categorical | 1-7 | Mon(1) to Sun(7), ISO convention |
| `day_type` | categorical | 0-3 | 0=weekday, 1=weekend, 2=pre-holiday, 3=holiday |

### Weather Features
| Feature | Type | TFT Classification | Notes |
|---------|------|-------------------|-------|
| `temperature_2m (°C)` | float | Known real* | Primary seasonal driver |
| `cloud_cover (%)` | float | Known real* | Solar/heating proxy |
| `wind_speed_100m (km/h)` | float | Known real* | HVAC load impact |
| `weather_code` | categorical | Known cat* | 0/1/2 weather type |

*Known if `TFT_USE_FUTURE_WEATHER=True` (weather forecasts available in production)
