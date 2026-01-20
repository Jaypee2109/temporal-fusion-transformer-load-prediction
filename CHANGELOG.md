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

### Production Inference Pipeline
- **Problem**: No clear path from trained model to production deployment
- **Solution**: Added `load_from_mlflow()` and `prepare_production_data()` static methods
- **Artifacts saved**: `training_dataset.pkl`, `model_config.pkl`, `best_model.ckpt`
- **Files**: `src/timeseries_forecasting/models/tft_model.py`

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
