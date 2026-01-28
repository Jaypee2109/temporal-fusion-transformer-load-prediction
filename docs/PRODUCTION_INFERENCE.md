# TFT Production Inference Guide

This guide explains how to use the trained TFT model for production inference on new data (e.g., data from 2026).

## Loading a Trained Model from MLflow

After training, the model is automatically saved to MLflow. To load it for inference:

```python
from timeseries_forecasting.models.tft_model import TFTForecaster

# Load from MLflow using the run ID (find this in MLflow UI or logs)
model = TFTForecaster.load_from_mlflow("your-run-id-here")

# Or specify a custom tracking URI
model = TFTForecaster.load_from_mlflow(
    run_id="your-run-id-here",
    tracking_uri="http://mlflow-server:5000"
)
```

**Finding the Run ID:**
- Check the MLflow UI at `http://localhost:5000` (or run `mlflow ui`)
- Look in the console output after training
- Use MLflow API: `mlflow.search_runs(experiment_names=["Load_Forecasting"])`

## Key Concept: Global `time_idx` Epoch

Our TFT implementation uses a **fixed epoch** for `time_idx` calculation:

```python
TIME_IDX_EPOCH = pd.Timestamp("2019-01-01 00:00:00")
time_idx = floor((timestamp - TIME_IDX_EPOCH) / 1 hour)
```

This ensures:
- ✅ Training data and production data use the **same** `time_idx` calculation
- ✅ No need to track "last training index"
- ✅ Reproducible preprocessing across all environments
- ✅ Production-ready inference on future dates

## Production Inference Example

### 1. Load Trained Model

```python
from timeseries_forecasting.models.tft_model import TFTForecaster
import pandas as pd

# Load model from MLflow (recommended)
model = TFTForecaster.load_from_mlflow("your-run-id-here")
```

### 2. Prepare Production Data

```python
from timeseries_forecasting.utils.data_utils import prepare_production_data

# Load production data from your API, database, or CSV
# Required columns: series_id, timestamp, kWh (and optional covariates)
df_production = pd.read_csv("production_data_2026.csv")

# Example structure:
# series_id               ds                   kWh  temperature_2m (°C)  ...
# node1_with_weather  2026-01-14 10:00:00   125.3              15.2      ...
# node1_with_weather  2026-01-14 11:00:00   130.1              15.8      ...
# node2_with_weather  2026-01-14 10:00:00   98.7               15.2      ...

# Preprocess using the same logic as training
df_prepared = prepare_production_data(
    df_production,
    series_id_col="series_id",  # Your series identifier column name
    timestamp_col="ds",          # Your timestamp column name
    target_col="kWh"            # Your target variable column name
)

# df_prepared now has: series_id, ds, time_idx, segment_id, group_id, kWh, [covariates]
```

### 3. Make Predictions

```python
# Prepare data dictionary (same format as training)
data_dict = {
    "data": df_prepared,
    "test_cutoff_idx": df_prepared["time_idx"].min(),  # Start of production period
}

# Make predictions for all series
predictions_all = model.predict(data_dict)

# Or for a specific series
predictions_node1 = model.predict(data_dict, series_id="node1_with_weather")

# predictions is a pandas Series with DatetimeIndex
print(predictions_node1)
# 2026-01-14 10:00:00    127.8
# 2026-01-14 11:00:00    132.4
# ...
```

### 4. Complete Example

```python
import pandas as pd
from timeseries_forecasting.models.tft_model import TFTForecaster
from timeseries_forecasting.utils.data_utils import prepare_production_data

# 1. Load trained model from MLflow
model = TFTForecaster.load_from_mlflow("your-run-id-here")

# 2. Load production data (e.g., from API)
df_live = pd.DataFrame({
    'series_id': ['node1_with_weather'] * 48,  # 48 hours of data
    'ds': pd.date_range('2026-01-14 00:00:00', periods=48, freq='H'),
    'kWh': [120.5, 125.3, 130.1, ...],  # Actual values
    'temperature_2m (°C)': [15.2, 15.8, 16.1, ...],
    'cloud_cover (%)': [60, 65, 70, ...],
    'wind_speed_100m (km/h)': [25, 27, 30, ...],
    'Wetter': ['0', '0', '1', ...],
    'Wochentag': ['2', '2', '2', ...],
    'Tag_Typ': ['0', '0', '0', ...],
})

# 3. Preprocess
df_prepared = prepare_production_data(df_live)

# 4. Predict
data_dict = {
    "data": df_prepared,
    "test_cutoff_idx": df_prepared["time_idx"].min(),
}
predictions = model.predict(data_dict, series_id="node1_with_weather")

# 5. Use predictions
print(f"Predicted kWh for next 24 hours: {predictions.head(24)}")
```

## Important Notes

### ⚠️ Required Columns

Production data must have:
- **series_id**: Which node/series (e.g., "node1_with_weather")
- **ds**: Timestamp (datetime)
- **kWh**: Target variable (can be NaN for pure forecasting)
- **Covariates**: Same features used in training (temperature, weather, etc.)

### ⚠️ Covariate Consistency

If you trained with `use_future_weather=False`, ensure production data has:
- Historical weather covariates for the encoder window
- The model will NOT use weather for decoder (realistic scenario)

If you trained with `use_future_weather=True`:
- You must provide future weather forecasts for the prediction horizon

### ⚠️ Encoder Window Requirement

TFT needs **encoder_length** historical observations before the first prediction.

Example:
- `max_encoder_length = 24 * 14` (14 days = 336 hours)
- To predict at `2026-01-14 12:00:00`, you need data from `2026-01-01 00:00:00` onwards

### ✅ Time Index Values

For reference, `time_idx` values for common dates:

```python
from timeseries_forecasting.config import TIME_IDX_EPOCH
import pandas as pd

# Training start (2019-01-08 01:00:00)
time_idx = ((pd.Timestamp("2019-01-08 01:00:00") - TIME_IDX_EPOCH) / pd.Timedelta(hours=1))
print(f"Training start: time_idx = {int(time_idx)}")  # 1681

# Production (2026-01-14 15:00:00)
time_idx = ((pd.Timestamp("2026-01-14 15:00:00") - TIME_IDX_EPOCH) / pd.Timedelta(hours=1))
print(f"Production: time_idx = {int(time_idx)}")  # 62223
```

The model handles these large values seamlessly due to relative positional encoding.

## Troubleshooting

### Issue: "KeyError: time_idx"

**Solution**: Make sure you used `prepare_production_data()` to create `time_idx` from timestamps.

### Issue: "No predictions returned"

**Cause**: Likely insufficient encoder history.

**Solution**: Ensure you have at least `max_encoder_length` hours of data before the prediction start.

### Issue: "group_id not found"

**Cause**: Missing `segment_id` or `group_id` columns.

**Solution**: Use `prepare_production_data()` which automatically creates these.

### Issue: "Covariate mismatch"

**Cause**: Production data missing features used in training.

**Solution**: Check `model.training_dataset.categoricals` and `model.training_dataset.reals` to see expected features.

## API Integration Example

```python
from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
from timeseries_forecasting.models.tft_model import TFTForecaster
from timeseries_forecasting.utils.data_utils import prepare_production_data

app = FastAPI()

# Load model at startup from MLflow
# Set MLFLOW_RUN_ID environment variable or hardcode
import os
MLFLOW_RUN_ID = os.environ.get("MLFLOW_RUN_ID", "your-run-id-here")
model = TFTForecaster.load_from_mlflow(MLFLOW_RUN_ID)

class ForecastRequest(BaseModel):
    series_id: str
    historical_data: list  # List of dicts with: ds, kWh, covariates

@app.post("/forecast")
def forecast(request: ForecastRequest):
    # Convert to DataFrame
    df = pd.DataFrame(request.historical_data)
    df["series_id"] = request.series_id

    # Preprocess
    df_prepared = prepare_production_data(df)

    # Predict
    data_dict = {
        "data": df_prepared,
        "test_cutoff_idx": df_prepared["time_idx"].max(),  # Forecast from latest point
    }
    predictions = model.predict(data_dict, series_id=request.series_id)

    # Return as JSON
    return {
        "series_id": request.series_id,
        "predictions": predictions.to_dict()
    }
```

## Summary

✅ **Do:**
- Use `prepare_production_data()` for preprocessing
- Ensure `TIME_IDX_EPOCH` constant is the same across environments
- Provide sufficient encoder history (14 days for default config)
- Include all covariates used in training

❌ **Don't:**
- Manually calculate `time_idx` differently than training
- Change `TIME_IDX_EPOCH` after training
- Skip preprocessing steps
- Use data without encoder context
