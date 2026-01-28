# Temporal Fusion Transformer (TFT) Implementation

## Overview

This implementation adds a **Temporal Fusion Transformer** deep learning forecaster to the existing time series forecasting pipeline. The TFT model trains globally across multiple nodes while maintaining per-series normalization and respecting data gaps.

## Key Features

### 1. **Gap-Aware Training**
- Uses `group_id = series_id + "_" + segment_id` to prevent training windows from crossing gaps
- Drops rows with missing kWh values before training
- Each continuous segment is treated as an independent sequence

### 2. **Global Multi-Series Model**
- Single model trained on all three nodes simultaneously
- Per-series normalization using `GroupNormalizer`
- Benefits from cross-series learning patterns

### 3. **Seamless Integration**
- Inherits from `BaseForecaster` like other models
- Uses same MLflow logging infrastructure
- Compatible with existing evaluation metrics

## Architecture

### File Structure

```
src/timeseries_forecasting/
├── models/
│   ├── base_model.py          # Abstract base class
│   ├── arima_model.py          # ARIMA forecaster
│   ├── ets_model.py            # ETS forecaster
│   ├── rf_model.py             # Random Forest forecaster
│   └── tft_model.py            # NEW: TFT forecaster
├── utils/
│   └── data_utils.py           # Added load_combined_dataset()
├── config.py                   # Added TFT configuration
└── main.py                     # Added run_global_model()
```

### TFTForecaster Class

Located in `models/tft_model.py`, implements:

- **`get_name()`**: Returns "TFT"
- **`get_params()`**: Returns all hyperparameters for MLflow logging
- **`prepare_data(df, test_size_ratio)`**:
  - Creates `group_id` from `series_id` + `segment_id`
  - Drops missing kWh rows
  - Splits into train/validation/test by time
  - Filters out sequences too short for encoder + prediction length
- **`fit(data)`**: Trains TFT using PyTorch Lightning
- **`predict(data, series_id)`**: Makes predictions for specific series or all

## Configuration

All TFT parameters are in `config.py`:

```python
# Temporal Fusion Transformer (TFT) settings
TFT_MAX_ENCODER_LENGTH = 24 * 14  # 14 days of history
TFT_MAX_PREDICTION_LENGTH = 24     # 1 day ahead (FORECAST_HORIZON)
TFT_HIDDEN_SIZE = 32
TFT_ATTENTION_HEAD_SIZE = 4
TFT_DROPOUT = 0.1
TFT_HIDDEN_CONTINUOUS_SIZE = 16
TFT_LEARNING_RATE = 0.03
TFT_BATCH_SIZE = 128
TFT_MAX_EPOCHS = 50
TFT_PATIENCE = 5                   # Early stopping patience

# Combined dataset path
COMBINED_DATA_PATH = PROJECT_ROOT / "dashboard" / "data" / "combined_all_nodes.csv"
```

## Usage

### Prerequisites

1. **Install Dependencies**:
   ```bash
   pip install pytorch-forecasting pytorch-lightning torch
   ```

2. **Prepare Combined Dataset**:
   Run the data combination script first:
   ```bash
   python dashboard/data_combine.py
   ```
   This creates `dashboard/data/combined_all_nodes.csv` with all nodes.

### Running TFT

Simply run main.py:
```bash
python src/timeseries_forecasting/main.py
```

The script will:
1. Check if combined dataset exists
2. Load all series (node1, node2, node3)
3. Train one global TFT model
4. Evaluate separately on each node
5. Log everything to MLflow

### Running Traditional Models

Uncomment lines in `main()`:
```python
# 3. Run traditional models (per-series)
run_model(arima_model, series, TEST_SIZE_RATIO, data_path.name, data_hash)
run_model(ets_model, series, TEST_SIZE_RATIO, data_path.name, data_hash)
run_model(rf_model, series, TEST_SIZE_RATIO, data_path.name, data_hash)
```

## Data Flow

### Input Data Requirements

The combined dataset must have these columns:
- `series_id`: Identifier for each node (e.g., "node1_with_weather")
- `ds`: Timestamp (datetime)
- `time_idx`: Integer time index (sequential, no gaps after reindexing)
- `segment_id`: Continuous observation segments (NaN indicates gap)
- `kWh`: Target variable (energy consumption)
- **Covariates**:
  - `Wochentag`: Day of week
  - `Tag_Typ`: Day type (workday/weekend/holiday)
  - `temperature_2m (°C)`: Temperature
  - `cloud_cover (%)`: Cloud coverage
  - `wind_speed_100m (km/h)`: Wind speed
  - `Wetter`: Weather category

### Data Preparation Pipeline

1. **Load** combined CSV
2. **Create** `group_id = series_id + "_" + segment_id`
3. **Drop** rows where `kWh` is NaN
4. **Split** by time cutoffs:
   - Train: 0 to 72% of time
   - Validation: 72% to 80%
   - Test: 80% to 100%
5. **Filter** groups with insufficient length
6. **Create** TimeSeriesDataSet with:
   - Group normalization by `group_id`
   - Time-varying known reals: `Wochentag`, `Tag_Typ`
   - Time-varying unknown reals: weather variables

### Training Process

1. **Create dataloaders** for train/validation
2. **Initialize TFT** from dataset schema
3. **Train** with:
   - Early stopping on validation loss
   - Model checkpointing (best model saved)
   - Gradient clipping for stability
4. **Load** best checkpoint
5. **Predict** per series on test set

## MLflow Logging Structure

### Global Training Run
```
Load_Forecasting/
└── TFT_Global/
    ├── Parameters:
    │   ├── model_type, max_encoder_length, max_prediction_length
    │   ├── hidden_size, attention_head_size, dropout
    │   ├── learning_rate, batch_size, max_epochs
    │   ├── random_state, test_size_ratio
    │   ├── data_source, data_hash
    │   ├── num_series, num_groups
    │   └── series_ids
    ├── Metrics:
    │   ├── train_size, val_size, test_size
    │   ├── unique_series, unique_groups
    │   └── fit_time_seconds
    └── Nested Runs (per series):
        ├── TFT_node1_with_weather/
        │   ├── Parameters: series_id, model_type
        │   ├── Metrics: mae, rmse, mape, predict_time_seconds, test_samples
        │   └── Artifacts: TFT_node1_with_weather_forecast.png
        ├── TFT_node2_with_weather/
        └── TFT_node3_with_weather/
```

## Extending the Implementation

### Week-Ahead Forecasting

Modify config.py:
```python
TFT_MAX_PREDICTION_LENGTH = 24 * 7  # 1 week ahead
TFT_MAX_ENCODER_LENGTH = 24 * 28    # 4 weeks history
```

### Adding New Covariates

1. Ensure column exists in combined dataset
2. Add to `time_varying_known_reals` or `time_varying_unknown_reals` in `tft_model.py`:

```python
time_varying_known_reals = [
    "Wochentag",
    "Tag_Typ",
    "your_new_covariate",  # Add here if known in future
]

time_varying_unknown_reals = [
    "temperature_2m (°C)",
    "your_weather_var",     # Add here if unknown in future
]
```

### Hyperparameter Tuning

Use Optuna or similar:
```python
def objective(trial):
    hidden_size = trial.suggest_int("hidden_size", 16, 64)
    learning_rate = trial.suggest_float("learning_rate", 1e-4, 1e-1, log=True)

    tft_model = TFTForecaster(
        hidden_size=hidden_size,
        learning_rate=learning_rate,
        # ...
    )
    results = run_global_model(tft_model, ...)
    return mean_validation_loss
```

## Benefits Over Traditional Models

1. **Multi-horizon predictions**: Predicts 24 hours at once, not recursive one-step
2. **Cross-series learning**: Leverages patterns across all nodes
3. **Attention mechanism**: Automatically learns important time steps
4. **Covariate integration**: Naturally handles multiple input variables
5. **Uncertainty quantification**: Produces quantile predictions

## Troubleshooting

### "Combined dataset not found"
Run `python dashboard/data_combine.py` first to create the dataset.

### CUDA out of memory
Reduce `TFT_BATCH_SIZE` or `TFT_HIDDEN_SIZE` in config.py.

### Training too slow
- Reduce `TFT_MAX_EPOCHS`
- Increase `TFT_BATCH_SIZE`
- Reduce `TFT_MAX_ENCODER_LENGTH`

### Poor predictions
- Increase `TFT_MAX_ENCODER_LENGTH` (more history)
- Increase `TFT_HIDDEN_SIZE` (model capacity)
- Check for data quality issues (gaps, outliers)
- Verify covariates are properly normalized

### NaN predictions
- Check that test data has enough history (>= max_encoder_length)
- Verify no all-NaN groups in test set
- Ensure segment_id properly filters gaps

## Next Steps

1. **Evaluate TFT vs Traditional**: Compare MAE/RMSE across all models
2. **Feature Importance**: Extract and visualize attention weights
3. **Ensemble**: Combine TFT with ARIMA for robustness
4. **Production Deployment**: Save model and create inference API
5. **Real-time Forecasting**: Implement online prediction updates

## References

- [Temporal Fusion Transformers Paper](https://arxiv.org/abs/1912.09363)
- [PyTorch Forecasting Documentation](https://pytorch-forecasting.readthedocs.io/)
- [MLflow Documentation](https://mlflow.org/docs/latest/index.html)
