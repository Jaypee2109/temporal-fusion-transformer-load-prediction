# PRESENTATION KIT: Energy Load Forecasting with TFT

## A) REPO MAP

```
dsai-grp1/
├── src/timeseries_forecasting/
│   ├── main.py              ← Entry point (training + evaluation)
│   ├── config.py            ← All hyperparameters
│   ├── models/
│   │   ├── tft_model.py     ← TFT implementation
│   │   ├── arima_model.py   ← SARIMA baseline
│   │   ├── ets_model.py     ← Holt-Winters baseline
│   │   └── rf_model.py      ← Random Forest baseline
│   ├── evaluation/          ← Modular evaluation pipeline
│   │   ├── config.py        ← EvaluationConfig, HorizonConfig
│   │   ├── containers.py    ← PredictionResult, EvaluationResult
│   │   ├── evaluator.py     ← Core Evaluator engine
│   │   ├── mlflow_logger.py ← Structured MLflow logging
│   │   ├── adapters.py      ← Model-specific prediction extractors
│   │   └── metrics/         ← MetricRegistry (plugin pattern)
│   └── utils/data_utils.py  ← Data loading + production prep
├── dashboard/
│   └── data_combine.py      ← Multi-series data pipeline
├── mlruns/                   ← MLflow experiment tracking
└── tft_checkpoints/          ← Best model checkpoints
```

---

## B) DATA + FEATURES

| Aspect            | Detail                                                             |
| ----------------- | ------------------------------------------------------------------ |
| **Dataset**       | 73,512 hourly observations, 3 energy meters (nodes), 2019-2021     |
| **Target**        | `kWh` (hourly energy consumption)                                  |
| **Temporal**      | `hour_of_day` [0-23], `day_of_year` [1-366] - cyclical patterns    |
| **Calendar**      | `day_of_week` (0=Mon, 6=Sun), `day_type` (workday/weekend/holiday) |
| **Weather**       | Temperature, cloud cover, wind speed, `weather_code`               |
| **Lag features**  | 1h, 24h, 168h (optional, computed per-segment)                     |
| **Rolling means** | 3h, 6h, 24h, 168h windows                                          |
| **Split**         | 70% train / 10% val / 20% test (time-based, no shuffle)            |

### Data Schema

| Column                     | Type     | Description                                            |
| -------------------------- | -------- | ------------------------------------------------------ |
| `series_id`                | string   | Node identifier (node1/2/3_with_weather)               |
| `ds`                       | datetime | Timestamp (hourly, 2019-01-08 to 2021-10-25)           |
| `time_idx`                 | integer  | Hours since 2019-01-01 00:00:00 (fixed epoch)          |
| `segment_id`               | float    | Continuous observation segment (NaN where kWh missing) |
| `kWh`                      | float    | Target: Energy consumption in kilowatt-hours           |
| `hour_of_day`              | int      | Hour of day [0-23] - cyclical pattern capture          |
| `day_of_year`              | int      | Day of year [1-366] - seasonal pattern capture         |
| `day_of_week`              | float    | Day of week (0=Monday, 6=Sunday)                       |
| `day_type`                 | float    | Day type (0=workday, 1=weekend, 2=holiday)             |
| `temperature_2m (°C)`      | float    | Air temperature at 2m height                           |
| `cloud_cover (%)`          | float    | Cloud coverage percentage                              |
| `wind_speed_100m (km/h)`   | float    | Wind speed at 100m height                              |
| `weather_code`             | float    | Weather category code (0-2)                            |
| `lag_1h/24h/168h`          | float    | Lagged kWh values                                      |
| `roll_mean_3h/6h/24h/168h` | float    | Rolling mean features                                  |

> **Note:** Column names were standardized to English (previously `Wochentag`, `Tag_Typ`, `Wetter`). The codebase supports both old German and new English names for backward compatibility.

### Leakage Prevention

1. **Time-based splits**: Test = future data only
2. **Gap-aware windowing**: `group_id = series_id + "_" + segment_id` prevents windows crossing missing blocks
3. **Encoders fitted on training data only**
4. **Lag/rolling features computed per-segment**, never across gaps

---

## C) MODEL ARCHITECTURE

```
┌─────────────────────────────────────────────────────────────┐
│                  Temporal Fusion Transformer                │
├─────────────────────────────────────────────────────────────┤
│  ENCODER (336 hours)                    DECODER (72 hours)  │
│  ┌─────────────────────────┐            ┌─────────────────┐ │
│  │ Known: Calendar, Weather│            │ Known: Calendar │ │
│  │ Unknown: kWh (Target)   │            │ + Weather       │ │
│  └───────────┬─────────────┘            └────────┬────────┘ │
│              ↓                                   ↓          │
│  ┌───────────────────────────────────────────────────────┐  │
│  │              Variable Selection Network               │  │
│  └───────────────────────────────────────────────────────┘  │
│              ↓                                              │
│  ┌───────────────────────────────────────────────────────┐  │
│  │                 LSTM Encoder-Decoder                  │  │
│  └───────────────────────────────────────────────────────┘  │
│              ↓                                              │
│  ┌───────────────────────────────────────────────────────┐  │
│  │                 Multi-Head Attention                  │  │
│  └───────────────────────────────────────────────────────┘  │
│              ↓                                              │
│  ┌───────────────────────────────────────────────────────┐  │
│  │         Quantile Regression Output (7 Quantiles)      │  │
│  └───────────────────────────────────────────────────────┘  │
│                 Output: 72 × 7 Predictions                  │
└─────────────────────────────────────────────────────────────┘

```

### Key Specifications

| Parameter              | Value                                |
| ---------------------- | ------------------------------------ |
| Encoder length         | 336 hours (14 days)                  |
| Decoder length         | 72 hours (3 days)                    |
| Hidden size            | 32                                   |
| Hidden continuous size | 16                                   |
| Attention heads        | 4                                    |
| Dropout                | 0.1                                  |
| Learning rate          | 0.01 (optimized from 0.03)           |
| Loss function          | Quantile Loss                        |
| Output                 | 7 quantiles (uncertainty estimation) |

### Custom vs. Library Components

**From pytorch-forecasting:**

- TimeSeriesDataSet (windowing, normalization)
- TemporalFusionTransformer (architecture)
- GroupNormalizer (per-series scaling)
- QuantileLoss (asymmetric loss)
- NaNLabelEncoder (unseen categories)

**Custom implementation:**

- Gap-aware preprocessing with `group_id`
- Anti-leakage dataset creation
- Production inference pipeline
- MLflow artifact management
- Multi-series evaluation

---

## D) TRAINING CONFIGURATION

| Setting            | Value                                          |
| ------------------ | ---------------------------------------------- |
| Optimizer          | Adam                                           |
| Learning rate      | 0.01 (optimized, with plateau-reduce)          |
| Batch size         | 128                                            |
| Max epochs         | 50 (early stopping typically triggers earlier) |
| Early stopping     | Patience=5, monitor=val_loss                   |
| Gradient clipping  | 0.1                                            |
| Normalization      | GroupNormalizer per series (softplus)          |
| Min segment length | 168 hours (filters noisy fragments)            |
| Tracking           | MLflow (params, metrics, artifacts)            |

### MLflow Logging

```
MLflow Run: TFT_Global
├── Parameters: model_type, hidden_size, learning_rate, ...
├── Metrics: MAE, RMSE, MAPE, fit_time, epochs_trained, ...
├── Artifacts:
│   ├── best_model.ckpt
│   ├── training_dataset.pkl
│   └── model_config.pkl
└── Nested Runs: per-series evaluation
```

---

## E) EVALUATION

### Modular Evaluation Pipeline

The evaluation module provides a configurable, extensible pipeline with:

```python
from timeseries_forecasting.evaluation import (
    Evaluator, EvaluationConfig, MLflowEvaluationLogger, get_adapter
)

# Configure what to evaluate
config = EvaluationConfig(
    splits=["train", "val", "test"],
    point_metrics=["mae", "rmse", "mape"],
    quantile_metrics=["coverage", "calibration"],  # TFT only
    horizons=HorizonConfig(horizons=[1, 6, 12, 24, 48, 72]),
    per_series=True,
)

# Create evaluator and get predictions via model adapters
evaluator = Evaluator(config)
adapter = get_adapter("TFT")  # or "ARIMA", "ETS", "RF"
```

### Metrics

| Category        | Metric      | Description                                          |
| --------------- | ----------- | ---------------------------------------------------- |
| **Point**       | MAE         | Mean Absolute Error (kWh)                            |
| **Point**       | RMSE        | Root Mean Squared Error (kWh)                        |
| **Point**       | MAPE        | Mean Absolute Percentage Error (%)                   |
| **Point**       | SMAPE       | Symmetric MAPE (handles zeros)                       |
| **Point**       | MASE        | Mean Absolute Scaled Error (scale-free)              |
| **Quantile**    | Coverage    | % actuals within prediction interval (80%, 90%, 96%) |
| **Quantile**    | Calibration | Quantile calibration error                           |
| **Quantile**    | PinballLoss | Proper scoring rule for quantiles                    |
| **Specialized** | PeakLoadMAE | MAE during peak hours (10:00-18:00)                  |
| **Specialized** | WorstDayMAE | Worst daily average MAE                              |
| **Specialized** | RampError   | MAE on hour-to-hour changes                          |

### Prediction Interval Calibration (Conformal Prediction)

**Problem**: Raw TFT quantile intervals (q10-q90) undercover actual values.

| Split | Raw Coverage | Target |
|-------|-------------|--------|
| Val   | 45.8%       | 80%    |
| Test  | 47.5%       | 80%    |

**Solution**: Post-hoc conformal prediction calibration widens intervals to achieve target coverage.

| Target | Val After | Test After | Correction |
|--------|-----------|------------|------------|
| 80%    | 80.6%     | 66.4%      | ~9 kWh     |
| **90%**| **90.6%** | **99.1%**  | **13.2 kWh** |

**Key insight**: Using 90% target coverage achieves 99.1% test coverage - conservative but reliable for production use. Point metrics (MAE, MAPE, RMSE) remain unchanged.

### MLflow Metric Structure

```
test/MAE                              # Overall test MAE
test/horizon_24h/MAE                  # MAE at 24h horizon
test/series/node1_with_weather/MAE    # Per-series MAE
train/MAE                             # Training set MAE
val/MAE                               # Validation set MAE
aggregate/MAE                         # Mean across all series
```

### Baselines

| Model         | Type          | Features                            | Fair Mode |
| ------------- | ------------- | ----------------------------------- | --------- |
| SARIMA        | Statistical   | Target only                         | N/A       |
| ETS           | Statistical   | Target only                         | N/A       |
| Random Forest | ML            | Configurable (see below)            | ✓         |
| **TFT**       | Deep Learning | All (weather + calendar + temporal) | N/A       |

#### Random Forest: Why Direct Comparison is Misleading

**⚠️ Important:** Even with `RF_FAIR_MODE=True`, RF and TFT solve fundamentally different tasks:

| Aspect | Random Forest | TFT |
| ------ | ------------- | --- |
| **Task** | Predict y[t] given features at time t | Predict y[t+1:t+72] from history |
| **Weather data** | Sees **actual** temperature at prediction time | Uses weather as "known future" covariate |
| **Prediction style** | Point-by-point (4732 independent predictions) | 72-step direct multi-horizon output |
| **Question answered** | "What's the load given current conditions?" | "What will load be for next 72 hours?" |

**RF modes:**

| Mode | Features | What it measures |
| ---- | -------- | ---------------- |
| **Fair mode** (`RF_FAIR_MODE=True`) | temporal + weather (no lags) | Nowcasting with perfect concurrent info |
| **Default mode** (`RF_FAIR_MODE=False`) | Above + lag/rolling features | 1-step-ahead with oracle information |

**The `fair_mode` limitation:**
- Only removes lag features (y[t-1], y[t-24], etc.)
- Does NOT address that RF still sees actual weather at prediction time
- Does NOT make RF predict multiple steps ahead like TFT

**Recommended interpretation:**
- **TFT (9.87%)** = True 72-hour forecasting performance
- **SARIMA (25.87%)** = Fair statistical baseline for 72h forecasting
- **TFT vs SARIMA** = **62% relative improvement** (apples-to-apples comparison)
- **RF fair mode (11.85%)** = Informative lower bound with perfect concurrent information (NOT a baseline!)

### Methodology

- **Holdout test set**: 20% newest data
- **Validation**: 10% for early stopping
- **Per-series evaluation**: Separate metrics for each node
- **Aggregation**: Mean ± std across nodes

---

## F) ANOMALY DETECTION

**Status:** Not implemented as a separate module.

**What exists:**

- Outlier filtering during preprocessing (kWh > 500 → NaN)
- Data quality report (qa_report.json)

**Potential additions:**

- Residual-based anomaly scoring (\|actual - pred\| > 3σ)
- CUSUM/EWMA for concept drift detection

---

## G) RESULTS

### Latest TFT Results (Optimized: LR=0.01, hidden=32, no lag features)

| Series             | MAE      | RMSE      | MAPE      |
| ------------------ | -------- | --------- | --------- |
| node1_with_weather | 9.69     | 12.81     | 10.92%    |
| node2_with_weather | 8.68     | 11.24     | 10.48%    |
| node3_with_weather | 6.67     | 8.98      | 8.22%     |
| **Average**        | **8.35** | **11.01** | **9.87%** |

**Improvement journey**: 11.20% (baseline) -> 9.87% (optimized) = **12% relative improvement**

### Baseline Comparison

| Model | node1 | node2 | node3 | Avg MAPE | Task Type |
| ----- | ----- | ----- | ----- | -------- | --------- |
| **TFT** | 10.92% | 10.48% | 8.22% | **9.87%** | 72h forecasting |
| **SARIMA** | 22.59% | 25.46% | 29.57% | **25.87%** | 72h forecasting |
| RF (fair mode) | 6.16% | 10.53% | 18.86% | 11.85% | Nowcasting* |

**Note:** SARIMA uses `(2,1,2)(1,0,0,24)` order with gap interpolation enabled.

**⚠️ \*RF results are NOT directly comparable to TFT:**
- RF predicts y[t] given features at time t (sees actual weather at prediction time)
- TFT predicts 72 hours ahead without seeing actual future conditions
- RF's 11.85% represents an "irreducible uncertainty" lower bound, not a fair baseline

**Fair comparison:** TFT (9.87%) vs SARIMA (25.87%) = **62% relative improvement**

### Key Improvement: Node3

- **Before segment filtering**: 29.10% MAPE (15 segments, many tiny)
- **After filtering (min 168h)**: 12.20% MAPE (9 segments)
- Removed 6 noisy fragments <1 week in length

### Reproducibility

```bash
# 1. Prepare data
cd dashboard && python data_combine.py

# 2. Train (set TFT_MAX_EPOCHS=50 in config.py)
cd src && python timeseries_forecasting/main.py

# 3. View results
mlflow ui  # → http://localhost:5000
```

---

## H) SLIDE KIT

### 1. Six-Slide Outline

**Slide 1: Title**

> "Multi-Series Energy Load Forecasting with Temporal Fusion Transformers"
>
> - Problem: 72-hour ahead energy consumption prediction
> - Data: 3 meters, 2.8 years hourly, weather covariates

**Slide 2: Context & Motivation**

> - Why energy forecasting? Grid stability, demand response, cost optimization
> - Challenge: Multiple meters with gaps, weather dependencies, multi-horizon
> - Approach: Global TFT model with gap-aware preprocessing

**Slide 3: Method**

> - Architecture: Encoder (14 days) → Attention → Decoder (72 hours)
> - Features: Calendar (known future), Weather (unknown), Lag/rolling
> - Key innovation: `group_id = series_id + segment_id` prevents leakage across gaps

**Slide 4: Experimental Setup**

> - Train/val/test: 70%/10%/20% (time-based)
> - Baselines: SARIMA, ETS, Random Forest
> - Tracking: MLflow with full reproducibility

**Slide 5: Results**

> - TFT achieves **9.87% MAPE** across nodes (optimized from 11.20%)
> - Key insight: Lag features caused overfitting - TFT attention handles temporal dependencies
> - Production-ready: MLflow artifacts + inference pipeline

**Slide 6: Fit to Applied ML Research**

> - Novel: Gap-aware multi-series TFT with reproducible pipeline
> - Limitations: Single domain (energy), no online learning
> - Future: Real-time streaming, anomaly detection, transfer learning

---

### 2. Talk Track (15 minutes)

1. **Problem statement (1 min):** "We predict hourly energy consumption 72 hours ahead for 3 smart meters, using historical load and weather data."

2. **Why TFT? (1 min):** "Temporal Fusion Transformers handle multi-variate inputs with interpretable attention, outperforming statistical methods on complex patterns."

3. **Data pipeline (2 min):** "73K hourly observations across 3 nodes. Key challenge: data gaps. We create `segment_id` to prevent training windows from crossing missing blocks."

4. **Feature engineering (1.5 min):** "Calendar features (day-of-week, holidays) are known future inputs. Weather is also treated as known future - 72-hour weather forecasts are reliably available in production."

5. **Architecture (2 min):** "336-hour encoder captures seasonality. Variable selection learns feature importance. 4-head attention identifies relevant history. Quantile output provides uncertainty."

6. **Training (1.5 min):** "Adam optimizer, early stopping on validation loss, gradient clipping for stability. All experiments tracked in MLflow with data hashing for reproducibility."

7. **Baselines (1 min):** "We compare against SARIMA (classical), ETS (Holt-Winters), and Random Forest. TFT benefits from multi-variate inputs and cross-series learning."

8. **Results (2 min):** "TFT achieves **9.87% MAPE** average after optimization (LR=0.01, no lag features). Key insight: lag features caused overfitting - the model memorized training patterns but failed to generalize. TFT's attention mechanism naturally captures temporal dependencies."

9. **Production readiness (1.5 min):** "Model artifacts saved to MLflow. `load_from_mlflow()` + `prepare_production_data()` enable deployment. Reference timestamps ensure consistent time_idx."

10. **Limitations & future (1 min):** "Current limitations: single domain, offline training. Future work: streaming inference, anomaly detection on residuals, transfer to new meters."

---

### 3. Technical Interview Questions

**Q1: How do you prevent data leakage when there are gaps in the time series?**

> A: We assign a `segment_id` that increments whenever a gap > 1.5 hours is detected. The `group_id = series_id + "_" + segment_id` ensures TimeSeriesDataSet never creates windows that cross gaps. Lag features are also computed per-segment only.

**Q2: Why use GroupNormalizer with `groups=["series_id"]` when `group_ids=["series_id", "group_id"]`?**

> A: GroupNormalizer's `groups` must be a subset of `group_ids`. We normalize per series (not per segment) to maintain consistent scaling across segments of the same meter. This enables global learning while respecting per-meter characteristics.

**Q3: How does the model handle unseen segments at inference time?**

> A: We use `NaNLabelEncoder(add_nan=True)` for categorical columns. New segment IDs map to a special NaN token, preventing crashes. The model generalizes via the shared series embedding.

**Q4: What's the difference between `time_varying_known` and `time_varying_unknown` covariates?**

> A: Known covariates (calendar, weather) are available for the entire forecast horizon including the decoder. Unknown covariates are only available in the encoder. We treat weather as known because 72-hour weather forecasts are reliably available in production energy forecasting scenarios.

**Q5: How would you detect anomalies using this forecasting model?**

> A: Compute residuals `|actual - predicted|` on incoming data. Flag points where residual > 3σ (using training distribution). For concept drift, track rolling mean of residuals; if it deviates from zero, the model may need retraining.

---

### 4. Limitations & Future Work

1. **Single-domain focus:** The current model is tuned for energy consumption. Transfer learning to other domains (water, gas, industrial sensors) would require feature engineering changes and possibly different architectures.

2. **Offline training only:** The model requires full retraining to incorporate new data. Implementing online learning (continual updates) or a sliding window retrain would improve production deployment.

3. **No explicit anomaly detection:** While the model produces uncertainty bounds (quantiles), there's no formal anomaly scoring module. Adding residual-based anomaly detection with adaptive thresholds would enhance operational utility.

---

## SUMMARY TABLE

| Aspect                  | Detail                                                      |
| ----------------------- | ----------------------------------------------------------- |
| **Project Type**        | Energy load forecasting (hourly)                            |
| **Data Size**           | 73,264 rows, 3 series, 18 columns (after segment filtering) |
| **Time Period**         | 2019-01-08 to 2021-10-25 (2.8 years)                        |
| **Primary Model**       | TFT (Temporal Fusion Transformer)                           |
| **Baselines**           | ARIMA, ETS, Random Forest                                   |
| **Features**            | Weather + Calendar + Temporal (hour/day) + Lag/Rolling      |
| **Train/Val/Test**      | 70% / 10% / 20% time-based split                            |
| **Metrics**             | MAE, RMSE, MAPE                                             |
| **Experiment Tracking** | MLflow                                                      |
| **Key Innovation**      | Gap-aware group_id windowing                                |
| **Production Ready**    | Yes (MLflow + inference pipeline)                           |

---

## KEY FILES

| File                          | Purpose                                                        |
| ----------------------------- | -------------------------------------------------------------- |
| `main.py`                     | Training orchestrator, MLflow logging                          |
| `config.py`                   | Centralized hyperparameters                                    |
| `tft_model.py`                | TFT forecaster implementation                                  |
| `data_combine.py`             | Data preparation pipeline (column renaming, temporal features) |
| `data_utils.py`               | Data loading + production preparation utilities                |
| **evaluation/**               |                                                                |
| `evaluation/config.py`        | EvaluationConfig, HorizonConfig, QuantileConfig                |
| `evaluation/containers.py`    | PredictionResult, EvaluationResult data structures             |
| `evaluation/evaluator.py`     | Core Evaluator engine                                          |
| `evaluation/mlflow_logger.py` | Structured MLflow logging                                      |
| `evaluation/adapters.py`      | Model adapters (TFT, ARIMA, ETS, RF)                           |
| `evaluation/metrics/`         | MetricRegistry + point/quantile/specialized metrics            |
| **models/**                   |                                                                |
| `models/base_model.py`        | Abstract forecaster interface                                  |
| `models/arima_model.py`       | SARIMA baseline                                                |
| `models/ets_model.py`         | Holt-Winters baseline                                          |
| `models/rf_model.py`          | Random Forest baseline                                         |

---

## CHANGELOG

### January 2026

#### Column Naming Standardization

- **Renamed German columns to English** for international consistency:
  - `Wochentag` → `day_of_week`
  - `Tag_Typ` → `day_type`
  - `Wetter` → `weather_code`
- **Backward compatibility maintained**: All models and API endpoints accept both naming conventions

#### New Temporal Features

- Added `hour_of_day` [0-23] to capture intra-day cyclical patterns
- Added `day_of_year` [1-366] to capture seasonal patterns
- These features are auto-computed from timestamps since `time_idx` is a continuous counter that doesn't encode cyclical patterns directly
- TFT uses these as `time_varying_known_reals` (available in both encoder and decoder)

#### Modular Evaluation Pipeline

- **New evaluation module** (`src/timeseries_forecasting/evaluation/`) with:
  - `EvaluationConfig`: Configurable what/how to evaluate
  - `PredictionResult`/`EvaluationResult`: Typed data containers
  - `Evaluator`: Core evaluation engine with per-horizon and per-series breakdown
  - `MetricRegistry`: Plugin pattern for easy metric additions
  - `MLflowEvaluationLogger`: Structured hierarchical MLflow logging
  - Model adapters: `TFTAdapter`, `ARIMAAdapter`, `ETSAdapter`, `RandomForestAdapter`
- **Fixed** `'EvaluationResult' object has no attribute 'splits'` error in MLflow logger
- **Added specialized metrics**: PeakLoadMAE, WorstDayMAE, RampError (with RMSE/MAPE variants)

#### Random Forest Fair Comparison Mode

- **New `fair_mode` flag** in `rf_model.py` for apples-to-apples comparison with TFT
- **Problem solved**: Default RF uses lag features (actual historical kWh values), which is oracle information not available for 72h ahead forecasting
- **Config options** in `config.py`:
  - `RF_FAIR_MODE = True` - Exclude lag/rolling features
  - `RF_USE_TEMPORAL_FEATURES = True` - Include `hour_of_day`, `day_of_year`
  - `RF_USE_CALENDAR_FEATURES = True` - Include `day_of_week`, `day_type`
  - `RF_USE_WEATHER_FEATURES = True` - Include temperature, cloud cover, wind speed, weather_code
- **One-hot encoding** added for categorical features (`day_of_week`, `day_type`, `weather_code`)
- **New `get_feature_columns()` method** in `RandomForestForecaster` for dynamic feature selection

#### ETS/ARIMA In-Sample Predictions Fix

- **Fixed** `predict_in_sample()` method in both `ets_model.py` and `arima_model.py`
- Changed from using `results.predict(start, end)` to `results.fittedvalues`
- `predict()` can have index alignment issues; `fittedvalues` ensures proper alignment with training data
- This fix resolves NaN/incorrect values in train set comprehensive evaluation metrics

#### SARIMA Seasonal Order Configuration

- **Current config**: `ARIMA_SEASONAL_ORDER = (1, 0, 0, 24)` with `BASELINE_INTERPOLATE_GAPS = True`
- **Why (1,0,0,24)?**: Simple seasonal AR term captures 24-hour patterns without convergence issues
- **Why NOT (1,0,1,24)?**: Extra seasonal MA term causes convergence problems, especially on fragmented data
- **Interpolation**: Linear gap-filling allows seasonal model to work despite data gaps
- **Result**: SARIMA(2,1,2)(1,0,0,24) achieves ~26% MAPE average across nodes

#### API Improvements

- Updated `inference_server.py` schema with new English field names
- Added `hour_of_day` and `day_of_year` to API request model
- Auto-computation of temporal features if not provided in requests
- Deprecated German field names with documentation warnings
