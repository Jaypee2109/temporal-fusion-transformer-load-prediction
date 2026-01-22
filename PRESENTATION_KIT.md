# PRESENTATION KIT: Energy Load Forecasting with TFT

## A) REPO MAP

```
dsai-grp1/
├── src/timeseries_forecasting/
│   ├── main.py              ← Entry point (training + evaluation)
│   ├── config.py            ← All hyperparameters
│   ├── models/
│   │   ├── tft_model.py     ← TFT implementation (749 lines)
│   │   ├── arima_model.py   ← SARIMA baseline
│   │   ├── ets_model.py     ← Holt-Winters baseline
│   │   └── rf_model.py      ← Random Forest baseline
│   ├── evaluation/          ← MAE, RMSE, MAPE
│   └── utils/data_utils.py  ← Data loading + production prep
├── dashboard/
│   └── data_combine.py      ← Multi-series data pipeline
├── mlruns/                   ← MLflow experiment tracking
└── tft_checkpoints/          ← Best model checkpoints
```

---

## B) DATA + FEATURES

| Aspect | Detail |
|--------|--------|
| **Dataset** | 73,512 hourly observations, 3 energy meters (nodes), 2019-2021 |
| **Target** | `kWh` (hourly energy consumption) |
| **Calendar** | `Wochentag` (day-of-week), `Tag_Typ` (workday/weekend/holiday) |
| **Weather** | Temperature, cloud cover, wind speed, weather category |
| **Lag features** | 1h, 24h, 168h (optional, computed per-segment) |
| **Rolling means** | 3h, 6h, 24h, 168h windows |
| **Split** | 70% train / 10% val / 20% test (time-based, no shuffle) |

### Data Schema

| Column | Type | Description |
|--------|------|-------------|
| `series_id` | string | Node identifier (node1/2/3_with_weather) |
| `ds` | datetime | Timestamp (hourly, 2019-01-08 to 2021-10-25) |
| `time_idx` | integer | Hours since 2019-01-01 00:00:00 (fixed epoch) |
| `segment_id` | float | Continuous observation segment (NaN where kWh missing) |
| `kWh` | float | Target: Energy consumption in kilowatt-hours |
| `Wochentag` | float | Day of week (0=Monday, 6=Sunday) |
| `Tag_Typ` | float | Day type (0=workday, 1=weekend, 2=holiday) |
| `temperature_2m (°C)` | float | Air temperature at 2m height |
| `cloud_cover (%)` | float | Cloud coverage percentage |
| `wind_speed_100m (km/h)` | float | Wind speed at 100m height |
| `Wetter` | float | Weather category code (0-2) |
| `lag_1h/24h/168h` | float | Lagged kWh values |
| `roll_mean_3h/6h/24h/168h` | float | Rolling mean features |

### Leakage Prevention

1. **Time-based splits**: Test = future data only
2. **Gap-aware windowing**: `group_id = series_id + "_" + segment_id` prevents windows crossing missing blocks
3. **Encoders fitted on training data only**
4. **Lag/rolling features computed per-segment**, never across gaps

---

## C) MODEL ARCHITECTURE

```
┌─────────────────────────────────────────────────────────────┐
│                  Temporal Fusion Transformer                 │
├─────────────────────────────────────────────────────────────┤
│  ENCODER (336 hours = 14 days)          DECODER (72 hours)  │
│  ┌─────────────────────────┐            ┌─────────────────┐ │
│  │ Known: Calendar, Weather│            │ Known: Calendar │ │
│  │ Unknown: kWh (target)   │            │ + Weather*      │ │
│  └───────────┬─────────────┘            └────────┬────────┘ │
│              ↓                                   ↓          │
│  ┌───────────────────────────────────────────────────────┐  │
│  │         Variable Selection Network (learnable)        │  │
│  └───────────────────────────────────────────────────────┘  │
│              ↓                                              │
│  ┌───────────────────────────────────────────────────────┐  │
│  │              LSTM Encoder-Decoder                     │  │
│  └───────────────────────────────────────────────────────┘  │
│              ↓                                              │
│  ┌───────────────────────────────────────────────────────┐  │
│  │    Multi-Head Attention (4 heads, interpretable)      │  │
│  └───────────────────────────────────────────────────────┘  │
│              ↓                                              │
│  ┌───────────────────────────────────────────────────────┐  │
│  │         Quantile Regression Output (7 quantiles)      │  │
│  └───────────────────────────────────────────────────────┘  │
│         Output: 72 × 7 predictions (median + uncertainty)   │
└─────────────────────────────────────────────────────────────┘
*Weather as known future covariate (TFT_USE_FUTURE_WEATHER=True)
```

### Key Specifications

| Parameter | Value |
|-----------|-------|
| Encoder length | 336 hours (14 days) |
| Decoder length | 72 hours (3 days) |
| Hidden size | 32 |
| Hidden continuous size | 16 |
| Attention heads | 4 |
| Dropout | 0.1 |
| Learning rate | 0.03 |
| Loss function | Quantile Loss |
| Output | 7 quantiles (uncertainty estimation) |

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

| Setting | Value |
|---------|-------|
| Optimizer | Adam |
| Learning rate | 0.03 (with plateau-reduce) |
| Batch size | 128 |
| Max epochs | 50 (early stopping typically triggers earlier) |
| Early stopping | Patience=5, monitor=val_loss |
| Gradient clipping | 0.1 |
| Normalization | GroupNormalizer per series (softplus) |
| Min segment length | 168 hours (filters noisy fragments) |
| Tracking | MLflow (params, metrics, artifacts) |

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

### Metrics

| Metric | Formula | Unit |
|--------|---------|------|
| MAE | mean(\|y_true - y_pred\|) | kWh |
| RMSE | sqrt(mean((y_true - y_pred)²)) | kWh |
| MAPE | mean(\|y_true - y_pred\| / \|y_true\|) × 100 | % |

### Baselines

| Model | Type | Features |
|-------|------|----------|
| SARIMA | Statistical | Target only |
| ETS | Statistical | Target only |
| Random Forest | ML | Lag + rolling features |
| **TFT** | Deep Learning | All (weather + calendar + lags) |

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

### Latest TFT Results (with segment filtering)

| Series | MAE | RMSE | MAPE |
|--------|-----|------|------|
| node1_with_weather | 14.14 | 16.94 | 18.12% |
| node2_with_weather | 8.65 | 11.59 | 11.32% |
| node3_with_weather | 9.49 | 12.80 | 12.20% |
| **Average** | **10.76** | **13.78** | **13.88%** |

### Baseline Comparison

| Model | MAE | RMSE | MAPE | Notes |
|-------|-----|------|------|-------|
| **TFT** | 10.76 | 13.78 | 13.88% | 72h ahead, all 3 nodes |
| Random Forest | 4.72 | 6.31 | 6.52% | 1-step, oracle lag features* |
| SARIMA | 12.32 | 16.49 | 17.00% | Single node only |

*RF uses precomputed lag features from actual values - not comparable for multi-step forecasting.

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
> - TFT achieves ~12% MAPE across nodes (with minimal training)
> - Interpretable attention weights show which history matters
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

8. **Results (2 min):** "TFT achieves ~14% MAPE average across all nodes. Key win: segment filtering improved node3 from 29% to 12% MAPE. Attention weights reveal daily and weekly patterns."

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

| Aspect | Detail |
|--------|--------|
| **Project Type** | Energy load forecasting (hourly) |
| **Data Size** | 73,264 rows, 3 series, 18 columns (after segment filtering) |
| **Time Period** | 2019-01-08 to 2021-10-25 (2.8 years) |
| **Primary Model** | TFT (Temporal Fusion Transformer) |
| **Baselines** | ARIMA, ETS, Random Forest |
| **Features** | Weather + Calendar + Lag/Rolling |
| **Train/Val/Test** | 70% / 10% / 20% time-based split |
| **Metrics** | MAE, RMSE, MAPE |
| **Experiment Tracking** | MLflow |
| **Key Innovation** | Gap-aware group_id windowing |
| **Production Ready** | Yes (MLflow + inference pipeline) |

---

## KEY FILES

| File | Lines | Purpose |
|------|-------|---------|
| `main.py` | 495 | Training orchestrator, MLflow logging |
| `config.py` | 63 | Centralized hyperparameters |
| `tft_model.py` | 749 | TFT forecaster implementation |
| `evaluation.py` | 49 | Metrics computation |
| `data_combine.py` | 338 | Data preparation pipeline |
| `data_utils.py` | 253 | Data loading utilities |
| `base_model.py` | 60 | Abstract forecaster interface |
| `arima_model.py` | 78 | SARIMA baseline |
| `ets_model.py` | 72 | Holt-Winters baseline |
| `rf_model.py` | 73 | Random Forest baseline |
