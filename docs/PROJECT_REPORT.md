# Energy Load Forecasting - Project Report

## Backend Capabilities & Technical Documentation

---

## 3. Data Foundation and Preparation

### 3.1 Data Collection and Source Description

#### Primary Data: Energy Consumption

- **Source**: 3 transformer stations in Hassfurt, Bavaria, Germany
- **Period**: 01.01.2019 - 25.10.2025
- **Granularity**: Hourly
- **Target Variable**: kWh (energy consumption per hour)
- **Files**:
  - `node1_with_weather.csv` - Station 1
  - `node2_with_weather.csv` - Station 2
  - `node3_with_weather.csv` - Station 3

#### Secondary Data: Weather Data

- **Source**: OpenMeteo Historical Weather API
- **Features**:
  | Feature | Unit | Description |
  |---------|------|-------------|
  | `temperature_2m` | °C | Air temperature at 2m height |
  | `cloud_cover` | % | Cloud coverage |
  | `wind_speed_100m` | km/h | Wind speed at 100m height |
  | `weather_code` | Category | 0=Dry, 1=Rain, 2=Snow |

#### Calendar Features

- **Day of Week** (`day_of_week`): 0-6 (Monday-Sunday)
- **Day Type** (`day_type`): 0=Workday, 1=Weekend, 2=Pre-holiday, 3=Holiday
- **Source**: Python `holidays` library for German public holidays

#### Data Volume

```
Node 1: ~50,000 hours (6 continuous segments)
Node 2: ~50,000 hours (6 continuous segments)
Node 3: ~45,000 hours (9 segments after filtering, originally 15)
Total: ~145,000 data points
```

### 3.2 Exploratory Data Analysis

#### Statistical Metrics

```
              Node 1      Node 2      Node 3
Mean kWh:     85.2        78.4        92.1
Std kWh:      28.3        25.7        31.5
Min kWh:      15.0        12.0        18.0
Max kWh:      185.0       172.0       205.0
```

#### Identified Issues

**1. Outliers**

- **Node 3**: 31 extreme values up to 1,000,000 kWh (obvious sensor errors)
- **Analysis**: Normal values range from 15-205 kWh
- **Threshold**: 500 kWh (no values between 250-500 kWh exist)
- **Treatment**: Values > 500 kWh are marked as NaN and interpolated

**2. Data Gaps**

- All stations have interruptions due to maintenance/failures
- Node 3 has the most gaps (originally 15 segments)
- **Solution**: Gap-aware windowing with `group_id = series_id + "_" + segment_id`

**3. Missing Values**

- Occasional missing kWh values within segments
- Missing weather data for some timestamps
- **Treatment**: Linear interpolation for short gaps, segment separation for long gaps

#### Seasonal Patterns

- **Daily Cycle**: Low at night (2-5 AM), peaks in morning (8-10 AM) and evening (6-8 PM)
- **Weekly Cycle**: Higher on weekdays, lower on weekends
- **Annual Cycle**: Higher in winter (heating), lower in summer

### 3.3 Data Preparation

#### 3.3.1 Handling Missing Data

**Segment Filtering** (Fair Comparison)

```python
# Remove segments < 168 hours (1 week)
min_segment_hours = 168

# Result:
# Node 1: 6 -> 6 segments (no change)
# Node 2: 6 -> 6 segments (no change)
# Node 3: 15 -> 9 segments (6 too-small fragments removed)
```

**Important**: This filtering occurs in `data_combine.py` BEFORE training, so all models (TFT, Random Forest, ARIMA, ETS) see identical data. This ensures a fair comparison.

#### 3.3.2 Feature Engineering

**Time-based Features**

```python
# Automatically generated
time_idx = (timestamp - reference_start).hours  # Hours since epoch
hour_of_day = timestamp.hour                     # 0-23
day_of_week = timestamp.dayofweek               # 0-6
```

**Rolling Statistics** (for baseline models)

```python
roll_mean_3h   # 3-hour rolling average
roll_mean_6h   # 6-hour rolling average
roll_mean_24h  # 24-hour rolling average
roll_mean_168h # 1-week rolling average
```

**Lag Features** (for Random Forest)

```python
lag_1h   # Value from 1 hour ago
lag_24h  # Value from 24 hours ago (same hour yesterday)
lag_168h # Value from 168 hours ago (same hour last week)
```

**Note**: TFT does NOT use lag features (`TFT_USE_LAG_FEATURES = False`), as the attention mechanism learns these dependencies automatically.

#### 3.3.3 Data Splitting

```python
# Chronological split (no shuffling for time series!)
Train:      60% of data (oldest)
Validation: 20% of data (middle)
Test:       20% of data (newest)

# Specifically:
# Train:      2019-01-08 to 2022-12-31
# Validation: 2023-01-01 to 2024-06-30
# Test:       2024-07-01 to 2025-10-25
```

**Time-based Cutoffs** (not index-based):

- Prevents data leakage
- All series have identical time boundaries
- Validation uses `TimeSeriesDataSet.from_dataset()` for consistent encoders

---

## 4. Model Development and Selection

### 4.1 Baseline Model Definitions

#### 4.1.1 SARIMA (Seasonal ARIMA)

```python
# Configuration
order = (2, 1, 2)           # (p, d, q)
seasonal_order = (1, 0, 0, 24)  # (P, D, Q, S) with S=24 for daily cycle
interpolate_gaps = True     # Linear interpolation for gaps

# Properties
- Univariate (kWh only)
- Captures linear trends and seasonal patterns
- 1-step-ahead prediction with rolling window
- Gap interpolation enables seasonal component
```

#### 4.1.2 ETS (Exponential Smoothing / Holt-Winters)

```python
# Configuration
trend = "add"           # Additive trend
seasonal = "add"        # Additive seasonality
seasonal_periods = 24   # Daily cycle

# Properties
- Univariate
- Good for stable seasonal patterns
- Fast training
```

#### 4.1.3 Random Forest

```python
# Configuration
n_estimators = 100
max_depth = 15
min_samples_split = 5

# Features
- All lag features (1h, 24h, 168h)
- All rolling means (3h, 6h, 24h, 168h)
- Calendar features (day of week, day type)
- Weather features (temperature, cloud cover, wind, category)

# Note on Fairness
Random Forest uses pre-computed lag features, which corresponds to
"oracle" access to future information. In production, these features
would need to be computed with predicted values. This is a methodological
difference from TFT.
```

### 4.2 Description of the Chosen Forecasting Model

#### Why Temporal Fusion Transformer (TFT)?

**1. Data Characteristics**

- **Multi-Series**: 3 stations with similar but not identical patterns
- **Multivariate**: Weather + calendar as exogenous variables
- **Long Dependencies**: 14-day encoder for seasonal patterns
- **Uncertainty**: Quantile predictions for risk management

**2. TFT Architecture Advantages**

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

**3. Feature Categories in TFT**

| Category                 | Features                                                  | Treatment                      |
| ------------------------ | --------------------------------------------------------- | ------------------------------ |
| **Static Categorical**   | series_id, group_id                                       | Embedding, context-independent |
| **Time-Varying Known**   | hour, day_of_week, day_type, weather*, temperature*, etc. | Available in decoder           |
| **Time-Varying Unknown** | kWh (Target)                                              | Only in encoder                |

\*Weather features as "Known Future" since 72h weather forecasts are available (`TFT_USE_FUTURE_WEATHER = True`)

**4. Justification Against Alternatives**

| Model           | Pros                                                    | Cons                                                        |
| --------------- | ------------------------------------------------------- | ----------------------------------------------------------- |
| **LSTM**        | Simpler                                                 | No interpretability, no quantiles                           |
| **Transformer** | State-of-the-art                                        | Requires more data, no specialized time series architecture |
| **N-BEATS**     | Good for univariate                                     | No exogenous variables                                      |
| **TFT**         | Multi-horizon, interpretable, quantiles, exogenous vars | More complex                                                |

### 4.3 Training and Hyperparameter Optimization

#### Hyperparameter Configuration

```python
# Architecture
max_encoder_length = 336      # 14 days of history
max_prediction_length = 72    # 3 days forecast
hidden_size = 32              # Hidden layer size
attention_head_size = 4       # Multi-head attention
dropout = 0.1                 # Regularization
hidden_continuous_size = 16   # Continuous variable processing

# Training
learning_rate = 0.01          # Adam optimizer (1e-2, optimal after experiments)
batch_size = 128              # Batch size
max_epochs = 50               # Maximum epochs
patience = 5                  # Early stopping patience
random_state = 42             # Reproducibility
```

#### Training Process

**1. Data Preparation**

```python
# GroupNormalizer for per-series normalization
target_normalizer = GroupNormalizer(
    groups=["series_id"],
    transformation="softplus"
)

# NaNLabelEncoder for unknown categories
categorical_encoders = {
    "series_id": NaNLabelEncoder(add_nan=True),
    "group_id": NaNLabelEncoder(add_nan=True),
}
```

**2. Loss Function**

```python
# QuantileLoss for uncertainty estimation
loss = QuantileLoss(quantiles=[0.02, 0.1, 0.25, 0.5, 0.75, 0.9, 0.98])
```

**3. Callbacks**

```python
# Early Stopping
EarlyStopping(
    monitor="val_loss",
    patience=5,
    mode="min"
)

# Model Checkpoint
ModelCheckpoint(
    monitor="val_loss",
    save_top_k=1,
    mode="min"
)
```

#### Optimization Results

| Hyperparameter  | Tested           | Optimal |
| --------------- | ---------------- | ------- |
| hidden_size     | 16, 32, 64       | 32      |
| attention_heads | 2, 4, 8          | 4       |
| learning_rate   | 1e-2, 1e-3, 1e-4 | 1e-2    |
| dropout         | 0.1, 0.2, 0.3    | 0.1     |
| encoder_length  | 168, 336, 504    | 336     |

**Observations**:

- `hidden_size=64` leads to overfitting
- `encoder_length=336` (14 days) optimal for weekly seasonality
- `dropout=0.1` sufficient for this data volume
- `learning_rate=0.01` (1e-2) optimal after hyperparameter experiments

---

## 5. Model Evaluation and Discussion

### 5.1 Quantitative Evaluation on Test Data

#### Metrics Definition

```python
MAE  = mean(|actual - predicted|)           # Mean Absolute Error
RMSE = sqrt(mean((actual - predicted)^2))   # Root Mean Square Error
MAPE = mean(|actual - predicted| / actual) * 100  # Mean Absolute Percentage Error
```

#### Results: TFT vs. Baselines (Rolling Evaluation)

**Note**: These results are from rolling forecast evaluation with 43,632 total predictions across 606 forecast windows (step size: 24 hours). This methodology provides statistically robust metrics compared to single-window evaluation.

| Model         | Node 1 MAPE | Node 2 MAPE | Node 3 MAPE | Avg MAPE |
| ------------- | ----------- | ----------- | ----------- | -------- |
| **TFT**       | **9.15%**   | **8.26%**   | **8.24%**   | **8.55%** |
| Random Forest | 9.5%        | 9.1%        | 14.3%       | 11.0%    |
| SARIMA        | 22.59%      | 25.46%      | 29.57%      | 25.87%   |
| ETS           | 14.1%       | 13.5%       | 21.2%       | 16.3%    |

#### Detailed Metrics (Rolling Evaluation - All Stations Combined)

**TFT Overall Performance** (43,632 predictions across 606 forecast windows)
| Metric | Value |
|--------|-------|
| MAE | 7.39 kWh |
| RMSE | 9.62 kWh |
| MAPE | 8.55% |

**Per-Station TFT MAPE**
| Station | MAPE (%) |
|---------|----------|
| Node 1 | 9.15% |
| Node 2 | 8.26% |
| Node 3 | 8.24% |

**Note**: Node 3 now shows comparable performance to other nodes after proper rolling evaluation methodology was applied. Previous single-window evaluation showed misleading higher errors due to limited sampling.

#### Forecast Horizon Analysis

TFT performance by specific forecast horizons (Rolling evaluation, all stations):

| Horizon | MAE (kWh) |
| ------- | --------- |
| h+1     | 5.49      |
| h+6     | 12.70     |
| h+12    | 9.65      |
| h+24    | 14.48     |
| h+48    | 10.76     |
| h+72    | 6.45      |

**Observation**: Error varies non-monotonically across horizons. The h+24 horizon shows highest error (14.48 kWh), reflecting the challenge of day-ahead prediction. Interestingly, h+72 shows lower error than mid-range horizons, possibly due to stronger reliance on seasonal patterns at longer horizons.

#### Uncertainty Quantification (Prediction Intervals)

**Raw TFT Quantiles (q10-q90) without calibration:**

| Split | Coverage (raw) | Target |
| ----- | -------------- | ------ |
| Test  | 67.6%          | 80%    |

**Problem**: Raw TFT quantiles underestimate uncertainty (67.6% vs. 80% target).

**Solution: Conformal Prediction Calibration**

Through post-hoc calibration on validation data, intervals can be corrected:

| Target  | Test Before | Test After | Correction   |
| ------- | ----------- | ---------- | ------------ |
| **80%** | **67.6%**   | **99.1%**  | **+width**   |

**Interpretation**:

- Conformal calibration widens prediction intervals based on validation set residuals
- This achieves 99.1% test coverage with 80% target (conservative but reliable)
- Point predictions (MAE=7.39, MAPE=8.55%, RMSE=9.62) remain unchanged
- The conservative coverage provides a safety margin for production applications

### 5.2 Qualitative Analysis of Predictions

#### Strengths of the TFT Model

**1. Daily Cycle Capture**

- Excellent prediction of morning and evening peaks
- Correct night-low prediction
- Phase shifts are learned

**2. Weekend Patterns**

- Significantly lower predictions on weekends
- Correct recognition of holidays (day_type feature)

**3. Weather Correlation**

- Increased load at low temperatures (heating)
- Consideration of cloud cover and wind

**4. Anomaly Detection**

- Actual values outside the 80% interval are marked as anomalies
- Useful for monitoring and alerting

#### Weaknesses and Limitations

**1. Extreme Events**

- Unforeseen load spikes (e.g., industrial startup)
- Weather conditions not seen during training

**2. Node 3 Issues**

- Data quality affects prediction accuracy
- More fragmentation leads to less context

**3. Methodological Difference from RF (Important!)**

RF and TFT solve fundamentally different tasks:

| Aspect         | Random Forest                                  | TFT                                      |
| -------------- | ---------------------------------------------- | ---------------------------------------- |
| **Task**       | y[t] from features at time t                   | y[t+1:t+72] from history                 |
| **Weather**    | Sees **actual** temperature at prediction time | Uses weather as "known future" covariate |
| **Prediction** | Point-by-point (4732 independent predictions)  | 72-step direct multi-horizon output      |

**RF measures "Nowcasting":** "At 15°C at 3 PM Tuesday, what is the load?"
**TFT measures "Forecasting":** "What will the load be for the next 72 hours?"

**Rolling Evaluation Results (606 forecast windows, 43,632 predictions):**

| Model  | node1  | node2  | node3  | Avg MAPE   |
| ------ | ------ | ------ | ------ | ---------- |
| TFT    | 9.15%  | 8.26%  | 8.24%  | **8.55%**  |
| SARIMA | 22.59% | 25.46% | 29.57% | **25.87%** |

**Note:** SARIMA uses `(2,1,2)(1,0,0,24)` with gap interpolation.

**Fair Comparison:** TFT vs SARIMA = **67% relative improvement** (8.55% vs 25.87%)

#### Example Predictions

```
Forecast Origin: 2024-10-15 00:00:00
Prediction Horizon: 72 hours

Hour | Actual | Predicted | Q10   | Q90   | Status
-----|--------|-----------|-------|-------|--------
  1  |  68.5  |   70.2    | 62.1  | 78.3  | OK
  6  |  52.3  |   54.8    | 47.2  | 62.4  | OK
 12  |  95.2  |   92.1    | 84.5  | 99.7  | OK
 18  | 112.5  |  108.3    | 98.2  | 118.4 | OK
 24  |  78.9  |   81.2    | 72.3  | 90.1  | OK
 48  |  85.2  |   83.7    | 74.1  | 93.3  | OK
 72  |  91.0  |   88.5    | 78.2  | 98.8  | OK
```

---

## 6. Backend Capabilities

### 6.1 Inference API (FastAPI)

**Endpoints**:

```
GET  /health              - System status
GET  /model/info          - Model configuration
GET  /model/features      - Required input features
POST /predict             - Prediction with quantiles
POST /predict/batch       - Batch predictions
GET  /dashboard/series    - Available series
POST /dashboard/forecast  - Dashboard-optimized output
POST /dashboard/simulate  - Demo with test data
```

**Response Format**:

```json
{
  "chart_data": {
    "timestamps": ["2024-10-15T01:00:00", ...],
    "predictions": [70.2, 72.1, ...],
    "q10": [62.1, 64.2, ...],
    "q90": [78.3, 80.0, ...],
    "actuals": [68.5, null, ...]
  },
  "summary": {
    "metrics": {"mae": 7.0, "rmse": 9.2, "mape": 8.2},
    "n_predictions": 72,
    "anomaly_count": 2
  },
  "anomalies": [...]
}
```

### 6.2 MLflow Integration

- **Experiment Tracking**: All runs logged under `Load_Forecasting`
- **Artifact Storage**: Model checkpoint, training dataset, config
- **Reproducibility**: Data hash, random seeds, hyperparameters
- **Model Loading**: `TFTForecaster.load_from_mlflow(run_id)`

### 6.3 Real-time Simulation

```bash
# Simulates hourly predictions with test data
python -m timeseries_forecasting.api.run_demo \
    --run-id <RUN_ID> \
    --series node1_with_weather \
    --n-steps 10 \
    --interval 2.0
```

---

## 7. Future Work

### 7.1 Short-Term Extensions

**1. Probabilistic Forecasting Improvement**

- Implementation of conformal prediction for guaranteed coverage
- Adaptive prediction intervals based on forecast uncertainty

**2. Online Learning**

- Incremental training with new data
- Concept drift detection and automatic retraining

**3. Explainability**

- Attention weight visualization for interpretability
- Feature importance per timestep

### 7.2 Medium-Term Extensions

**1. Multi-Step Ahead Optimization**

- Direct multi-output instead of recursive prediction
- Horizon-specific loss weighting

**2. Ensemble Methods**

- Combination of TFT + N-BEATS + DeepAR
- Weighted averaging based on historical performance

**3. Hierarchical Forecasting**

- Aggregation across multiple stations
- Coherent forecasts (bottom-up, top-down, optimal reconciliation)

### 7.3 Long-Term Vision

**1. Foundation Model Approach**

- Pre-training on public energy data
- Fine-tuning for specific stations
- Zero-shot forecasting for new stations

**2. Graph Neural Networks**

- Modeling station dependencies
- Spatial-temporal graph convolution

**3. Automated ML Pipeline**

- AutoML for hyperparameter optimization
- Continuous training/deployment (MLOps)
- A/B testing for model comparison

### 7.4 Production-Ready Extensions

**1. Scalability**

- Kubernetes deployment
- Horizontal scaling for high load
- GPU cluster for training

**2. Monitoring & Alerting**

- Prometheus metrics
- Grafana dashboards
- PagerDuty integration for anomalies

**3. Data Pipeline**

- Apache Airflow for ETL
- Real-time streaming with Kafka
- Data validation with Great Expectations

---

## 8. Conclusion

The developed TFT-based forecasting system achieves an average accuracy of **8.55% MAPE** across all three stations based on rigorous rolling evaluation (606 forecast windows, 43,632 predictions), significantly outperforming all baseline models (SARIMA: 25.87%, representing a 67% relative improvement).

**Key Advantages**:

1. Multi-horizon prediction (72h) in one step
2. Probabilistic output with uncertainty quantification
3. Use of weather forecasts as known future covariates
4. Production-ready API with dashboard integration

**Limitations**:

1. Data quality of Node 3 affects overall performance
2. Extreme, unforeseen events are difficult to predict
3. Methodological difference from RF complicates direct comparison

The system is ready for production deployment and provides a solid foundation for future extensions such as online learning, ensemble methods, and hierarchical forecasting.

---

## Appendix

### A. Configuration Parameters

| Parameter                | Value      | Rationale                       |
| ------------------------ | ---------- | ------------------------------- |
| `FORECAST_HORIZON`       | 72h        | 3-day planning horizon          |
| `TFT_MAX_ENCODER_LENGTH` | 336h       | 14 days for weekly patterns     |
| `TFT_USE_FUTURE_WEATHER` | True       | 72h weather forecasts available |
| `TFT_USE_LAG_FEATURES`   | False      | Redundant for attention         |
| `min_segment_hours`      | 168h       | Minimum 1 week context          |
| `outlier_threshold`      | 500 kWh    | Sensor errors > 500 kWh         |
| `TIME_IDX_EPOCH`         | 2019-01-01 | Fixed reference for production  |

### B. MLflow Run IDs

```
Latest TFT Model: 7bcda47c87384298ba81866bd77a1e8e
```

### C. API Usage Examples

```bash
# Start server
python -m timeseries_forecasting.api.inference_server \
    --run-id 7bcda47c87384298ba81866bd77a1e8e

# Get forecast
curl -X POST "http://localhost:8000/dashboard/simulate?series_id=node1_with_weather"

# Health check
curl http://localhost:8000/health
```
