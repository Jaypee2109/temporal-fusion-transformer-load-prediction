# Energy Load Forecasting - Data & Model Overview

This document provides a comprehensive overview of the dataset and how each model (TFT, Random Forest, ETS, SARIMA) uses the data.

---

## Dataset Overview (combined_all_nodes.csv)

| Property       | Value                                                    |
| -------------- | -------------------------------------------------------- |
| Total rows     | 73,264                                                   |
| Total columns  | 24                                                       |
| Series         | node1_with_weather, node2_with_weather, node3_with_weather |
| Frequency      | Hourly                                                   |
| Date range     | 2019 - 2021                                              |
| Target         | `kWh` (energy consumption)                               |

---

## Column Reference

### Identifiers & Temporal

| Column       | Type in CSV  | Purpose                  | Used By                                     |
| ------------ | ------------ | ------------------------ | ------------------------------------------- |
| `series_id`  | object (str) | Node identifier          | TFT (static_categorical), RF, Statistical   |
| `ds`         | object (str) | Timestamp                | All models (datetime conversion)            |
| `time_idx`   | int64        | Absolute time position   | TFT (required for windowing)                |
| `segment_id` | float64      | Gap tracking (NaN = gap) | TFT (creates group_id), Statistical (interpolation) |

### Target Variable

| Column | Type    | Range  | Notes                          |
| ------ | ------- | ------ | ------------------------------ |
| `kWh`  | float64 | 15-205 | Target variable, NaN = missing |

### Temporal Features

| Column        | Type    | Range     | Used By              | Purpose                    |
| ------------- | ------- | --------- | -------------------- | -------------------------- |
| `hour_of_day` | int64   | [0-23]    | RF                   | Raw hour for tree splits   |
| `day_of_year` | int64   | [1-366]   | RF                   | Raw day for tree splits    |
| `hour_sin`    | float64 | [-1, 1]   | TFT                  | Fourier daily cycle        |
| `hour_cos`    | float64 | [-1, 1]   | TFT                  | Fourier daily cycle        |
| `day_sin`     | float64 | [-1, 1]   | TFT                  | Fourier annual cycle       |
| `day_cos`     | float64 | [-1, 1]   | TFT                  | Fourier annual cycle       |

**Why different encodings?**
- **TFT (Fourier)**: Neural networks need smooth cyclicity (hour 23 ≈ hour 0)
- **RF (Raw integers)**: Decision trees handle discontinuities naturally via splits

### Calendar Features

| Column        | Type in CSV | Values | Description                                      |
| ------------- | ----------- | ------ | ------------------------------------------------ |
| `day_of_week` | float64     | 1-7    | ISO weekday (Mon=1, Sun=7)                       |
| `day_type`    | float64     | 0-3    | 0=weekday, 1=weekend, 2=pre-holiday, 3=holiday   |

### Weather Features

| Column                   | Type    | Description              |
| ------------------------ | ------- | ------------------------ |
| `temperature_2m (°C)`    | float64 | Temperature at 2m height |
| `cloud_cover (%)`        | float64 | Cloud cover percentage   |
| `wind_speed_100m (km/h)` | float64 | Wind speed at 100m       |
| `weather_code`           | float64 | Weather type (0/1/2)     |

### Lag Features (Precomputed)

| Column           | Type    | NaN Count | Description                 |
| ---------------- | ------- | --------- | --------------------------- |
| `lag_1h`         | float64 | 2,548     | kWh from 1 hour ago         |
| `lag_24h`        | float64 | 2,618     | kWh from 24 hours ago       |
| `lag_168h`       | float64 | 3,055     | kWh from 1 week ago         |
| `roll_mean_3h`   | float64 | 2,593     | Rolling mean (3h window)    |
| `roll_mean_6h`   | float64 | 2,656     | Rolling mean (6h window)    |
| `roll_mean_24h`  | float64 | 3,034     | Rolling mean (24h window)   |
| `roll_mean_168h` | float64 | 6,058     | Rolling mean (168h window)  |

**Note**: NaN counts are higher for lags due to gaps and series boundaries.

---

## Model-Specific Data Handling

### 1. Temporal Fusion Transformer (TFT)

**Forecast approach**: Direct multi-horizon (predicts all 72 hours at once)

#### Data Flow

```
Raw CSV (float64 categoricals)
    ↓
Drop rows with NaN kWh or segment_id
    ↓
Create group_id = series_id + "_" + segment_id
    ↓
Convert categoricals to str: day_of_week, day_type, weather_code
    ↓
Convert ds to datetime
    ↓
Filter groups < min_length (encoder + decoder)
    ↓
TimeSeriesDataSet with gap-aware windowing
```

#### Feature Classification

| Feature        | Type          | Classification                 |
| -------------- | ------------- | ------------------------------ |
| series_id      | str           | static_categorical             |
| day_of_week    | str ("1"-"7") | time_varying_known_categorical |
| day_type       | str ("0"-"3") | time_varying_known_categorical |
| weather_code   | str ("0"-"2") | time_varying_known_categorical |
| hour_sin       | float         | time_varying_known_real        |
| hour_cos       | float         | time_varying_known_real        |
| day_sin        | float         | time_varying_known_real        |
| day_cos        | float         | time_varying_known_real        |
| temperature_2m | float         | time_varying_known_real*       |
| cloud_cover    | float         | time_varying_known_real*       |
| wind_speed     | float         | time_varying_known_real*       |

*Weather is "known" when `TFT_USE_FUTURE_WEATHER=True` (weather forecasts available in production)

#### Gap Handling

1. `segment_id` marks continuous observed spans (NaN = gap)
2. `group_id = series_id + "_" + segment_id` prevents windows crossing gaps
3. TFT's `TimeSeriesDataSet` uses `group_ids=["series_id", "group_id"]`

#### Current Config

```python
TFT_MAX_ENCODER_LENGTH = 336      # 14 days history
TFT_MAX_PREDICTION_LENGTH = 72    # 72 hours forecast
TFT_HIDDEN_SIZE = 32
TFT_ATTENTION_HEAD_SIZE = 4
TFT_LEARNING_RATE = 0.01          # Optimal after experiments
TFT_USE_LAG_FEATURES = False      # Lags only in encoder (future values unknown)
TFT_USE_FUTURE_WEATHER = True     # Weather forecasts available
```

---

### 2. Random Forest (RF)

**Forecast approach**: 1-step-ahead (rolling forecasts)

#### Features Used

| Feature               | Used in fair_mode=True | Used in fair_mode=False |
| --------------------- | ---------------------- | ----------------------- |
| `hour_of_day`         | ✅                     | ✅                      |
| `day_of_year`         | ✅                     | ✅                      |
| `day_of_week`         | ✅                     | ✅                      |
| `day_type`            | ✅                     | ✅                      |
| `temperature_2m (°C)` | ✅                     | ✅                      |
| `cloud_cover (%)`     | ✅                     | ✅                      |
| `wind_speed_100m`     | ✅                     | ✅                      |
| `weather_code`        | ✅                     | ✅                      |
| `lag_1h`              | ❌                     | ✅                      |
| `lag_24h`             | ❌                     | ✅                      |
| `lag_168h`            | ❌                     | ✅                      |
| `roll_mean_*`         | ❌                     | ✅                      |

#### Why fair_mode?

- **fair_mode=True**: Excludes lag features for methodological comparison with TFT
- **fair_mode=False**: Uses lag features (standard practice for rolling forecasts)

**Important**: Lag features in RF are **not cheating** - they're known at prediction time in rolling forecasts. The fair_mode exists to compare model architectures on equal footing, not because RF with lags is invalid.

#### Gap Handling

RF uses only rows where `kWh` is not NaN. No special gap-aware windowing needed since it's 1-step-ahead.

#### Current Config

```python
RF_FAIR_MODE = True               # Fair comparison with TFT
RF_USE_TEMPORAL_FEATURES = True   # hour_of_day, day_of_year
RF_USE_CALENDAR_FEATURES = True   # day_of_week, day_type
RF_USE_WEATHER_FEATURES = True    # All weather columns
RF_N_ESTIMATORS = 200
RF_LAGS = [1, 2, 3, 24, 25, 26]   # Only if fair_mode=False
RF_ROLLING_WINDOWS = [8, 24]      # Only if fair_mode=False
```

---

### 3. Exponential Smoothing (ETS)

**Forecast approach**: Direct multi-horizon (72 hours)

#### Data Requirements

- Requires continuous time series (no gaps)
- Uses only `kWh` and `ds` columns
- Per-series training (separate model per node)

#### Gap Handling

```python
BASELINE_INTERPOLATE_GAPS = True  # Linear interpolation to fill gaps
```

When `BASELINE_INTERPOLATE_GAPS=True`:
1. Gaps are filled via linear interpolation
2. Enables seasonal components
3. Required for proper ETS operation

#### Current Config

```python
ETS_TREND = "add"                 # Additive trend
ETS_SEASONAL = "add"              # Additive seasonality (requires interpolation)
ETS_SEASONAL_PERIODS = 24         # Hourly data with daily seasonality
```

If `BASELINE_INTERPOLATE_GAPS=False`:
```python
ETS_SEASONAL = None               # No seasonality (gaps break it)
ETS_SEASONAL_PERIODS = None
```

#### Model Structure

- **Error**: Additive (default)
- **Trend**: Additive
- **Seasonality**: Additive with period=24 (daily cycle)

---

### 4. SARIMA (Seasonal ARIMA)

**Forecast approach**: Direct multi-horizon (72 hours)

#### Data Requirements

- Requires continuous time series (no gaps)
- Uses only `kWh` and `ds` columns
- Per-series training (separate model per node)

#### Gap Handling

Same as ETS: `BASELINE_INTERPOLATE_GAPS=True` enables gap interpolation.

#### Current Config

```python
ARIMA_ORDER = (2, 1, 2)           # (p, d, q) - Non-seasonal component
ARIMA_SEASONAL_ORDER = (1, 0, 0, 24)  # (P, D, Q, s) - Seasonal component
```

If `BASELINE_INTERPOLATE_GAPS=False`:
```python
ARIMA_SEASONAL_ORDER = (0, 0, 0, 0)  # No seasonality
```

#### Model Structure

- **p=2**: 2 autoregressive terms
- **d=1**: First differencing
- **q=2**: 2 moving average terms
- **P=1**: 1 seasonal AR term
- **D=0**: No seasonal differencing
- **Q=0**: No seasonal MA term
- **s=24**: 24-hour seasonal period

---

## Feature Comparison Matrix

| Feature               | TFT | RF (fair) | RF (full) | ETS | SARIMA |
| --------------------- | --- | --------- | --------- | --- | ------ |
| **Target (kWh)**      | ✅  | ✅        | ✅        | ✅  | ✅     |
| **Temporal**          |     |           |           |     |        |
| hour_of_day           | -   | ✅        | ✅        | -   | -      |
| day_of_year           | -   | ✅        | ✅        | -   | -      |
| hour_sin/cos          | ✅  | -         | -         | -   | -      |
| day_sin/cos           | ✅  | -         | -         | -   | -      |
| **Calendar**          |     |           |           |     |        |
| day_of_week           | ✅  | ✅        | ✅        | -   | -      |
| day_type              | ✅  | ✅        | ✅        | -   | -      |
| **Weather**           |     |           |           |     |        |
| temperature_2m        | ✅  | ✅        | ✅        | -   | -      |
| cloud_cover           | ✅  | ✅        | ✅        | -   | -      |
| wind_speed_100m       | ✅  | ✅        | ✅        | -   | -      |
| weather_code          | ✅  | ✅        | ✅        | -   | -      |
| **Lags**              |     |           |           |     |        |
| lag_1h/24h/168h       | -   | -         | ✅        | -   | -      |
| roll_mean_*           | -   | -         | ✅        | -   | -      |
| **Identifiers**       |     |           |           |     |        |
| series_id             | ✅  | ✅        | ✅        | -   | -      |
| segment_id/group_id   | ✅  | -         | -         | -   | -      |

Legend: ✅ = Used, - = Not used

---

## Gap Handling Comparison

| Model  | Gap Strategy                          | Seasonality Impact                |
| ------ | ------------------------------------- | --------------------------------- |
| TFT    | segment_id + group_id windowing       | Gaps properly isolated            |
| RF     | Drop NaN rows                         | N/A (no seasonality component)    |
| ETS    | Linear interpolation                  | Enables seasonal components       |
| SARIMA | Linear interpolation                  | Enables seasonal AR               |

---

## Forecasting Paradigms & fair_mode

### Two Different Approaches

| Aspect | RF (rolling 1-step) | TFT (direct multi-horizon) |
| ------ | ------------------- | -------------------------- |
| **Predicts** | 1 hour at a time | All 72 hours at once |
| **At step t+5** | Knows actuals t+1...t+4 | Only knows values up to t |
| **Lag features** | ✅ Known (valid) | ❌ Unknown for future steps |
| **Error propagation** | Errors compound over horizon | Single prediction, no compounding |

### Why fair_mode Exists

**fair_mode is NOT about "cheating"** - RF with lag features is standard practice and production-valid.

The flag exists for **methodological comparison**: when asking "which model architecture is better?", we want to isolate the model from the information advantage.

| Comparison Goal | RF Config | What We Learn |
| --------------- | --------- | ------------- |
| **Architecture comparison** | `fair_mode=True` | TFT vs RF given same features |
| **Production performance** | `fair_mode=False` | Best achievable accuracy per approach |

### Production Reality

In real deployment:
- **RF with rolling + lags**: Legitimate strategy, often best for short horizons (1-12h)
- **TFT direct**: Better for longer horizons where RF's rolling errors compound
- **Hybrid**: Use RF for 1-24h, TFT for 24-72h

### Current Config

```python
TFT_USE_LAG_FEATURES = False    # Cannot use lags in decoder (would need future values)
TFT_USE_FUTURE_WEATHER = True   # Weather forecasts ARE available (realistic)
RF_FAIR_MODE = True             # For architecture comparison with TFT
```

**Note**: To evaluate RF's full production potential, set `RF_FAIR_MODE = False`.

---

## Data Pipeline Summary

### 1. Raw Data → combined_all_nodes.csv (data_combine.py)

```
Per-node CSVs (node1_with_weather.csv, etc.)
    ↓
Parse datetime, rename columns (German → English)
    ↓
Replace outliers > 500 kWh with NaN
    ↓
Reindex to complete hourly timeline
    ↓
Recompute lag features (gap-aware)
    ↓
Add segment_id for continuous observed spans
    ↓
Filter segments < 168 hours (1 week minimum)
    ↓
Add temporal features (Fourier + raw)
    ↓
Combine all nodes into single CSV
```

### 2. Combined CSV → Model-Specific Processing

| Model  | Processing                                                |
| ------ | --------------------------------------------------------- |
| TFT    | prepare_data() → create group_id, convert categoricals    |
| RF     | Select feature columns based on fair_mode                 |
| ETS    | Per-series: interpolate gaps, extract kWh only            |
| SARIMA | Per-series: interpolate gaps, extract kWh only            |

---

## Verified Correct

- [x] `series_id` present and used as node identifier (TFT, RF)
- [x] `segment_id` present for gap logic (NaN = gap)
- [x] `group_id` created in TFT's prepare_data() for windowing
- [x] Fourier features (hour_sin/cos, day_sin/cos) present for TFT
- [x] Raw temporal (hour_of_day, day_of_year) present for RF
- [x] Categoricals converted to str in TFT pipeline
- [x] `ds` needed for datetime conversion across all models
- [x] Lag features present but only used when explicitly enabled
- [x] Statistical models interpolate gaps for seasonal components
- [x] All models avoid oracle leakage in current config
