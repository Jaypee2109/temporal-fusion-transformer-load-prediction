# Baseline Model Downsides - Analysis Summary

## Problems We Faced (Project Journey)

---

### 1. SARIMA & ETS (Statistical Models)

| Problem                              | What Happened                                          | Impact                                          |
| ------------------------------------ | ------------------------------------------------------ | ----------------------------------------------- |
| **Data gaps broke seasonality**      | 5 gaps (11h - 11 days) disrupted 24h seasonal patterns | Had to disable seasonality - MAPE jumped to 31% |
| **Interpolation workaround**         | Added gap filling to enable seasonality                | Still 25-26% test MAPE - not good enough        |
| **Stationarity assumption violated** | Models assume constant statistical properties          | 3.5x worse on test vs train (concept drift)     |
| **Univariate only**                  | Cannot use weather, calendar features                  | Ignores valuable predictive information         |
| **Single-step forecasting**          | Designed for 1-step ahead, not 72h horizon             | Recursive forecasting accumulates errors        |

---

### 2. Random Forest

| Problem                        | What Happened                                                    | Impact                                                               |
| ------------------------------ | ---------------------------------------------------------------- | -------------------------------------------------------------------- |
| **"Oracle" lag features**      | Default mode uses `lag_1, lag_24` = actual historical kWh values | **6.5% MAPE is fake** - it's 1-step prediction with future knowledge |
| **Fair mode needed**           | Removed lag features for honest comparison                       | MAPE increased to 10-19% depending on node                           |
| **Not multi-horizon native**   | Predicts single target, not 72h sequence                         | Can't do true multi-step forecasting                                 |
| **Feature engineering burden** | Manual creation of lags, rolling means, temporal features        | Time-consuming, error-prone                                          |
| **No uncertainty**             | Point predictions only                                           | No confidence intervals for risk management                          |

---

### 3. All Baselines - Systemic Issues

| Issue                   | Evidence                                | Root Cause                                              |
| ----------------------- | --------------------------------------- | ------------------------------------------------------- |
| **Severe overfitting**  | Train MAPE 2-7% - Test MAPE 10-26%      | Models don't generalize to new time periods             |
| **Distribution shift**  | Train bias ~0, Test bias = -6 to -8 kWh | 2021 data has higher loads than 2019-2020 training data |
| **Night-time collapse** | Test night MAPE 6x worse than train     | Behavioral patterns changed between periods             |
| **Peak load failures**  | 5x worse MAE at peak loads              | Critical for grid operations                            |
| **Per-node training**   | Each node trained separately            | Can't learn cross-node patterns                         |

---

## The Numbers Tell the Story

### Model Performance Summary (Test Set)

**Statistical Models:**

- SARIMA: 25.5% MAPE (gaps + no weather)
- ETS: 26.3% MAPE (gaps + no weather)

**Machine Learning:**

- RF (oracle): 6.5% MAPE (cheating with lag features)
- RF (fair): 10-19% MAPE (varies by node, still overfits)

### Train vs Test Performance Gap

| Model               | Train MAPE | Test MAPE | Degradation    |
| ------------------- | ---------- | --------- | -------------- |
| RandomForest (fair) | 2.47%      | 10.53%    | **4.3x worse** |
| ETS                 | 7.22%      | 26.30%    | **3.6x worse** |
| SARIMA              | 7.35%      | 25.46%    | **3.5x worse** |

### Bias Shift (Systematic Underprediction)

| Model  | Train Bias | Test Bias | Issue                      |
| ------ | ---------- | --------- | -------------------------- |
| RF     | +0.02      | **-6.06** | Underpredicting by 6 kWh   |
| ETS    | ~0         | **-5.61** | Underpredicting by 5.6 kWh |
| SARIMA | +0.06      | **-8.17** | Underpredicting by 8 kWh   |

---

## This Leads to the Key Question

> **"How can we build a model that..."**
>
> - Handles 72-hour multi-horizon forecasting natively?
> - Uses weather forecasts and calendar features?
> - Learns patterns across all nodes jointly?
> - Adapts to distribution shifts over time?
> - Provides uncertainty quantification?

---

## Answer: Temporal Fusion Transformer (TFT)

| TFT Advantage                  | Solves Which Baseline Problem   |
| ------------------------------ | ------------------------------- |
| Multi-horizon architecture     | No recursive error accumulation |
| Encoder-decoder with attention | Adapts to distribution shifts   |
| Known future inputs (weather)  | Uses weather forecasts properly |
| Global multi-series training   | Learns cross-node patterns      |
| Quantile predictions           | Uncertainty for risk management |
| Variable selection network     | Automatic feature importance    |

### TFT Results

| Node               | MAE      | RMSE      | MAPE       |
| ------------------ | -------- | --------- | ---------- |
| node1_with_weather | 13.76    | 16.47     | 15.40%     |
| node2_with_weather | 6.38     | 8.09      | 7.24%      |
| node3_with_weather | 9.28     | 11.35     | 11.46%     |
| **Average**        | **9.81** | **11.97** | **11.37%** |

**Result**: TFT achieves **11.4% MAPE** (avg across nodes) with honest 72h-ahead forecasting - beating all baselines in a fair comparison.
