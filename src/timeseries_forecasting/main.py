from pathlib import Path

import pandas as pd

from timeseries_forecasting.config import (
    RAW_DATA_DIR,
    TEST_SIZE_RATIO,
    FORECAST_HORIZON,
    ARIMA_ORDER,
    ARIMA_SEASONAL_ORDER,
    ETS_TREND,
    ETS_SEASONAL,
    ETS_SEASONAL_PERIODS,
    RF_LAGS,
    RF_ROLLING_WINDOWS,
    RF_N_ESTIMATORS,
    RF_RANDOM_STATE,
)

from timeseries_forecasting.utils.data_utils import (
    load_time_series,
    train_test_split_series,
)
from timeseries_forecasting.features import build_rf_train_test
from timeseries_forecasting.evaluation.evaluation import evaluate_forecast

from timeseries_forecasting.models.arima_model import ArimaForecaster
from timeseries_forecasting.models.ets_model import ETSForecaster
from timeseries_forecasting.models.rf_model import RandomForestForecaster


def run_arima(train: pd.Series, test: pd.Series):
    print("\n=== SARIMA ===")
    arima = ArimaForecaster(order=ARIMA_ORDER, seasonal_order=ARIMA_SEASONAL_ORDER)
    arima.fit(train_series=train)

    # forecast over the full length of the test set
    forecast_steps = len(test)
    y_pred = arima.forecast(steps=forecast_steps)

    # align indices
    y_pred.index = test.index

    metrics = evaluate_forecast(test, y_pred)
    print("Metrics:", metrics)
    return metrics, y_pred


def run_ets(train: pd.Series, test: pd.Series):
    print("\n=== ETS (Holt-Winters) ===")
    ets = ETSForecaster(
        trend=ETS_TREND,
        seasonal=ETS_SEASONAL,
        seasonal_periods=ETS_SEASONAL_PERIODS,
    )
    ets.fit(train_series=train)
    forecast_steps = len(test)
    y_pred = ets.forecast(steps=forecast_steps)
    y_pred.index = test.index

    metrics = evaluate_forecast(test, y_pred)
    print("Metrics:", metrics)
    return metrics, y_pred


def run_random_forest(full_series: pd.Series):
    print("\n=== Random Forest (feature-based) ===")
    X_train, X_test, y_train, y_test = build_rf_train_test(
        full_series,
        lags=RF_LAGS,
        rolling_windows=RF_ROLLING_WINDOWS,
        test_size_ratio=TEST_SIZE_RATIO,
    )

    rf = RandomForestForecaster(
        n_estimators=RF_N_ESTIMATORS,
        random_state=RF_RANDOM_STATE,
    )
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)

    metrics = evaluate_forecast(y_test, y_pred)
    print("Metrics:", metrics)
    return metrics, y_pred


def main():
    # 1. Load data
    series = load_time_series(
        RAW_DATA_DIR / "kWh_per_hour_node1.csv",
        time_col="Date_Time",
        value_col="kWh",
    )

    # 2. Split into train/test for ARIMA and ETS
    train, test = train_test_split_series(series, test_size=TEST_SIZE_RATIO)

    # 3. Run models
    arima_metrics, arima_pred = run_arima(train, test)
    ets_metrics, ets_pred = run_ets(train, test)
    rf_metrics, rf_pred = run_random_forest(series)

    print("\n=== Summary ===")
    print("ARIMA:", arima_metrics)
    print("ETS:", ets_metrics)
    print("Random Forest:", rf_metrics)


if __name__ == "__main__":
    main()
