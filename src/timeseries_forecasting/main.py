from pathlib import Path
import pandas as pd
import mlflow
import matplotlib.pyplot as plt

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


def log_forecast_plot(y_test, y_pred, model_name):
    """
    Generates a plot of Actual vs Forecast and logs it to MLflow.
    """
    fig, ax = plt.subplots(figsize=(10, 5))

    # Plot only the test period for clarity
    ax.plot(y_test.index, y_test, label="Actual", color="black", alpha=0.7)
    ax.plot(y_pred.index, y_pred, label="Forecast", color="blue", linestyle="--")

    ax.set_title(f"Forecast vs Actuals: {model_name}")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Save and log
    plot_path = f"{model_name}_forecast.png"
    plt.savefig(plot_path)
    mlflow.log_artifact(plot_path)
    plt.close(fig)  # Clean up memory

    # Clean up local file after logging
    Path(plot_path).unlink()


def run_arima(train: pd.Series, test: pd.Series):
    print("\n=== SARIMA ===")

    # Start MLflow Run
    with mlflow.start_run(run_name="SARIMA"):
        # 1. Log Parameters
        mlflow.log_params(
            {
                "model_type": "SARIMA",
                "order": str(ARIMA_ORDER),
                "seasonal_order": str(ARIMA_SEASONAL_ORDER),
                "train_size": len(train),
                "test_size": len(test),
            }
        )

        arima = ArimaForecaster(order=ARIMA_ORDER, seasonal_order=ARIMA_SEASONAL_ORDER)
        arima.fit(train_series=train)

        forecast_steps = len(test)
        y_pred = arima.forecast(steps=forecast_steps)
        y_pred.index = test.index

        # 2. Log Metrics
        metrics = evaluate_forecast(test, y_pred)
        mlflow.log_metrics(
            {k.lower(): v for k, v in metrics.items()}
        )  # convert to lowercase (rmse, mae)

        # 3. Log Artifacts (Plot)
        log_forecast_plot(test, y_pred, "SARIMA")

        print("Metrics:", metrics)
        return metrics, y_pred


def run_ets(train: pd.Series, test: pd.Series):
    print("\n=== ETS (Holt-Winters) ===")

    with mlflow.start_run(run_name="ETS_HoltWinters"):
        mlflow.log_params(
            {
                "model_type": "ETS",
                "trend": ETS_TREND,
                "seasonal": str(ETS_SEASONAL),
                "seasonal_periods": str(ETS_SEASONAL_PERIODS),
            }
        )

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
        mlflow.log_metrics({k.lower(): v for k, v in metrics.items()})

        log_forecast_plot(test, y_pred, "ETS")

        print("Metrics:", metrics)
        return metrics, y_pred


def run_random_forest(full_series: pd.Series):
    print("\n=== Random Forest ===")

    with mlflow.start_run(run_name="RandomForest"):

        X_train, X_test, y_train, y_test = build_rf_train_test(
            full_series,
            lags=RF_LAGS,
            rolling_windows=RF_ROLLING_WINDOWS,
            test_size_ratio=TEST_SIZE_RATIO,
        )

        # 1. Log Params (Especially important for Feature Engineering)
        mlflow.log_params(
            {
                "model_type": "RandomForest",
                "n_estimators": RF_N_ESTIMATORS,
                "random_state": RF_RANDOM_STATE,
                "lags": str(RF_LAGS),
                "rolling_windows": str(RF_ROLLING_WINDOWS),
                "features_used": str(X_train.columns.tolist()),
            }
        )

        rf = RandomForestForecaster(
            n_estimators=RF_N_ESTIMATORS,
            random_state=RF_RANDOM_STATE,
        )
        rf.fit(X_train, y_train)
        y_pred = rf.predict(X_test)

        metrics = evaluate_forecast(y_test, y_pred)
        mlflow.log_metrics({k.lower(): v for k, v in metrics.items()})

        log_forecast_plot(y_test, y_pred, "RandomForest")

        print("Metrics:", metrics)
        return metrics, y_pred


def main():
    # Set the experiment name once
    mlflow.set_experiment("Load_Forecasting")

    # 1. Load data
    series = load_time_series(
        RAW_DATA_DIR / "kWh_per_hour_node1.csv",
        time_col="Date_Time",
        value_col="kWh",
    )

    # 2. Split for Statistical Models
    train, test = train_test_split_series(series, test_size=TEST_SIZE_RATIO)

    # 3. Run models
    run_arima(train, test)
    run_ets(train, test)
    run_random_forest(series)


if __name__ == "__main__":
    main()
