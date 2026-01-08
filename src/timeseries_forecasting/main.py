from pathlib import Path
import pandas as pd
import mlflow
import matplotlib.pyplot as plt
import random
import numpy as np
import time

from timeseries_forecasting.config import (
    RAW_DATA_DIR,
    TEST_SIZE_RATIO,
    FORECAST_HORIZON,
    RANDOM_STATE,
    ARIMA_ORDER,
    ARIMA_SEASONAL_ORDER,
    ETS_TREND,
    ETS_SEASONAL,
    ETS_SEASONAL_PERIODS,
    RF_LAGS,
    RF_ROLLING_WINDOWS,
    RF_N_ESTIMATORS,
)

from timeseries_forecasting.utils.data_utils import (
    load_time_series,
    get_file_hash,
)
from timeseries_forecasting.evaluation.evaluation import evaluate_forecast

from timeseries_forecasting.models.base_model import BaseForecaster
from timeseries_forecasting.models.arima_model import ArimaForecaster
from timeseries_forecasting.models.ets_model import ETSForecaster
from timeseries_forecasting.models.rf_model import RandomForestForecaster

# Set global seeds for "safety"
np.random.seed(RANDOM_STATE)
random.seed(RANDOM_STATE)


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


def run_model(
    model: BaseForecaster,
    series: pd.Series,
    test_size_ratio: float,
    data_source: str,
    data_hash: str,
):
    """
    Unified method to run any forecasting model.

    Args:
        model: An instance of BaseForecaster (ARIMA, ETS, RandomForest, etc.)
        series: The full time series data
        test_size_ratio: Ratio of data to use for testing
        data_source: Name of the data source file
        data_hash: MD5 hash of the data file

    Returns:
        tuple: (metrics dict, predictions Series)
    """
    model_name = model.get_name()
    print(f"\n=== {model_name} ===")

    # Start MLflow Run
    with mlflow.start_run(run_name=model_name):
        # 1. Prepare data (model-specific)
        data = model.prepare_data(series, test_size_ratio)

        # 2. Log Parameters (configuration/inputs)
        params = model.get_params()

        # Global parameters (reproducibility & data tracking)
        params["random_state"] = RANDOM_STATE
        params["test_size_ratio"] = test_size_ratio
        params["data_source"] = data_source
        params["data_hash"] = data_hash
        params["features_used"] = str(data["features_used"])

        # Time series metadata (descriptive strings)
        params["series_start"] = str(series.index[0])
        params["series_end"] = str(series.index[-1])
        params["series_freq"] = (
            str(series.index.freq) if series.index.freq else "inferred"
        )
        params["forecast_horizon"] = FORECAST_HORIZON

        mlflow.log_params(params)

        # 2b. Log Metrics (measurements/outputs about data)
        mlflow.log_metric("train_size", data["train_size"])
        mlflow.log_metric("test_size", data["test_size"])
        mlflow.log_metric("series_length", len(series))

        # Get train data for statistics
        train_data = data.get("y_train") if "y_train" in data else data.get("train")

        # Training data statistics (for detecting data drift later)
        mlflow.log_metric("train_mean", float(train_data.mean()))
        mlflow.log_metric("train_std", float(train_data.std()))
        mlflow.log_metric("train_min", float(train_data.min()))
        mlflow.log_metric("train_max", float(train_data.max()))

        # 3. Fit the model (with timing)
        fit_start = time.time()
        model.fit(data)
        fit_duration = time.time() - fit_start
        mlflow.log_metric("fit_time_seconds", fit_duration)

        # 4. Make predictions (with timing)
        predict_start = time.time()
        y_pred = model.predict(data)
        predict_duration = time.time() - predict_start
        mlflow.log_metric("predict_time_seconds", predict_duration)

        # 5. Get test data for evaluation
        y_test = data.get("y_test") if "y_test" in data else data.get("test")

        # 6. Evaluate and log metrics
        metrics = evaluate_forecast(y_test, y_pred)
        mlflow.log_metrics({k.lower(): v for k, v in metrics.items()})

        # 7. Log Artifacts (Plot)
        log_forecast_plot(y_test, y_pred, model_name)

        print("Metrics:", metrics)
        print(f"Fit time: {fit_duration:.2f}s, Predict time: {predict_duration:.2f}s")
        return metrics, y_pred


def main():
    # Set the experiment name once
    mlflow.set_experiment("Load_Forecasting")

    data_path = RAW_DATA_DIR / "node1_with_weather.csv"
    data_hash = get_file_hash(data_path)

    # 1. Load data
    series = load_time_series(
        data_path,
        time_col="Date_Time",
        value_col="kWh",
    )

    # 2. Create model instances with their configurations
    arima_model = ArimaForecaster(
        order=ARIMA_ORDER, seasonal_order=ARIMA_SEASONAL_ORDER
    )

    ets_model = ETSForecaster(
        trend=ETS_TREND,
        seasonal=ETS_SEASONAL,
        seasonal_periods=ETS_SEASONAL_PERIODS,
    )

    rf_model = RandomForestForecaster(
        n_estimators=RF_N_ESTIMATORS,
        random_state=RANDOM_STATE,
        lags=RF_LAGS,
        rolling_windows=RF_ROLLING_WINDOWS,
    )

    # 3. Run all models using the unified run_model method
    run_model(arima_model, series, TEST_SIZE_RATIO, data_path.name, data_hash)
    run_model(ets_model, series, TEST_SIZE_RATIO, data_path.name, data_hash)
    run_model(rf_model, series, TEST_SIZE_RATIO, data_path.name, data_hash)


if __name__ == "__main__":
    main()
