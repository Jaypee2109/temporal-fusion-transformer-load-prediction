"""
Entry point for running the timeseries_forecasting package as a module.

Usage:
    python -m timeseries_forecasting <command> [options]

Commands:
    preprocess  Prepare raw data for training
    train       Train a forecasting model (TFT, ARIMA, ETS, RF)
    evaluate    Evaluate a trained model
    serve       Start the inference API server
    info        Show data or model information
    mlflow      Start MLflow UI

Examples:
    python -m timeseries_forecasting preprocess data/*.csv -o combined.csv
    python -m timeseries_forecasting train --model tft
    python -m timeseries_forecasting evaluate --run-id abc123
    python -m timeseries_forecasting serve --run-id abc123
    python -m timeseries_forecasting info --data combined.csv
"""
from timeseries_forecasting.cli.main import main

if __name__ == "__main__":
    main()
