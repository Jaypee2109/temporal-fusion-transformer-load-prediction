"""
CLI module for timeseries forecasting.

Provides a unified command-line interface with subcommands:
- preprocess: Prepare raw data for training
- train: Train forecasting models (TFT, ARIMA, ETS, RF)
- evaluate: Evaluate trained models
- serve: Start the inference API server
- info: Show data/model information
- mlflow: Start MLflow UI
"""
