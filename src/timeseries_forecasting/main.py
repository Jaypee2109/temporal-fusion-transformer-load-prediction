from pathlib import Path
import pandas as pd
import mlflow
import matplotlib.pyplot as plt
import random
import numpy as np
import time

from timeseries_forecasting.config import (
    PROCESSED_DATA_DIR,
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
    RF_FAIR_MODE,
    RF_USE_TEMPORAL_FEATURES,
    RF_USE_CALENDAR_FEATURES,
    RF_USE_WEATHER_FEATURES,
    TFT_MAX_ENCODER_LENGTH,
    TFT_MAX_PREDICTION_LENGTH,
    TFT_HIDDEN_SIZE,
    TFT_ATTENTION_HEAD_SIZE,
    TFT_DROPOUT,
    TFT_HIDDEN_CONTINUOUS_SIZE,
    TFT_LEARNING_RATE,
    TFT_BATCH_SIZE,
    TFT_MAX_EPOCHS,
    TFT_PATIENCE,
    TFT_USE_LAG_FEATURES,
    TFT_USE_FUTURE_WEATHER,
    COMBINED_DATA_PATH,
    BASELINE_INTERPOLATE_GAPS,
)

from timeseries_forecasting.utils.data_utils import (
    load_time_series,
    get_file_hash,
    load_combined_dataset,
    extract_series_from_combined,
    interpolate_series_gaps,
)
from timeseries_forecasting.evaluation.evaluation import evaluate_forecast

# New modular evaluation pipeline
from timeseries_forecasting.evaluation import (
    Evaluator,
    EvaluationConfig,
    MLflowEvaluationLogger,
    get_adapter,
)

from timeseries_forecasting.models.base_model import BaseForecaster
from timeseries_forecasting.models.arima_model import ArimaForecaster
from timeseries_forecasting.models.ets_model import ETSForecaster
from timeseries_forecasting.models.rf_model import RandomForestForecaster
from timeseries_forecasting.models.tft_model import TFTForecaster

# Set global seeds for "safety"
np.random.seed(RANDOM_STATE)
random.seed(RANDOM_STATE)


def run_baseline_evaluation(
    model: BaseForecaster,
    data: dict,
    config: EvaluationConfig = None,
) -> None:
    """
    Run comprehensive evaluation for baseline models (ARIMA, ETS, RF).

    Uses the new modular evaluation pipeline to get per-horizon,
    temporal, and error distribution metrics.

    Args:
        model: Trained baseline model
        data: Data dict from model.prepare_data()
        config: Evaluation configuration (defaults to production config for test-only)
    """
    # Baseline models only have train/test (no val)
    config = config or EvaluationConfig.default_production()
    # Override splits for baseline models (no validation)
    config = EvaluationConfig(
        splits=["train", "test"],
        point_metrics=config.point_metrics,
        quantile_metrics=[],  # Baseline models don't have quantiles
        horizons=config.horizons,
        temporal=config.temporal,
        quantiles=None,
        per_series=False,  # Single series
        aggregate_fn=config.aggregate_fn,
    )

    evaluator = Evaluator(config)

    try:
        adapter = get_adapter(model.get_name())
    except ValueError:
        print(f"  No adapter for {model.get_name()}, skipping comprehensive eval")
        return

    print("\nRunning comprehensive evaluation...")

    # Collect predictions for each split
    all_predictions = []
    for split in config.splits:
        if split == "val" and not adapter.supports_val_predictions():
            continue
        if split == "train" and not adapter.supports_train_predictions():
            continue

        try:
            pred_result = adapter.get_predictions(model, data, split, series_id=None)
            if len(pred_result) > 0:
                evaluator.add_predictions(split, pred_result)
                all_predictions.append(pred_result)
        except Exception as e:
            print(f"  Warning: Could not get {split} predictions: {e}")

    # Run evaluation
    eval_result = evaluator.evaluate(
        model_name=model.get_name(),
        model_params=model.get_params(),
    )

    # Log to MLflow
    logger = MLflowEvaluationLogger()
    logger.log(eval_result)
    logger.log_artifact(eval_result)
    logger.log_metrics_csv(eval_result)  # CSV for easy analysis

    # Log raw predictions and error analysis
    if all_predictions:
        logger.log_predictions(all_predictions)
        logger.log_error_analysis(all_predictions)

    # Print summary
    print("\n" + "-" * 40)
    print("Comprehensive Evaluation Summary")
    print("-" * 40)
    print(eval_result.summary())


def run_comprehensive_evaluation(
    model: TFTForecaster,
    data: dict,
    series_ids: list,
    config: EvaluationConfig = None,
) -> None:
    """
    Run comprehensive evaluation using the new modular pipeline.

    This evaluates on train/val/test splits with per-series breakdown
    and logs all metrics to MLflow.

    Args:
        model: Trained TFT model
        data: Data dict from model.prepare_data()
        series_ids: List of series IDs to evaluate
        config: Evaluation configuration (defaults to comprehensive)
    """
    config = config or EvaluationConfig.default_comprehensive()
    evaluator = Evaluator(config)
    adapter = get_adapter(model.get_name())

    print("\nRunning comprehensive evaluation...")

    # Collect predictions for each split and series
    all_predictions = []
    for split in config.splits:
        if split == "val" and not adapter.supports_val_predictions():
            continue

        for series_id in series_ids:
            try:
                pred_result = adapter.get_predictions(model, data, split, series_id)
                if len(pred_result) > 0:
                    evaluator.add_predictions(split, pred_result)
                    all_predictions.append(pred_result)
            except Exception as e:
                print(
                    f"  Warning: Could not get {split} predictions for {series_id}: {e}"
                )

    # Run evaluation
    eval_result = evaluator.evaluate(
        model_name=model.get_name(),
        model_params=model.get_params(),
    )

    # Log to MLflow
    logger = MLflowEvaluationLogger()
    logger.log(eval_result)
    logger.log_artifact(eval_result)
    logger.log_metrics_csv(eval_result)  # CSV for easy analysis

    # Log raw predictions and error analysis
    if all_predictions:
        logger.log_predictions(all_predictions)
        logger.log_error_analysis(all_predictions)

    # Print summary
    print("\n" + "=" * 60)
    print("Comprehensive Evaluation Summary")
    print("=" * 60)
    print(eval_result.summary())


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

        # 8. Run comprehensive evaluation with new pipeline
        # This adds train/test metrics, per-horizon analysis, temporal metrics
        try:
            run_baseline_evaluation(model, data)
        except Exception as e:
            print(f"Warning: Comprehensive evaluation failed: {e}")

        return metrics, y_pred


def run_global_model(
    model: TFTForecaster,
    df: pd.DataFrame,
    test_size_ratio: float,
    data_source: str,
    data_hash: str,
    series_ids: list,
):
    """
    Run a global multi-series model (like TFT) that trains once across all series
    and evaluates per series.

    Args:
        model: TFT model instance
        df: Combined DataFrame with all series
        test_size_ratio: Test split ratio
        data_source: Data source name
        data_hash: Data hash for versioning
        series_ids: List of series to evaluate individually

    Returns:
        Dictionary mapping series_id to (metrics, predictions)
    """
    model_name = model.get_name()
    print(f"\n=== {model_name} (Global Multi-Series) ===")

    results = {}

    # Single MLflow run for global training
    with mlflow.start_run(run_name=f"{model_name}_Global"):
        # Set tags for easy filtering in MLflow UI
        mlflow.set_tags({
            "model": model_name,
            "node": "all",
            "model_type": "deep_learning",
            "multi_series": "true",
        })

        # 1. Prepare data (all series together)
        print("Preparing multi-series data...")
        data = model.prepare_data(df, test_size_ratio)
        full_data = data["data"]

        # 2. Log Parameters
        params = model.get_params()
        params["random_state"] = RANDOM_STATE
        params["test_size_ratio"] = test_size_ratio
        params["data_source"] = data_source
        params["data_hash"] = data_hash
        params["num_series"] = data["unique_series"]
        params["num_groups"] = data["unique_groups"]
        params["forecast_horizon"] = model.max_prediction_length

        # Data statistics (matching baseline format)
        params["series_ids"] = str(series_ids)
        params["series_start"] = str(full_data["ds"].min())
        params["series_end"] = str(full_data["ds"].max())
        params["series_freq"] = "H"  # Hourly data
        params["reference_start"] = str(
            data["reference_start"]
        )  # For production time_idx

        # Features used (covariates)
        covariate_cols = [
            c
            for c in full_data.columns
            if c not in ["series_id", "ds", "time_idx", "segment_id", "group_id", "kWh"]
        ]
        params["features_used"] = str(covariate_cols)

        mlflow.log_params(params)

        # Log data metrics (matching baseline format)
        mlflow.log_metric("total_rows", data["total_rows"])
        mlflow.log_metric("unique_series", data["unique_series"])
        mlflow.log_metric("unique_groups", data["unique_groups"])

        # Split info metrics
        val_cutoff_idx = data["val_cutoff_idx"]
        test_cutoff_idx = data["test_cutoff_idx"]
        train_data = full_data[full_data["time_idx"] <= val_cutoff_idx]
        val_data = full_data[
            (full_data["time_idx"] > val_cutoff_idx)
            & (full_data["time_idx"] < test_cutoff_idx)
        ]
        test_data = full_data[full_data["time_idx"] >= test_cutoff_idx]

        mlflow.log_metric("train_size", len(train_data))
        mlflow.log_metric("val_size", len(val_data))
        mlflow.log_metric("test_size", len(test_data))
        mlflow.log_metric("val_cutoff_idx", val_cutoff_idx)
        mlflow.log_metric("test_cutoff_idx", test_cutoff_idx)

        # Training data statistics (for drift detection)
        train_target = train_data["kWh"].dropna()
        mlflow.log_metric("train_mean", float(train_target.mean()))
        mlflow.log_metric("train_std", float(train_target.std()))
        mlflow.log_metric("train_min", float(train_target.min()))
        mlflow.log_metric("train_max", float(train_target.max()))

        # 3. Train global model (with timing)
        print("Training global TFT model...")
        fit_start = time.time()
        model.fit(data)
        fit_duration = time.time() - fit_start
        mlflow.log_metric("fit_time_seconds", fit_duration)
        print(f"Training completed in {fit_duration:.2f}s")

        # 3b. Log TFT-specific training metrics
        if model.trainer is not None:
            # Epochs trained
            epochs_trained = model.trainer.current_epoch
            mlflow.log_metric("epochs_trained", epochs_trained)
            mlflow.log_metric("max_epochs", model.max_epochs)

            # Early stopping info
            early_stopped = epochs_trained < model.max_epochs - 1
            mlflow.log_param("early_stopped", early_stopped)

            # Best model checkpoint info
            if model.best_model_path:
                mlflow.log_param("best_model_path", model.best_model_path)
                # Log model checkpoint as artifact
                mlflow.log_artifact(model.best_model_path, artifact_path="model")

            # Training/validation loss from callback logs
            if hasattr(model.trainer, "callback_metrics"):
                callback_metrics = model.trainer.callback_metrics
                if "val_loss" in callback_metrics:
                    mlflow.log_metric(
                        "best_val_loss", float(callback_metrics["val_loss"])
                    )
                if "train_loss" in callback_metrics:
                    mlflow.log_metric(
                        "final_train_loss", float(callback_metrics["train_loss"])
                    )

        # 3c. Save full model for production inference
        # This includes the training dataset (needed for from_dataset) and model weights
        import pickle
        import tempfile
        import os

        with tempfile.TemporaryDirectory() as tmpdir:
            # Save training dataset (required for TimeSeriesDataSet.from_dataset)
            # This contains encoders fitted on training data only
            dataset_path = os.path.join(tmpdir, "training_dataset.pkl")
            with open(dataset_path, "wb") as f:
                pickle.dump(model.training_dataset, f)
            mlflow.log_artifact(dataset_path, artifact_path="model")

            # Save model config for easy reconstruction
            config = {
                "params": model.get_params(),
                "best_model_path": model.best_model_path,
                "reference_start": model.reference_start,  # For production time_idx
            }
            config_path = os.path.join(tmpdir, "model_config.pkl")
            with open(config_path, "wb") as f:
                pickle.dump(config, f)
            mlflow.log_artifact(config_path, artifact_path="model")

        print("Model artifacts saved to MLflow")

        # 4. Evaluate per series
        print("\nEvaluating per series...")
        for series_id in series_ids:
            print(f"  Evaluating {series_id}...")

            # Nested run for each series evaluation
            with mlflow.start_run(run_name=f"{model_name}_{series_id}", nested=True):
                # Set tags for easy filtering
                node_name = series_id.replace("_with_weather", "")
                mlflow.set_tags({
                    "model": model_name,
                    "node": node_name,
                    "model_type": "deep_learning",
                })

                # Predict for this series
                predict_start = time.time()
                y_pred = model.predict(data, series_id=series_id)
                predict_duration = time.time() - predict_start
                mlflow.log_metric("predict_time_seconds", predict_duration)

                # Get actual test values for this series
                full_data = data["data"]
                test_cutoff_idx = data["test_cutoff_idx"]
                test_data = full_data[full_data["time_idx"] >= test_cutoff_idx]
                series_test = test_data[test_data["series_id"] == series_id]

                if len(series_test) == 0 or len(y_pred) == 0:
                    print(f"    Warning: No test data or predictions for {series_id}")
                    continue

                # Align predictions with test data
                y_test = series_test.set_index("ds")["kWh"]

                # Only evaluate on overlapping timestamps
                common_idx = y_test.index.intersection(y_pred.index)
                if len(common_idx) == 0:
                    print(f"    Warning: No overlapping timestamps for {series_id}")
                    continue

                y_test_aligned = y_test.loc[common_idx]
                y_pred_aligned = y_pred.loc[common_idx]

                # Evaluate
                metrics = evaluate_forecast(y_test_aligned, y_pred_aligned)
                mlflow.log_metrics({k.lower(): v for k, v in metrics.items()})

                # Log series-specific parameters
                mlflow.log_param("series_id", series_id)
                mlflow.log_param("model_type", model_name)
                mlflow.log_metric("test_samples", len(y_test_aligned))

                # Plot
                log_forecast_plot(
                    y_test_aligned, y_pred_aligned, f"{model_name}_{series_id}"
                )

                print(f"    {series_id} Metrics:", metrics)
                results[series_id] = (metrics, y_pred_aligned)

        # 5. Log aggregate metrics across all series
        if results:
            all_mae = [m["MAE"] for m, _ in results.values() if not np.isnan(m["MAE"])]
            all_rmse = [
                m["RMSE"] for m, _ in results.values() if not np.isnan(m["RMSE"])
            ]
            all_mape = [
                m["MAPE"] for m, _ in results.values() if not np.isnan(m["MAPE"])
            ]

            if all_mae:
                mlflow.log_metric("aggregate_mae_mean", float(np.mean(all_mae)))
                mlflow.log_metric("aggregate_mae_std", float(np.std(all_mae)))
            if all_rmse:
                mlflow.log_metric("aggregate_rmse_mean", float(np.mean(all_rmse)))
                mlflow.log_metric("aggregate_rmse_std", float(np.std(all_rmse)))
            if all_mape:
                mlflow.log_metric("aggregate_mape_mean", float(np.mean(all_mape)))
                mlflow.log_metric("aggregate_mape_std", float(np.std(all_mape)))

            # Total predictions made
            total_predictions = sum(len(preds) for _, preds in results.values())
            mlflow.log_metric("total_predictions", total_predictions)

        # 6. Run comprehensive evaluation with new pipeline
        # This adds train/val metrics, per-horizon analysis, and quantile metrics
        try:
            run_comprehensive_evaluation(model, data, series_ids)
        except Exception as e:
            print(f"Warning: Comprehensive evaluation failed: {e}")

        print(f"\nGlobal training time: {fit_duration:.2f}s")

    return results


def run_baseline_from_combined(
    model: BaseForecaster,
    combined_df: pd.DataFrame,
    series_id: str,
    test_size_ratio: float,
    data_source: str,
    data_hash: str,
):
    """
    Run a baseline model using data extracted from the combined dataset.

    This ensures all models (baseline and TFT) use identical preprocessed data:
    same outlier handling, same segment filtering, same train/test splits.

    Args:
        model: Baseline model instance (ARIMA, ETS, RF)
        combined_df: Combined dataset from load_combined_dataset()
        series_id: Which series to use (e.g., "node3_with_weather")
        test_size_ratio: Ratio for test split
        data_source: Name of data source for logging
        data_hash: Hash of data file for versioning

    Returns:
        tuple: (metrics dict, predictions Series)
    """
    model_name = model.get_name()
    print(f"\n=== {model_name} (from combined dataset) ===")

    # Extract series data from combined dataset
    series_data = extract_series_from_combined(combined_df, series_id, test_size_ratio)

    # Apply interpolation for statistical models (SARIMA/ETS) to enable seasonality
    if BASELINE_INTERPOLATE_GAPS and model_name in ("SARIMA", "ETS_HoltWinters"):
        series_data = {
            **series_data,
            "train": interpolate_series_gaps(series_data["train"]),
            "test": interpolate_series_gaps(series_data["test"]),
        }
        # Update sizes after interpolation (gaps are now filled)
        series_data["train_size"] = len(series_data["train"])
        series_data["test_size"] = len(series_data["test"])

    # Start MLflow Run
    with mlflow.start_run(run_name=f"{model_name}_{series_id}"):
        # Set tags for easy filtering in MLflow UI
        node_name = series_id.replace("_with_weather", "")
        mlflow.set_tags({
            "model": model_name,
            "node": node_name,
            "model_type": "baseline",
        })

        # Create data dict in format expected by model
        # For ARIMA/ETS: just need train/test series
        # For RF: need to build features from series_df
        if model_name == "RandomForest":
            # RF needs feature matrices - build from series_df
            series_df = series_data["series_df"]
            val_cutoff = series_data["val_cutoff_idx"]
            test_cutoff = series_data["test_cutoff_idx"]

            # Get feature columns based on model configuration (fair_mode, etc.)
            available_cols = series_df.columns.tolist()
            feature_cols = model.get_feature_columns(available_cols)

            if not feature_cols:
                print(
                    f"  Warning: No features found for RF config, using default features"
                )
                # Fall back to building features from kWh
                from timeseries_forecasting.features import build_rf_train_test

                full_series = series_df.set_index("ds")["kWh"]
                X_train, X_test, y_train, y_test = build_rf_train_test(
                    full_series,
                    lags=model.lags,
                    rolling_windows=model.rolling_windows,
                    test_size_ratio=test_size_ratio,
                )
                data = {
                    "X_train": X_train,
                    "X_test": X_test,
                    "y_train": y_train,
                    "y_test": y_test,
                    "train_size": len(y_train),
                    "test_size": len(y_test),
                    "features_used": X_train.columns.tolist(),
                }
            else:
                # Use pre-computed features from combined dataset
                # Identify categorical columns that need one-hot encoding
                categorical_cols = [
                    c
                    for c in feature_cols
                    if c in ["day_of_week", "day_type", "weather_code"]
                ]
                numeric_cols = [c for c in feature_cols if c not in categorical_cols]

                train_df = series_df[series_df["time_idx"] < val_cutoff].copy()
                test_df = series_df[series_df["time_idx"] >= test_cutoff].copy()

                # One-hot encode categorical features
                if categorical_cols:
                    # Combine for consistent encoding
                    combined = pd.concat([train_df, test_df], ignore_index=False)
                    encoded_dfs = []
                    for col in categorical_cols:
                        if col in combined.columns:
                            dummies = pd.get_dummies(
                                combined[col], prefix=col, dtype=float
                            )
                            encoded_dfs.append(dummies)

                    if encoded_dfs:
                        encoded = pd.concat(encoded_dfs, axis=1)
                        # Split back
                        train_encoded = encoded.iloc[: len(train_df)]
                        test_encoded = encoded.iloc[len(train_df) :]
                        train_encoded.index = train_df.index
                        test_encoded.index = test_df.index

                        # Combine numeric + encoded features
                        X_train = pd.concat(
                            [train_df[numeric_cols], train_encoded], axis=1
                        )
                        X_test = pd.concat(
                            [test_df[numeric_cols], test_encoded], axis=1
                        )
                        final_feature_cols = X_train.columns.tolist()
                    else:
                        X_train = train_df[numeric_cols]
                        X_test = test_df[numeric_cols]
                        final_feature_cols = numeric_cols
                else:
                    X_train = train_df[numeric_cols]
                    X_test = test_df[numeric_cols]
                    final_feature_cols = numeric_cols

                y_train = train_df["kWh"]
                y_test = test_df["kWh"]

                # Drop rows with NaN in features or target
                valid_train = X_train.notna().all(axis=1) & y_train.notna()
                valid_test = X_test.notna().all(axis=1) & y_test.notna()

                X_train = X_train[valid_train]
                y_train = y_train[valid_train]
                X_test = X_test[valid_test]
                y_test = y_test[valid_test]

                # Set datetime index
                X_train.index = train_df.loc[valid_train, "ds"]
                X_test.index = test_df.loc[valid_test, "ds"]
                y_train.index = train_df.loc[valid_train, "ds"]
                y_test.index = test_df.loc[valid_test, "ds"]

                data = {
                    "X_train": X_train,
                    "X_test": X_test,
                    "y_train": y_train,
                    "y_test": y_test,
                    "train_size": len(y_train),
                    "test_size": len(y_test),
                    "features_used": final_feature_cols,
                }
        else:
            # ARIMA/ETS just need train/test series
            data = {
                "train": series_data["train"],
                "test": series_data["test"],
                "train_size": series_data["train_size"],
                "test_size": series_data["test_size"],
                "features_used": ["kWh"],
            }

        # Log Parameters
        params = model.get_params()
        params["random_state"] = RANDOM_STATE
        params["test_size_ratio"] = test_size_ratio
        params["data_source"] = data_source
        params["data_hash"] = data_hash
        params["series_id"] = series_id
        params["features_used"] = str(data["features_used"])
        params["val_cutoff_idx"] = series_data["val_cutoff_idx"]
        params["test_cutoff_idx"] = series_data["test_cutoff_idx"]

        # Time series metadata
        train_data = data.get("y_train") if "y_train" in data else data.get("train")
        test_data_series = data.get("y_test") if "y_test" in data else data.get("test")
        params["series_start"] = str(train_data.index[0])
        params["series_end"] = str(test_data_series.index[-1])
        params["series_freq"] = "H"
        params["forecast_horizon"] = FORECAST_HORIZON

        mlflow.log_params(params)

        # Log data metrics
        mlflow.log_metric("train_size", data["train_size"])
        mlflow.log_metric("test_size", data["test_size"])
        mlflow.log_metric("val_cutoff_idx", series_data["val_cutoff_idx"])
        mlflow.log_metric("test_cutoff_idx", series_data["test_cutoff_idx"])

        # Training data statistics
        mlflow.log_metric("train_mean", float(train_data.mean()))
        mlflow.log_metric("train_std", float(train_data.std()))
        mlflow.log_metric("train_min", float(train_data.min()))
        mlflow.log_metric("train_max", float(train_data.max()))

        # Fit model
        fit_start = time.time()
        model.fit(data)
        fit_duration = time.time() - fit_start
        mlflow.log_metric("fit_time_seconds", fit_duration)

        # Make predictions
        predict_start = time.time()
        y_pred = model.predict(data)
        predict_duration = time.time() - predict_start
        mlflow.log_metric("predict_time_seconds", predict_duration)

        # Get test data for evaluation
        y_test = data.get("y_test") if "y_test" in data else data.get("test")

        # Evaluate
        metrics = evaluate_forecast(y_test, y_pred)
        mlflow.log_metrics({k.lower(): v for k, v in metrics.items()})

        # Log plot
        log_forecast_plot(y_test, y_pred, f"{model_name}_{series_id}")

        print(f"Metrics: {metrics}")
        print(f"Fit time: {fit_duration:.2f}s, Predict time: {predict_duration:.2f}s")

        # Run comprehensive evaluation
        try:
            run_baseline_evaluation(model, data)
        except Exception as e:
            print(f"Warning: Comprehensive evaluation failed: {e}")

        return metrics, y_pred


def main():
    # Set the experiment name once
    mlflow.set_experiment("Load_Forecasting")

    # Load the combined dataset (preprocessed with outlier removal, segment filtering)
    if not COMBINED_DATA_PATH.exists():
        print(f"Error: Combined dataset not found at {COMBINED_DATA_PATH}")
        print("Please run: python dashboard/data_combine.py first")
        return

    print("Loading combined dataset...")
    combined_df = load_combined_dataset(COMBINED_DATA_PATH)
    data_hash = get_file_hash(COMBINED_DATA_PATH)
    data_source = COMBINED_DATA_PATH.name

    # Get available series
    series_ids = sorted(combined_df["series_id"].unique())
    print(f"Found {len(series_ids)} series: {series_ids}")

    # Select which series to use for baseline models
    # Default: use node3_with_weather (or first available if not found)
    baseline_series_id = "node3_with_weather"
    if baseline_series_id not in series_ids:
        baseline_series_id = series_ids[0]
        print(f"Using {baseline_series_id} for baseline models")

    # Create model instances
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
        fair_mode=RF_FAIR_MODE,
        use_temporal_features=RF_USE_TEMPORAL_FEATURES,
        use_calendar_features=RF_USE_CALENDAR_FEATURES,
        use_weather_features=RF_USE_WEATHER_FEATURES,
    )

    # Run baseline models using combined dataset
    print("\n" + "=" * 60)
    print("Running Baseline Models (using combined preprocessed dataset)")
    print("=" * 60)

    run_baseline_from_combined(
        arima_model,
        combined_df,
        baseline_series_id,
        TEST_SIZE_RATIO,
        data_source,
        data_hash,
    )
    run_baseline_from_combined(
        ets_model,
        combined_df,
        baseline_series_id,
        TEST_SIZE_RATIO,
        data_source,
        data_hash,
    )
    run_baseline_from_combined(
        rf_model,
        combined_df,
        baseline_series_id,
        TEST_SIZE_RATIO,
        data_source,
        data_hash,
    )

    # 4. Run TFT (global multi-series model)
    if COMBINED_DATA_PATH.exists():
        print("\n" + "=" * 80)
        print("Running TFT (Temporal Fusion Transformer) - Global Multi-Series Model")
        print("=" * 80)
        # Load combined dataset
        combined_df = load_combined_dataset(COMBINED_DATA_PATH)
        combined_hash = get_file_hash(COMBINED_DATA_PATH)
        # Get unique series IDs
        series_ids = sorted(combined_df["series_id"].unique())
        print(f"Found {len(series_ids)} series: {series_ids}")
        # Create TFT model
        tft_model = TFTForecaster(
            max_encoder_length=TFT_MAX_ENCODER_LENGTH,
            max_prediction_length=TFT_MAX_PREDICTION_LENGTH,
            hidden_size=TFT_HIDDEN_SIZE,
            attention_head_size=TFT_ATTENTION_HEAD_SIZE,
            dropout=TFT_DROPOUT,
            hidden_continuous_size=TFT_HIDDEN_CONTINUOUS_SIZE,
            learning_rate=TFT_LEARNING_RATE,
            batch_size=TFT_BATCH_SIZE,
            max_epochs=TFT_MAX_EPOCHS,
            patience=TFT_PATIENCE,
            random_state=RANDOM_STATE,
            use_lag_features=TFT_USE_LAG_FEATURES,
            use_future_weather=TFT_USE_FUTURE_WEATHER,
        )
        # Train and evaluate
        tft_results = run_global_model(
            model=tft_model,
            df=combined_df,
            test_size_ratio=TEST_SIZE_RATIO,
            data_source=COMBINED_DATA_PATH.name,
            data_hash=combined_hash,
            series_ids=series_ids,
        )
        print("\n" + "=" * 80)
        print("TFT Results Summary:")
        print("=" * 80)
        for series_id, (metrics, _) in tft_results.items():
            print(
                f"{series_id}: MAE={metrics.get('MAE', 0):.2f}, "
                f"RMSE={metrics.get('RMSE', 0):.2f}, "
                f"MAPE={metrics.get('MAPE', 0):.2f}%"
            )
    else:
        print(f"\nWarning: Combined dataset not found at {COMBINED_DATA_PATH}")
        print("Skipping TFT model. Run dashboard/data_combine.py first.")


if __name__ == "__main__":
    main()
