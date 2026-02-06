"""
Training implementation for the CLI train command.

This module contains the core training logic extracted from main.py,
refactored to be callable from the CLI with argument overrides.
"""
import sys
from pathlib import Path
from typing import Optional, Dict, Any

import mlflow
import numpy as np
import pandas as pd
import random
import time


def resolve_series_id(requested: str, available: list) -> str:
    """
    Resolve a requested series_id to an available one.

    Handles cases where series naming differs (e.g., 'node2_with_weather' vs
    'kWh_per_hour_node2_with_weather').

    Args:
        requested: The requested series_id (e.g., 'node2_with_weather')
        available: List of available series_ids in the dataset

    Returns:
        The resolved series_id from the available list
    """
    # Exact match
    if requested in available:
        return requested

    # Try partial matching - look for series that contain the requested name
    matches = [s for s in available if requested in s]
    if len(matches) == 1:
        return matches[0]
    elif len(matches) > 1:
        # Multiple matches, prefer shorter one or first alphabetically
        return sorted(matches, key=lambda x: (len(x), x))[0]

    # Try matching by node number (e.g., 'node2' pattern)
    import re
    node_match = re.search(r'node(\d+)', requested)
    if node_match:
        node_num = node_match.group(1)
        for s in available:
            if f'node{node_num}' in s:
                return s

    # No match found - use second series if available (typically node2), else first
    if len(available) >= 2:
        return available[1]
    elif len(available) >= 1:
        return available[0]

    raise ValueError(f"No series available in dataset. Requested: {requested}")


def run_training(args):
    """
    Main entry point for training from CLI.

    Args:
        args: Parsed CLI arguments
    """
    # Import config and utilities
    from timeseries_forecasting.config import (
        COMBINED_DATA_PATH,
        TEST_SIZE_RATIO,
        RANDOM_STATE,
        # ARIMA
        ARIMA_ORDER,
        ARIMA_SEASONAL_ORDER,
        # ETS
        ETS_TREND,
        ETS_SEASONAL,
        ETS_SEASONAL_PERIODS,
        # RF
        RF_LAGS,
        RF_ROLLING_WINDOWS,
        RF_N_ESTIMATORS,
        RF_FAIR_MODE,
        RF_USE_TEMPORAL_FEATURES,
        RF_USE_CALENDAR_FEATURES,
        RF_USE_WEATHER_FEATURES,
        # TFT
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
    )
    from timeseries_forecasting.utils.data_utils import (
        get_file_hash,
        load_combined_dataset,
    )

    # Set global seeds
    np.random.seed(RANDOM_STATE)
    random.seed(RANDOM_STATE)

    # Resolve data path with helpful error messages
    data_path = Path(args.data) if args.data else COMBINED_DATA_PATH

    try:
        from timeseries_forecasting.utils.startup_checks import check_data_file
        check_data_file(data_path, "combined dataset")
    except ImportError:
        # Fallback to basic check
        if not data_path.exists():
            print(f"Error: Dataset not found at {data_path}")
            print("\nTo create the combined dataset:")
            print("  python -m timeseries_forecasting preprocess data/raw/*.csv -o data/processed/combined.csv")
            print("\nOr use existing dashboard data:")
            print("  python -m timeseries_forecasting train --data dashboard/data/combined_all_nodes.csv")
            sys.exit(1)
    except FileNotFoundError as e:
        print(str(e))
        sys.exit(1)

    # Load dataset
    print(f"Loading dataset from {data_path}...")
    combined_df = load_combined_dataset(data_path)
    data_hash = get_file_hash(data_path)
    data_source = data_path.name

    # Get available series
    series_ids = sorted(combined_df["series_id"].unique())
    print(f"Found {len(series_ids)} series: {series_ids}")

    # Resolve series_id for baseline models
    resolved_series = resolve_series_id(args.series, series_ids)
    if resolved_series != args.series:
        print(f"Resolved series '{args.series}' -> '{resolved_series}'")

    # Resolve test size
    test_size_ratio = args.test_size if args.test_size else TEST_SIZE_RATIO

    # Set MLflow experiment
    mlflow.set_experiment("Load_Forecasting")

    # Determine which models to train
    model_type = args.model.lower()

    if model_type in ("tft", "all"):
        run_tft_training(
            args=args,
            combined_df=combined_df,
            series_ids=series_ids,
            test_size_ratio=test_size_ratio,
            data_source=data_source,
            data_hash=data_hash,
            # Config defaults
            config_hidden_size=TFT_HIDDEN_SIZE,
            config_learning_rate=TFT_LEARNING_RATE,
            config_max_epochs=TFT_MAX_EPOCHS,
            config_batch_size=TFT_BATCH_SIZE,
            config_patience=TFT_PATIENCE,
            config_attention_heads=TFT_ATTENTION_HEAD_SIZE,
            config_dropout=TFT_DROPOUT,
            config_hidden_continuous_size=TFT_HIDDEN_CONTINUOUS_SIZE,
            config_max_encoder_length=TFT_MAX_ENCODER_LENGTH,
            config_max_prediction_length=TFT_MAX_PREDICTION_LENGTH,
            config_use_lag_features=TFT_USE_LAG_FEATURES,
            config_use_future_weather=TFT_USE_FUTURE_WEATHER,
        )

    if model_type in ("arima", "all"):
        run_baseline_training(
            model_type="arima",
            args=args,
            combined_df=combined_df,
            series_id=resolved_series,
            test_size_ratio=test_size_ratio,
            data_source=data_source,
            data_hash=data_hash,
            config_order=ARIMA_ORDER,
            config_seasonal_order=ARIMA_SEASONAL_ORDER,
        )

    if model_type in ("ets", "all"):
        run_baseline_training(
            model_type="ets",
            args=args,
            combined_df=combined_df,
            series_id=resolved_series,
            test_size_ratio=test_size_ratio,
            data_source=data_source,
            data_hash=data_hash,
            config_trend=ETS_TREND,
            config_seasonal=ETS_SEASONAL,
            config_seasonal_periods=ETS_SEASONAL_PERIODS,
        )

    if model_type in ("rf", "all"):
        # Determine fair_mode
        if args.fair_mode:
            fair_mode = True
        elif args.no_fair_mode:
            fair_mode = False
        else:
            fair_mode = RF_FAIR_MODE

        run_baseline_training(
            model_type="rf",
            args=args,
            combined_df=combined_df,
            series_id=resolved_series,
            test_size_ratio=test_size_ratio,
            data_source=data_source,
            data_hash=data_hash,
            config_n_estimators=args.n_estimators or RF_N_ESTIMATORS,
            config_lags=RF_LAGS,
            config_rolling_windows=RF_ROLLING_WINDOWS,
            config_fair_mode=fair_mode,
            config_use_temporal=RF_USE_TEMPORAL_FEATURES,
            config_use_calendar=RF_USE_CALENDAR_FEATURES,
            config_use_weather=RF_USE_WEATHER_FEATURES,
        )


def run_tft_training(
    args,
    combined_df: pd.DataFrame,
    series_ids: list,
    test_size_ratio: float,
    data_source: str,
    data_hash: str,
    config_hidden_size: int,
    config_learning_rate: float,
    config_max_epochs: int,
    config_batch_size: int,
    config_patience: int,
    config_attention_heads: int,
    config_dropout: float,
    config_hidden_continuous_size: int,
    config_max_encoder_length: int,
    config_max_prediction_length: int,
    config_use_lag_features: bool,
    config_use_future_weather: bool,
) -> Dict[str, Any]:
    """Train TFT model."""
    from timeseries_forecasting.config import RANDOM_STATE
    from timeseries_forecasting.models.tft_model import TFTForecaster
    from timeseries_forecasting.evaluation.evaluation import evaluate_forecast

    # Resolve hyperparameters (CLI args override config)
    hidden_size = args.hidden_size if args.hidden_size else config_hidden_size
    learning_rate = args.learning_rate if args.learning_rate else config_learning_rate
    max_epochs = args.max_epochs if args.max_epochs else config_max_epochs
    batch_size = args.batch_size if args.batch_size else config_batch_size
    patience = args.patience if args.patience else config_patience
    attention_heads = args.attention_heads if args.attention_heads else config_attention_heads
    dropout = args.dropout if args.dropout else config_dropout
    use_lag_features = args.use_lag_features if args.use_lag_features else config_use_lag_features
    use_future_weather = not args.no_future_weather if hasattr(args, 'no_future_weather') else config_use_future_weather

    # Check CUDA availability and inform user
    try:
        from timeseries_forecasting.utils.startup_checks import check_cuda_available
        cuda_ok, cuda_msg = check_cuda_available()
        if cuda_ok:
            print(f"\n{cuda_msg}")
        else:
            print(f"\nNote: {cuda_msg}")
    except ImportError:
        pass

    print("\n" + "=" * 80)
    print("Training TFT (Temporal Fusion Transformer) - Global Multi-Series Model")
    print("=" * 80)
    print(f"Hyperparameters:")
    print(f"  hidden_size: {hidden_size}")
    print(f"  learning_rate: {learning_rate}")
    print(f"  max_epochs: {max_epochs}")
    print(f"  batch_size: {batch_size}")
    print(f"  patience: {patience}")
    print(f"  use_lag_features: {use_lag_features}")
    print(f"  use_future_weather: {use_future_weather}")
    print()

    # Create model
    tft_model = TFTForecaster(
        max_encoder_length=config_max_encoder_length,
        max_prediction_length=config_max_prediction_length,
        hidden_size=hidden_size,
        attention_head_size=attention_heads,
        dropout=dropout,
        hidden_continuous_size=config_hidden_continuous_size,
        learning_rate=learning_rate,
        batch_size=batch_size,
        max_epochs=max_epochs,
        patience=patience,
        random_state=RANDOM_STATE,
        use_lag_features=use_lag_features,
        use_future_weather=use_future_weather,
    )

    model_name = tft_model.get_name()
    results = {}

    with mlflow.start_run(run_name=f"{model_name}_Global") as run:
        print(f"MLflow Run ID: {run.info.run_id}")
        mlflow.set_tags({
            "model": model_name,
            "node": "all",
            "model_type": "deep_learning",
            "multi_series": "true",
        })

        # Prepare data
        print("Preparing multi-series data...")
        data = tft_model.prepare_data(combined_df, test_size_ratio)
        full_data = data["data"]

        # Log parameters
        params = tft_model.get_params()
        params["random_state"] = RANDOM_STATE
        params["test_size_ratio"] = test_size_ratio
        params["data_source"] = data_source
        params["data_hash"] = data_hash
        params["num_series"] = data["unique_series"]
        params["num_groups"] = data["unique_groups"]
        params["forecast_horizon"] = tft_model.max_prediction_length
        params["series_ids"] = str(series_ids)
        params["series_start"] = str(full_data["ds"].min())
        params["series_end"] = str(full_data["ds"].max())
        params["series_freq"] = "H"
        params["reference_start"] = str(data["reference_start"])

        covariate_cols = [
            c for c in full_data.columns
            if c not in ["series_id", "ds", "time_idx", "segment_id", "group_id", "kWh"]
        ]
        params["features_used"] = str(covariate_cols)
        mlflow.log_params(params)

        # Log data metrics
        mlflow.log_metric("total_rows", data["total_rows"])
        mlflow.log_metric("unique_series", data["unique_series"])
        mlflow.log_metric("unique_groups", data["unique_groups"])

        val_cutoff_idx = data["val_cutoff_idx"]
        test_cutoff_idx = data["test_cutoff_idx"]
        train_data = full_data[full_data["time_idx"] <= val_cutoff_idx]
        val_data = full_data[(full_data["time_idx"] > val_cutoff_idx) & (full_data["time_idx"] < test_cutoff_idx)]
        test_data = full_data[full_data["time_idx"] >= test_cutoff_idx]

        mlflow.log_metric("train_size", len(train_data))
        mlflow.log_metric("val_size", len(val_data))
        mlflow.log_metric("test_size", len(test_data))
        mlflow.log_metric("val_cutoff_idx", val_cutoff_idx)
        mlflow.log_metric("test_cutoff_idx", test_cutoff_idx)

        train_target = train_data["kWh"].dropna()
        mlflow.log_metric("train_mean", float(train_target.mean()))
        mlflow.log_metric("train_std", float(train_target.std()))

        # Train model
        print("Training global TFT model...")
        fit_start = time.time()
        tft_model.fit(data)
        fit_duration = time.time() - fit_start
        mlflow.log_metric("fit_time_seconds", fit_duration)
        print(f"Training completed in {fit_duration:.2f}s")

        # Log TFT-specific metrics
        if tft_model.trainer is not None:
            epochs_trained = tft_model.trainer.current_epoch
            mlflow.log_metric("epochs_trained", epochs_trained)
            mlflow.log_metric("max_epochs", tft_model.max_epochs)

            early_stopped = epochs_trained < tft_model.max_epochs - 1
            mlflow.log_param("early_stopped", early_stopped)

            if tft_model.best_model_path:
                mlflow.log_param("best_model_path", tft_model.best_model_path)
                mlflow.log_artifact(tft_model.best_model_path, artifact_path="model")

            if hasattr(tft_model.trainer, "callback_metrics"):
                callback_metrics = tft_model.trainer.callback_metrics
                if "val_loss" in callback_metrics:
                    mlflow.log_metric("best_val_loss", float(callback_metrics["val_loss"]))
                if "train_loss" in callback_metrics:
                    mlflow.log_metric("final_train_loss", float(callback_metrics["train_loss"]))

        # Save model artifacts
        import pickle
        import tempfile
        import os

        with tempfile.TemporaryDirectory() as tmpdir:
            dataset_path = os.path.join(tmpdir, "training_dataset.pkl")
            with open(dataset_path, "wb") as f:
                pickle.dump(tft_model.training_dataset, f)
            mlflow.log_artifact(dataset_path, artifact_path="model")

            config = {
                "params": tft_model.get_params(),
                "best_model_path": tft_model.best_model_path,
                "reference_start": tft_model.reference_start,
            }
            config_path = os.path.join(tmpdir, "model_config.pkl")
            with open(config_path, "wb") as f:
                pickle.dump(config, f)
            mlflow.log_artifact(config_path, artifact_path="model")

        print("Model artifacts saved to MLflow")

        # Evaluate per series
        print("\nEvaluating per series...")
        for series_id in series_ids:
            print(f"  Evaluating {series_id}...")

            with mlflow.start_run(run_name=f"{model_name}_{series_id}", nested=True) as nested_run:
                print(f"    Nested Run ID: {nested_run.info.run_id}")
                node_name = series_id.replace("_with_weather", "")
                mlflow.set_tags({
                    "model": model_name,
                    "node": node_name,
                    "model_type": "deep_learning",
                })

                predict_start = time.time()
                y_pred = tft_model.predict(data, series_id=series_id)
                predict_duration = time.time() - predict_start
                mlflow.log_metric("predict_time_seconds", predict_duration)

                test_data_series = full_data[
                    (full_data["time_idx"] >= test_cutoff_idx) &
                    (full_data["series_id"] == series_id)
                ]

                if len(test_data_series) == 0 or len(y_pred) == 0:
                    print(f"    Warning: No test data or predictions for {series_id}")
                    continue

                y_test = test_data_series.set_index("ds")["kWh"]
                common_idx = y_test.index.intersection(y_pred.index)
                if len(common_idx) == 0:
                    print(f"    Warning: No overlapping timestamps for {series_id}")
                    continue

                y_test_aligned = y_test.loc[common_idx]
                y_pred_aligned = y_pred.loc[common_idx]

                metrics = evaluate_forecast(y_test_aligned, y_pred_aligned)
                mlflow.log_metrics({k.lower(): v for k, v in metrics.items()})
                mlflow.log_param("series_id", series_id)
                mlflow.log_metric("test_samples", len(y_test_aligned))

                print(f"    {series_id} Metrics:", metrics)
                results[series_id] = (metrics, y_pred_aligned)

        # Log aggregate metrics
        if results:
            all_mae = [m["MAE"] for m, _ in results.values() if not np.isnan(m["MAE"])]
            all_rmse = [m["RMSE"] for m, _ in results.values() if not np.isnan(m["RMSE"])]
            all_mape = [m["MAPE"] for m, _ in results.values() if not np.isnan(m["MAPE"])]

            if all_mae:
                mlflow.log_metric("aggregate_mae_mean", float(np.mean(all_mae)))
                mlflow.log_metric("aggregate_mae_std", float(np.std(all_mae)))
            if all_rmse:
                mlflow.log_metric("aggregate_rmse_mean", float(np.mean(all_rmse)))
                mlflow.log_metric("aggregate_rmse_std", float(np.std(all_rmse)))
            if all_mape:
                mlflow.log_metric("aggregate_mape_mean", float(np.mean(all_mape)))
                mlflow.log_metric("aggregate_mape_std", float(np.std(all_mape)))

            total_predictions = sum(len(preds) for _, preds in results.values())
            mlflow.log_metric("total_predictions", total_predictions)

        print("\n" + "=" * 80)
        print("TFT Results Summary:")
        print("=" * 80)
        for series_id, (metrics, _) in results.items():
            print(f"{series_id}: MAE={metrics.get('MAE', 0):.2f}, RMSE={metrics.get('RMSE', 0):.2f}, MAPE={metrics.get('MAPE', 0):.2f}%")

        # Run comprehensive evaluation if requested
        if getattr(args, 'comprehensive_eval', False):
            _run_comprehensive_evaluation(
                model=tft_model,
                data=data,
                series_ids=series_ids,
                calibrate_intervals=getattr(args, 'calibrate_intervals', False),
                target_coverage=getattr(args, 'target_coverage', 0.90),
            )

    return results


def _run_comprehensive_evaluation(
    model,
    data: dict,
    series_ids: list,
    calibrate_intervals: bool = False,
    target_coverage: float = 0.90,
) -> None:
    """
    Run comprehensive evaluation and log artifacts to MLflow.

    Args:
        model: Trained TFT model
        data: Data dict from model.prepare_data()
        series_ids: List of series IDs to evaluate
        calibrate_intervals: Whether to apply conformal calibration
        target_coverage: Target coverage for calibration
    """
    from timeseries_forecasting.evaluation import (
        Evaluator,
        EvaluationConfig,
        MLflowEvaluationLogger,
        calibrate_from_validation,
        apply_calibration,
    )
    from timeseries_forecasting.evaluation.adapters import get_adapter

    print("\n" + "=" * 80)
    print("Running Comprehensive Evaluation...")
    print("=" * 80)

    config = EvaluationConfig.default_comprehensive()
    evaluator = Evaluator(config)
    adapter = get_adapter(model.get_name())

    # Collect predictions for each split and series
    all_predictions = []
    val_predictions = []
    test_predictions = []

    for split in config.splits:
        if split == "val" and not adapter.supports_val_predictions():
            continue

        for series_id in series_ids:
            try:
                pred_result = adapter.get_predictions(model, data, split, series_id)
                if len(pred_result) > 0:
                    all_predictions.append(pred_result)
                    if split == "val":
                        val_predictions.append(pred_result)
                    elif split == "test":
                        test_predictions.append(pred_result)
                    print(f"  {split}/{series_id}: {len(pred_result.y_true)} predictions")
            except Exception as e:
                print(f"  Warning: Could not get {split} predictions for {series_id}: {e}")

    # Apply conformal calibration if requested
    calibration_result = None
    if calibrate_intervals and val_predictions:
        print(f"\nApplying conformal calibration (target coverage: {target_coverage:.0%})...")
        calibration_result = calibrate_from_validation(
            val_predictions, target_coverage=target_coverage
        )
        print(f"  Calibration samples: {calibration_result.n_calibration_samples}")
        for interval, cov in calibration_result.val_coverage_before.items():
            cov_after = calibration_result.val_coverage_after.get(interval, cov)
            correction = calibration_result.corrections_by_interval.get(interval, 0)
            print(f"  {interval} interval: {cov:.1%} -> {cov_after:.1%} (correction: {correction:.2f} kWh)")

        # Apply calibration to test predictions
        test_predictions = apply_calibration(test_predictions, calibration_result)
        print("  Calibration applied to test set predictions")

    # Add predictions to evaluator
    for pred in all_predictions:
        if pred.split == "test" and calibrate_intervals:
            continue  # Will add calibrated ones below
        evaluator.add_predictions(pred.split, pred)

    # Add calibrated test predictions
    if calibrate_intervals:
        for pred in test_predictions:
            evaluator.add_predictions("test", pred)

    # Run evaluation
    print("\nComputing metrics...")
    eval_result = evaluator.evaluate(
        model_name=model.get_name(),
        model_params=model.get_params(),
    )

    # Log to MLflow
    print("Logging artifacts to MLflow...")
    logger = MLflowEvaluationLogger()
    logger.log(eval_result)
    logger.log_artifact(eval_result, "evaluation_result.json")
    logger.log_metrics_csv(eval_result, "metrics.csv")

    # Log raw predictions and error analysis
    predictions_to_log = [p for p in all_predictions if p.split != "test"]
    predictions_to_log.extend(test_predictions)
    if predictions_to_log:
        logger.log_predictions(predictions_to_log, "predictions/predictions.parquet")
        logger.log_error_analysis(predictions_to_log, "analysis/error_analysis.json")

    # Log calibration result if applied
    if calibration_result:
        mlflow.log_dict(calibration_result.to_dict(), "conformal_calibration.json")
        mlflow.log_param("calibrate_intervals", True)
        mlflow.log_param("target_coverage", target_coverage)

    # Print summary
    print("\n" + "=" * 60)
    print("Comprehensive Evaluation Summary")
    print("=" * 60)
    print(eval_result.summary())


def run_baseline_training(
    model_type: str,
    args,
    combined_df: pd.DataFrame,
    series_id: str,
    test_size_ratio: float,
    data_source: str,
    data_hash: str,
    **config_kwargs,
) -> Dict[str, Any]:
    """Train baseline model (ARIMA, ETS, or RF)."""
    from timeseries_forecasting.config import RANDOM_STATE, FORECAST_HORIZON, BASELINE_INTERPOLATE_GAPS
    from timeseries_forecasting.utils.data_utils import extract_series_from_combined, interpolate_series_gaps
    from timeseries_forecasting.evaluation.evaluation import evaluate_forecast

    # Create model based on type
    if model_type == "arima":
        from timeseries_forecasting.models.arima_model import ArimaForecaster
        model = ArimaForecaster(
            order=config_kwargs["config_order"],
            seasonal_order=config_kwargs["config_seasonal_order"],
        )
    elif model_type == "ets":
        from timeseries_forecasting.models.ets_model import ETSForecaster
        model = ETSForecaster(
            trend=config_kwargs["config_trend"],
            seasonal=config_kwargs["config_seasonal"],
            seasonal_periods=config_kwargs["config_seasonal_periods"],
        )
    elif model_type == "rf":
        from timeseries_forecasting.models.rf_model import RandomForestForecaster
        model = RandomForestForecaster(
            n_estimators=config_kwargs["config_n_estimators"],
            random_state=RANDOM_STATE,
            lags=config_kwargs["config_lags"],
            rolling_windows=config_kwargs["config_rolling_windows"],
            fair_mode=config_kwargs["config_fair_mode"],
            use_temporal_features=config_kwargs["config_use_temporal"],
            use_calendar_features=config_kwargs["config_use_calendar"],
            use_weather_features=config_kwargs["config_use_weather"],
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    model_name = model.get_name()
    print(f"\n=== {model_name} (from combined dataset) ===")

    # Extract series
    series_data = extract_series_from_combined(combined_df, series_id, test_size_ratio)

    # Interpolate for statistical models
    if BASELINE_INTERPOLATE_GAPS and model_type in ("arima", "ets"):
        series_data = {
            **series_data,
            "train": interpolate_series_gaps(series_data["train"]),
            "test": interpolate_series_gaps(series_data["test"]),
        }
        series_data["train_size"] = len(series_data["train"])
        series_data["test_size"] = len(series_data["test"])

    # Start MLflow run
    with mlflow.start_run(run_name=f"{model_name}_{series_id}") as run:
        print(f"MLflow Run ID: {run.info.run_id}")
        node_name = series_id.replace("_with_weather", "")
        mlflow.set_tags({
            "model": model_name,
            "node": node_name,
            "model_type": "baseline",
        })

        # Prepare data based on model type
        if model_type == "rf":
            data = _prepare_rf_data(model, series_data)
        else:
            data = {
                "train": series_data["train"],
                "test": series_data["test"],
                "train_size": series_data["train_size"],
                "test_size": series_data["test_size"],
                "features_used": ["kWh"],
            }

        # Log parameters
        params = model.get_params()
        params["random_state"] = RANDOM_STATE
        params["test_size_ratio"] = test_size_ratio
        params["data_source"] = data_source
        params["data_hash"] = data_hash
        params["series_id"] = series_id
        params["features_used"] = str(data["features_used"])
        params["val_cutoff_idx"] = series_data["val_cutoff_idx"]
        params["test_cutoff_idx"] = series_data["test_cutoff_idx"]

        train_data_series = data.get("y_train") if "y_train" in data else data.get("train")
        test_data_series = data.get("y_test") if "y_test" in data else data.get("test")
        params["series_start"] = str(train_data_series.index[0])
        params["series_end"] = str(test_data_series.index[-1])
        params["series_freq"] = "H"
        params["forecast_horizon"] = FORECAST_HORIZON
        mlflow.log_params(params)

        mlflow.log_metric("train_size", data["train_size"])
        mlflow.log_metric("test_size", data["test_size"])
        mlflow.log_metric("val_cutoff_idx", series_data["val_cutoff_idx"])
        mlflow.log_metric("test_cutoff_idx", series_data["test_cutoff_idx"])
        mlflow.log_metric("train_mean", float(train_data_series.mean()))
        mlflow.log_metric("train_std", float(train_data_series.std()))

        # Fit model
        fit_start = time.time()
        model.fit(data)
        fit_duration = time.time() - fit_start
        mlflow.log_metric("fit_time_seconds", fit_duration)

        # Predict
        predict_start = time.time()
        y_pred = model.predict(data)
        predict_duration = time.time() - predict_start
        mlflow.log_metric("predict_time_seconds", predict_duration)

        # Evaluate
        y_test = data.get("y_test") if "y_test" in data else data.get("test")
        metrics = evaluate_forecast(y_test, y_pred)
        mlflow.log_metrics({k.lower(): v for k, v in metrics.items()})

        print(f"Metrics: {metrics}")
        print(f"Fit time: {fit_duration:.2f}s, Predict time: {predict_duration:.2f}s")

        # Save predictions if comprehensive-eval is enabled
        if getattr(args, 'comprehensive_eval', False):
            import tempfile
            import os

            # Create predictions DataFrame
            node_name = series_id.replace("_with_weather", "").replace("kWh_per_hour_", "")
            predictions_df = pd.DataFrame({
                "timestamp": y_test.index,
                "y_true": y_test.values,
                "y_pred": y_pred.values if hasattr(y_pred, 'values') else y_pred,
                "node": node_name,
                "model": model_name,
                "split": "test",
            })

            # Save to MLflow
            with tempfile.TemporaryDirectory() as tmpdir:
                pred_path = os.path.join(tmpdir, "predictions.parquet")
                predictions_df.to_parquet(pred_path, index=False)
                mlflow.log_artifact(pred_path, artifact_path="predictions")
                print(f"Predictions saved to MLflow ({len(predictions_df)} rows)")

        return {"metrics": metrics, "predictions": y_pred}


def _prepare_rf_data(model, series_data: dict) -> dict:
    """Prepare data for Random Forest model."""
    import pandas as pd
    from timeseries_forecasting.features import build_rf_train_test

    series_df = series_data["series_df"]
    val_cutoff = series_data["val_cutoff_idx"]
    test_cutoff = series_data["test_cutoff_idx"]

    available_cols = series_df.columns.tolist()
    feature_cols = model.get_feature_columns(available_cols)

    if not feature_cols:
        # Fall back to building features from kWh
        full_series = series_df.set_index("ds")["kWh"]
        X_train, X_test, y_train, y_test = build_rf_train_test(
            full_series,
            lags=model.lags,
            rolling_windows=model.rolling_windows,
            test_size_ratio=0.2,  # dummy, we'll use our own cutoffs
        )
        return {
            "X_train": X_train,
            "X_test": X_test,
            "y_train": y_train,
            "y_test": y_test,
            "train_size": len(y_train),
            "test_size": len(y_test),
            "features_used": X_train.columns.tolist(),
        }

    # Use pre-computed features
    categorical_cols = [c for c in feature_cols if c in ["day_of_week", "day_type", "weather_code"]]
    numeric_cols = [c for c in feature_cols if c not in categorical_cols]

    train_df = series_df[series_df["time_idx"] < val_cutoff].copy()
    test_df = series_df[series_df["time_idx"] >= test_cutoff].copy()

    # One-hot encode categoricals
    if categorical_cols:
        combined = pd.concat([train_df, test_df], ignore_index=False)
        encoded_dfs = []
        for col in categorical_cols:
            if col in combined.columns:
                dummies = pd.get_dummies(combined[col], prefix=col, dtype=float)
                encoded_dfs.append(dummies)

        if encoded_dfs:
            encoded = pd.concat(encoded_dfs, axis=1)
            train_encoded = encoded.iloc[:len(train_df)]
            test_encoded = encoded.iloc[len(train_df):]
            train_encoded.index = train_df.index
            test_encoded.index = test_df.index

            X_train = pd.concat([train_df[numeric_cols], train_encoded], axis=1)
            X_test = pd.concat([test_df[numeric_cols], test_encoded], axis=1)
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

    # Drop rows with NaN
    valid_train = X_train.notna().all(axis=1) & y_train.notna()
    valid_test = X_test.notna().all(axis=1) & y_test.notna()

    X_train = X_train[valid_train]
    y_train = y_train[valid_train]
    X_test = X_test[valid_test]
    y_test = y_test[valid_test]

    X_train.index = train_df.loc[valid_train, "ds"]
    X_test.index = test_df.loc[valid_test, "ds"]
    y_train.index = train_df.loc[valid_train, "ds"]
    y_test.index = test_df.loc[valid_test, "ds"]

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "train_size": len(y_train),
        "test_size": len(y_test),
        "features_used": final_feature_cols,
    }
