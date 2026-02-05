"""
Standalone evaluation script using the full evaluation pipeline.

Re-evaluates trained models on the test set using the modular evaluation
framework (Evaluator, adapters, metrics).

Supports:
- TFT: Loads model checkpoint and generates new predictions
- Baseline (SARIMA, ETS, RF): Loads saved predictions from MLflow artifacts

Usage:
    # View evaluation summary
    python -m timeseries_forecasting.evaluate --run-id <MLFLOW_RUN_ID>

    # Export to JSON
    python -m timeseries_forecasting.evaluate --run-id abc123 --format json -o report.json

    # Export to CSV
    python -m timeseries_forecasting.evaluate --run-id abc123 --format csv

    # Re-log to MLflow (updates the run with new evaluation)
    python -m timeseries_forecasting.evaluate --run-id abc123 --log-to-mlflow

    # Apply conformal prediction to improve Coverage (without changing MAE/MAPE/RMSE)
    python -m timeseries_forecasting.evaluate --run-id abc123 --calibrate-intervals

    # Custom target coverage (default is 80%)
    python -m timeseries_forecasting.evaluate --run-id abc123 --calibrate-intervals --target-coverage 0.90
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import mlflow
from mlflow.tracking import MlflowClient

from timeseries_forecasting.config import COMBINED_DATA_PATH, TEST_SIZE_RATIO
from timeseries_forecasting.evaluation import (
    Evaluator,
    EvaluationConfig,
    MLflowEvaluationLogger,
    calibrate_from_validation,
    apply_calibration,
)
from timeseries_forecasting.evaluation.adapters import get_adapter
from timeseries_forecasting.models.tft_model import TFTForecaster
from timeseries_forecasting.utils.data_utils import load_combined_dataset

# Baseline model types (no checkpoint, predictions saved during training)
BASELINE_MODELS = {"SARIMA", "ETS_HoltWinters", "RandomForest", "RF", "ETS", "ARIMA"}


def get_model_type_from_run(run_id: str, tracking_uri: Optional[str] = None) -> Tuple[str, dict]:
    """
    Get model type and run info from MLflow run.

    Returns:
        Tuple of (model_type, run_info_dict)
    """
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)

    client = MlflowClient()
    run = client.get_run(run_id)
    tags = run.data.tags or {}

    model_type = tags.get("model", tags.get("mlflow.runName", "Unknown"))
    node = tags.get("node", "unknown")

    return model_type, {"run": run, "node": node, "tags": tags}


def _load_baseline_predictions(run_id: str, tracking_uri: Optional[str] = None) -> pd.DataFrame:
    """
    Load predictions from a baseline model's MLflow artifacts.

    Args:
        run_id: MLflow run ID
        tracking_uri: MLflow tracking URI

    Returns:
        DataFrame with columns: timestamp, y_true, y_pred, node, model, split
    """
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)

    client = MlflowClient()
    run = client.get_run(run_id)

    artifact_uri = run.info.artifact_uri

    # Handle relative paths (from SQLite backend)
    if artifact_uri.startswith("./") or artifact_uri.startswith(".."):
        # Resolve relative to project root
        from timeseries_forecasting.config import PROJECT_ROOT
        artifact_dir = PROJECT_ROOT / artifact_uri
    else:
        # Handle file:// URIs
        from urllib.parse import urlparse, unquote
        u = urlparse(artifact_uri)
        p = unquote(u.path)
        if len(p) >= 3 and p[0] == "/" and p[2] == ":":
            p = p[1:]
        artifact_dir = Path(p)

    # Try parquet first, then CSV
    pred_parquet = artifact_dir / "predictions" / "predictions.parquet"
    pred_csv = artifact_dir / "predictions" / "predictions.csv"

    if pred_parquet.exists():
        df = pd.read_parquet(pred_parquet)
    elif pred_csv.exists():
        df = pd.read_csv(pred_csv)
    else:
        raise FileNotFoundError(
            f"No predictions found for run {run_id}. "
            f"Looked in: {pred_parquet}, {pred_csv}. "
            "Baseline models must be trained with --comprehensive-eval to save predictions."
        )

    # Normalize column names
    if "timestamp" in df.columns and "Date_Time" not in df.columns:
        df["Date_Time"] = pd.to_datetime(df["timestamp"])

    return df


def evaluate_baseline_model(
    run_id: str,
    tracking_uri: Optional[str] = None,
    log_to_mlflow: bool = False,
) -> Tuple[dict, pd.DataFrame]:
    """
    Evaluate a baseline model using saved predictions from MLflow artifacts.

    Args:
        run_id: MLflow run ID
        tracking_uri: MLflow tracking URI
        log_to_mlflow: Whether to log results back to MLflow

    Returns:
        Tuple of (result_dict, predictions_df)
    """
    model_type, run_info = get_model_type_from_run(run_id, tracking_uri)
    node = run_info["node"]

    print(f"Loading baseline model predictions from MLflow run: {run_id}")
    print(f"  Model type: {model_type}")
    print(f"  Node: {node}")

    # Load predictions
    df = _load_baseline_predictions(run_id, tracking_uri)
    print(f"  Loaded {len(df)} predictions")

    # Compute metrics
    y_true = df["y_true"].values
    y_pred = df["y_pred"].values

    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    mape = np.mean(np.abs((y_true - y_pred) / np.clip(np.abs(y_true), 1e-6, None))) * 100
    bias = np.mean(y_pred - y_true)

    print(f"\nTest Set Metrics:")
    print(f"  MAE:  {mae:.2f}")
    print(f"  RMSE: {rmse:.2f}")
    print(f"  MAPE: {mape:.2f}%")
    print(f"  Bias: {bias:.2f}")

    # Build result dict (compatible with TFT evaluation format)
    result_dict = {
        "model_name": model_type,
        "model_params": {"node": node},
        "evaluation_timestamp": datetime.now().isoformat(),
        "test_metrics": {
            "overall_metrics": {
                "MAE": {"value": float(mae)},
                "RMSE": {"value": float(rmse)},
                "MAPE": {"value": float(mape)},
                "Bias": {"value": float(bias)},
                "n_samples": {"value": len(df)},
            },
            "per_series_metrics": [
                {
                    "series_id": node,
                    "overall_metrics": {
                        "MAE": {"value": float(mae)},
                        "RMSE": {"value": float(rmse)},
                        "MAPE": {"value": float(mape)},
                    },
                }
            ],
        },
    }

    # Log to MLflow if requested
    if log_to_mlflow:
        print("\nLogging results to MLflow...")
        with mlflow.start_run(run_id=run_id):
            mlflow.log_metric("eval_MAE", mae)
            mlflow.log_metric("eval_RMSE", rmse)
            mlflow.log_metric("eval_MAPE", mape)
            mlflow.log_metric("eval_Bias", bias)
        print("  Results logged to MLflow")

    return result_dict, df


def evaluate_model(
    run_id: str,
    data_path: Optional[Path] = None,
    series_ids: Optional[List[str]] = None,
    config: Optional[EvaluationConfig] = None,
    tracking_uri: Optional[str] = None,
    log_to_mlflow: bool = False,
    calibrate_intervals: bool = False,
    target_coverage: float = 0.80,
    rolling_step_size: Optional[int] = None,
    deduplicate_for_overall: bool = False,
) -> dict:
    """
    Evaluate a trained model using the full evaluation pipeline.

    Supports both TFT and baseline models (SARIMA, ETS, RF).
    - TFT: Loads model checkpoint and generates new predictions
    - Baseline: Loads saved predictions from MLflow artifacts

    Args:
        run_id: MLflow run ID of the saved model
        data_path: Path to combined dataset (defaults to COMBINED_DATA_PATH)
        series_ids: Series to evaluate (defaults to all)
        config: Evaluation config (defaults to comprehensive - same as main.py)
        tracking_uri: MLflow tracking URI
        log_to_mlflow: Whether to log results back to MLflow
        calibrate_intervals: If True, apply conformal prediction to calibrate
            prediction intervals using validation data. This improves Coverage
            without changing point predictions (MAE, MAPE, RMSE unchanged).
        target_coverage: Target coverage rate for calibration (default: 0.80)
        deduplicate_for_overall: If True, deduplicate predictions by timestamp
            for overall metrics (keeps h+1 prediction per timestamp). This gives
            fairer MAPE by not overweighting timestamps from multiple windows.

    Returns:
        Dictionary with evaluation results
    """
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)

    # Detect model type
    model_type, run_info = get_model_type_from_run(run_id, tracking_uri)

    # Check if this is a baseline model
    if model_type in BASELINE_MODELS:
        print(f"Detected baseline model: {model_type}")
        result_dict, _ = evaluate_baseline_model(
            run_id=run_id,
            tracking_uri=tracking_uri,
            log_to_mlflow=log_to_mlflow,
        )
        return result_dict

    # TFT model - load and evaluate
    print(f"Loading TFT model from MLflow run: {run_id}")
    model = TFTForecaster.load_from_mlflow(run_id, tracking_uri)
    print(f"  Model loaded: {model.get_name()}")
    print(f"  Hidden size: {model.hidden_size}, LR: {model.learning_rate}")

    # Load data
    data_path = data_path or COMBINED_DATA_PATH
    if not data_path.exists():
        print(f"Error: Data file not found at {data_path}")
        sys.exit(1)

    print(f"Loading data from: {data_path}")
    combined_df = load_combined_dataset(data_path)

    # Prepare data with same test_size_ratio as training
    print(f"Preparing data with test_size_ratio={TEST_SIZE_RATIO}")
    data = model.prepare_data(combined_df, TEST_SIZE_RATIO)

    # Get series IDs
    if series_ids is None:
        series_ids = data["data"]["series_id"].unique().tolist()
    print(f"Evaluating series: {series_ids}")

    # Configure evaluation - use comprehensive by default (same as main.py)
    config = config or EvaluationConfig.default_comprehensive()
    evaluator = Evaluator(config)
    adapter = get_adapter(
        model.get_name(),
        rolling_step_size=rolling_step_size,
        deduplicate_for_overall=deduplicate_for_overall,
    )

    # Collect predictions for each split and series (same as main.py)
    print("\nGenerating predictions...")
    all_predictions = []
    val_predictions = []  # Separate list for calibration
    test_predictions = []  # Separate list for test (may be calibrated)

    # First pass: collect all predictions
    for split in config.splits:
        if split == "val" and not adapter.supports_val_predictions():
            continue

        for series_id in series_ids:
            try:
                pred_result = adapter.get_predictions(model, data, split, series_id)
                if len(pred_result.y_true) > 0:
                    all_predictions.append(pred_result)
                    if split == "val":
                        val_predictions.append(pred_result)
                    elif split == "test":
                        test_predictions.append(pred_result)
                    print(f"  {split}/{series_id}: {len(pred_result.y_true)} predictions")
                else:
                    print(f"  {split}/{series_id}: No predictions (skipped)")
            except Exception as e:
                print(f"  {split}/{series_id}: Error - {e}")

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
            # Use calibrated test predictions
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

    # Log to MLflow if requested (same logging as main.py)
    if log_to_mlflow:
        print("\nLogging results to MLflow...")
        with mlflow.start_run(run_id=run_id):
            logger = MLflowEvaluationLogger()
            logger.log(eval_result)
            logger.log_artifact(eval_result, "re_evaluation_result.json")
            logger.log_metrics_csv(eval_result, "re_evaluation_metrics.csv")

            # Log raw predictions and error analysis (same as main.py)
            # Use calibrated test predictions if calibration was applied
            predictions_to_log = [p for p in all_predictions if p.split != "test"]
            predictions_to_log.extend(test_predictions)
            if predictions_to_log:
                logger.log_predictions(predictions_to_log, "re_evaluation_predictions.parquet")
                logger.log_error_analysis(predictions_to_log, "re_evaluation_error_analysis.json")

            # Log calibration result if applied
            if calibration_result:
                mlflow.log_dict(calibration_result.to_dict(), "conformal_calibration.json")
                mlflow.log_param("calibrate_intervals", True)
                mlflow.log_param("target_coverage", target_coverage)

        print("  Results logged to MLflow")

    # Build result dict
    result_dict = eval_result.to_dict()
    if calibration_result:
        result_dict["calibration"] = calibration_result.to_dict()

    return result_dict


def evaluate_model_with_predictions(
    run_id: str,
    data_path: Optional[Path] = None,
    series_ids: Optional[List[str]] = None,
    config: Optional[EvaluationConfig] = None,
    tracking_uri: Optional[str] = None,
    log_to_mlflow: bool = False,
    calibrate_intervals: bool = False,
    target_coverage: float = 0.80,
    rolling_step_size: Optional[int] = None,
    deduplicate_for_overall: bool = False,
) -> tuple:
    """
    Evaluate model and return both results and raw predictions.

    Supports both TFT and baseline models (SARIMA, ETS, RF).
    - TFT: Loads model checkpoint and generates new predictions
    - Baseline: Loads saved predictions from MLflow artifacts

    Args:
        deduplicate_for_overall: If True, deduplicate predictions by timestamp
            for overall metrics (keeps h+1 prediction per timestamp).

    Returns:
        Tuple of (result_dict, predictions_list)
    """
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)

    # Detect model type
    model_type, run_info = get_model_type_from_run(run_id, tracking_uri)

    # Check if this is a baseline model
    if model_type in BASELINE_MODELS:
        print(f"Detected baseline model: {model_type}")
        result_dict, predictions_df = evaluate_baseline_model(
            run_id=run_id,
            tracking_uri=tracking_uri,
            log_to_mlflow=log_to_mlflow,
        )
        # Return predictions_df as a list for compatibility (wrapped in container)
        return result_dict, predictions_df

    # TFT model - load and evaluate
    print(f"Loading TFT model from MLflow run: {run_id}")
    model = TFTForecaster.load_from_mlflow(run_id, tracking_uri)
    print(f"  Model loaded: {model.get_name()}")
    print(f"  Hidden size: {model.hidden_size}, LR: {model.learning_rate}")

    # Load data
    data_path = data_path or COMBINED_DATA_PATH
    if not data_path.exists():
        print(f"Error: Data file not found at {data_path}")
        sys.exit(1)

    print(f"Loading data from: {data_path}")
    combined_df = load_combined_dataset(data_path)

    # Prepare data with same test_size_ratio as training
    print(f"Preparing data with test_size_ratio={TEST_SIZE_RATIO}")
    data = model.prepare_data(combined_df, TEST_SIZE_RATIO)

    # Get series IDs
    if series_ids is None:
        series_ids = data["data"]["series_id"].unique().tolist()
    print(f"Evaluating series: {series_ids}")

    # Configure evaluation
    config = config or EvaluationConfig.default_comprehensive()
    evaluator = Evaluator(config)
    adapter = get_adapter(
        model.get_name(),
        rolling_step_size=rolling_step_size,
        deduplicate_for_overall=deduplicate_for_overall,
    )

    # Collect predictions
    print("\nGenerating predictions...")
    all_predictions = []
    val_predictions = []
    test_predictions = []

    for split in config.splits:
        if split == "val" and not adapter.supports_val_predictions():
            continue

        for series_id in series_ids:
            try:
                pred_result = adapter.get_predictions(model, data, split, series_id)
                if len(pred_result.y_true) > 0:
                    all_predictions.append(pred_result)
                    if split == "val":
                        val_predictions.append(pred_result)
                    elif split == "test":
                        test_predictions.append(pred_result)
                    print(f"  {split}/{series_id}: {len(pred_result.y_true)} predictions")
                else:
                    print(f"  {split}/{series_id}: No predictions (skipped)")
            except Exception as e:
                print(f"  {split}/{series_id}: Error - {e}")

    # Apply conformal calibration if requested
    calibration_result = None
    if calibrate_intervals and val_predictions:
        print(f"\nApplying conformal calibration (target coverage: {target_coverage:.0%})...")
        calibration_result = calibrate_from_validation(
            val_predictions, target_coverage=target_coverage
        )
        test_predictions = apply_calibration(test_predictions, calibration_result)

    # Add predictions to evaluator
    for pred in all_predictions:
        if pred.split == "test" and calibrate_intervals:
            continue
        evaluator.add_predictions(pred.split, pred)

    if calibrate_intervals:
        for pred in test_predictions:
            evaluator.add_predictions("test", pred)

    # Run evaluation
    print("\nComputing metrics...")
    eval_result = evaluator.evaluate(
        model_name=model.get_name(),
        model_params=model.get_params(),
    )

    # Log to MLflow if requested
    if log_to_mlflow:
        print("\nLogging results to MLflow...")
        with mlflow.start_run(run_id=run_id):
            logger = MLflowEvaluationLogger()
            logger.log(eval_result)

    # Build result dict
    result_dict = eval_result.to_dict()
    if calibration_result:
        result_dict["calibration"] = calibration_result.to_dict()

    # Return both result and predictions
    final_predictions = [p for p in all_predictions if p.split != "test"]
    final_predictions.extend(test_predictions)

    return result_dict, final_predictions


def format_summary(result: dict) -> str:
    """Format evaluation result as readable summary (matches main.py output)."""
    lines = []
    lines.append("=" * 70)
    lines.append("Comprehensive Evaluation Summary")
    lines.append("=" * 70)
    lines.append(f"Model: {result.get('model_name', 'Unknown')}")
    lines.append(f"Evaluated: {result.get('evaluation_timestamp', 'Unknown')}")

    # Model params
    params = result.get("model_params", {})
    lines.append("\nModel Parameters:")
    for key in ["hidden_size", "learning_rate", "dropout", "max_epochs", "patience"]:
        if key in params:
            lines.append(f"  {key}: {params[key]}")

    # Split metrics summary (train, val, test)
    lines.append("\n" + "-" * 70)
    lines.append("AGGREGATE METRICS BY SPLIT")
    lines.append("-" * 70)
    lines.append(f"{'Split':<10} {'MAE':>8} {'MAPE':>10} {'RMSE':>8} {'Coverage':>10} {'Bias':>8}")
    lines.append("-" * 70)

    # Extract metrics from the new structure (train_metrics, val_metrics, test_metrics)
    for split_name in ["train", "val", "test"]:
        split_key = f"{split_name}_metrics"
        split_data = result.get(split_key, {})
        if not split_data:
            continue

        # Get overall metrics from the split
        overall = split_data.get("overall_metrics", {})
        if overall:
            mae = _extract_metric_value(overall.get("MAE", {}))
            mape = _extract_metric_value(overall.get("MAPE", {}))
            rmse = _extract_metric_value(overall.get("RMSE", {}))
            coverage = _extract_metric_value(overall.get("Coverage", {}))
            bias = _extract_metric_value(overall.get("Bias", {}))

            lines.append(
                f"{split_name:<10} {mae:>8.2f} {mape:>9.2f}% {rmse:>8.2f} "
                f"{coverage:>9.1f}% {bias:>8.2f}"
            )

    # Per-series breakdown for test split
    test_data = result.get("test_metrics", {})
    per_series_list = test_data.get("per_series_metrics", [])
    if per_series_list:
        lines.append("\n" + "-" * 70)
        lines.append("TEST SET - PER SERIES BREAKDOWN")
        lines.append("-" * 70)
        lines.append(f"{'Series':<25} {'MAE':>8} {'MAPE':>10} {'RMSE':>8} {'Coverage':>10}")
        lines.append("-" * 70)

        for series_data in per_series_list:
            series_id = series_data.get("series_id", "Unknown")
            # Use overall_metrics, not metrics
            metrics = series_data.get("overall_metrics", {})
            mae = _extract_metric_value(metrics.get("MAE", {}))
            mape = _extract_metric_value(metrics.get("MAPE", {}))
            rmse = _extract_metric_value(metrics.get("RMSE", {}))
            cov = _extract_metric_value(metrics.get("Coverage", {}))
            lines.append(
                f"{series_id:<25} {mae:>8.2f} {mape:>9.2f}% {rmse:>8.2f} {cov:>9.1f}%"
            )

    # Horizon breakdown for test split
    horizon_list = test_data.get("horizon_metrics", [])
    if horizon_list:
        lines.append("\n" + "-" * 70)
        lines.append("TEST SET - PER HORIZON BREAKDOWN")
        lines.append("-" * 70)
        lines.append(f"{'Horizon':<15} {'MAE':>8} {'MAPE':>10} {'RMSE':>8}")
        lines.append("-" * 70)

        # Sort by horizon hours
        sorted_horizons = sorted(horizon_list, key=lambda x: x.get("horizon_hours", 0))
        for horizon_data in sorted_horizons:
            hours = horizon_data.get("horizon_hours", 0)
            metrics = horizon_data.get("metrics", {})
            mae = _extract_metric_value(metrics.get("MAE", {}))
            mape = _extract_metric_value(metrics.get("MAPE", {}))
            rmse = _extract_metric_value(metrics.get("RMSE", {}))
            lines.append(f"h+{hours:<12} {mae:>8.2f} {mape:>9.2f}% {rmse:>8.2f}")

    # Temporal breakdown (day type, hour bucket)
    temporal_list = test_data.get("temporal_metrics", [])
    if temporal_list:
        lines.append("\n" + "-" * 70)
        lines.append("TEST SET - TEMPORAL BREAKDOWN")
        lines.append("-" * 70)

        for temporal_data in temporal_list:
            # Use category and dimension fields
            category = temporal_data.get("category", "Unknown")
            dimension = temporal_data.get("dimension", "")
            metrics = temporal_data.get("metrics", {})
            mae = _extract_metric_value(metrics.get("MAE", {}))
            mape = _extract_metric_value(metrics.get("MAPE", {}))
            label = f"{dimension}/{category}" if dimension else category
            lines.append(f"  {label}: MAE={mae:.2f}, MAPE={mape:.2f}%")

    lines.append("\n" + "=" * 70)
    return "\n".join(lines)


def _extract_metric_value(metric_dict: dict) -> float:
    """Extract numeric value from metric dict structure."""
    if isinstance(metric_dict, (int, float)):
        return float(metric_dict)
    if isinstance(metric_dict, dict):
        return float(metric_dict.get("value", 0))
    return 0.0


def export_csv(result: dict, output_path: str):
    """Export metrics to CSV format."""
    import csv

    rows = []
    splits = result.get("splits", {})

    for split_name, split_data in splits.items():
        # Aggregate metrics
        aggregate = split_data.get("aggregate", {})
        if aggregate:
            row = {"split": split_name, "series": "aggregate", "horizon": "all", **aggregate}
            rows.append(row)

        # Per-series metrics
        per_series = split_data.get("per_series", {})
        for series_id, metrics in per_series.items():
            row = {"split": split_name, "series": series_id, "horizon": "all", **metrics}
            rows.append(row)

        # Per-horizon metrics
        per_horizon = split_data.get("per_horizon", {})
        for horizon_name, metrics in per_horizon.items():
            row = {"split": split_name, "series": "all", "horizon": horizon_name, **metrics}
            rows.append(row)

    if rows:
        # Get all unique keys
        all_keys = ["split", "series", "horizon"]
        for row in rows:
            for k in row.keys():
                if k not in all_keys:
                    all_keys.append(k)

        # Write CSV
        with open(output_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=all_keys)
            writer.writeheader()
            writer.writerows(rows)

        print(f"Exported to {output_path}")


def export_comprehensive_report(
    result: dict,
    predictions: list,
    output_dir: Path,
    run_id: str,
) -> None:
    """
    Export comprehensive evaluation report to a directory.

    Creates the following files:
    - evaluation_result.json: Full evaluation metrics
    - evaluation_summary.txt: Human-readable summary
    - predictions.parquet: Raw predictions with errors
    - error_analysis.json: Detailed error statistics
    - metrics_table.csv: Metrics in tabular format

    Args:
        result: Evaluation result dictionary
        predictions: List of PredictionResult objects
        output_dir: Directory to save files
        run_id: MLflow run ID for reference
    """
    import numpy as np
    import pandas as pd

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    print(f"\nExporting comprehensive report to {output_dir}/")

    # 1. Full evaluation result (JSON)
    result_path = output_dir / "evaluation_result.json"
    with open(result_path, "w") as f:
        json.dump(result, f, indent=2, default=str)
    print(f"  - evaluation_result.json")

    # 2. Human-readable summary
    summary_path = output_dir / "evaluation_summary.txt"
    summary = format_summary(result)
    summary_header = f"Evaluation Report\nRun ID: {run_id}\nGenerated: {timestamp}\n\n"
    with open(summary_path, "w") as f:
        f.write(summary_header + summary)
    print(f"  - evaluation_summary.txt")

    # 3. Predictions with errors (Parquet)
    # Handle both DataFrame (baseline) and list of PredictionResult (TFT)
    has_predictions = (
        (isinstance(predictions, pd.DataFrame) and not predictions.empty) or
        (isinstance(predictions, list) and len(predictions) > 0)
    )

    if has_predictions:
        predictions_path = output_dir / "predictions.parquet"

        if isinstance(predictions, pd.DataFrame):
            # Baseline model - predictions is already a DataFrame
            combined_df = predictions.copy()
            if "error" not in combined_df.columns:
                combined_df["error"] = combined_df["y_pred"] - combined_df["y_true"]
                combined_df["abs_error"] = np.abs(combined_df["error"])
                combined_df["pct_error"] = (combined_df["error"] / combined_df["y_true"].replace(0, np.nan)) * 100
        else:
            # TFT model - predictions is a list of PredictionResult objects
            dfs = []
            for pred in predictions:
                df = pred.to_dataframe()
                df["error"] = df["y_pred"] - df["y_true"]
                df["abs_error"] = np.abs(df["error"])
                df["pct_error"] = (df["error"] / df["y_true"].replace(0, np.nan)) * 100
                dfs.append(df)
            combined_df = pd.concat(dfs, ignore_index=False)

        combined_df.to_parquet(predictions_path)
        print(f"  - predictions.parquet ({len(combined_df)} rows)")

        # Also save as CSV for easier viewing
        predictions_csv = output_dir / "predictions.csv"
        combined_df.to_csv(predictions_csv)
        print(f"  - predictions.csv")

    # 4. Error analysis (JSON)
    if has_predictions:
        if isinstance(predictions, pd.DataFrame):
            # Compute error analysis directly from DataFrame for baseline
            error_analysis = _compute_error_analysis_from_df(predictions)
        else:
            error_analysis = _compute_error_analysis(predictions)
        error_path = output_dir / "error_analysis.json"
        with open(error_path, "w") as f:
            json.dump(error_analysis, f, indent=2)
        print(f"  - error_analysis.json")

    # 5. Metrics table (CSV) - flat format for easy analysis
    metrics_path = output_dir / "metrics_table.csv"
    _export_metrics_csv(result, metrics_path)
    print(f"  - metrics_table.csv")

    # 6. Report metadata
    metadata = {
        "run_id": run_id,
        "generated_at": timestamp,
        "model_name": result.get("model_name", "Unknown"),
        "model_params": result.get("model_params", {}),
        "files": [
            "evaluation_result.json",
            "evaluation_summary.txt",
            "predictions.parquet",
            "predictions.csv",
            "error_analysis.json",
            "metrics_table.csv",
        ],
    }
    metadata_path = output_dir / "report_metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"  - report_metadata.json")


def _compute_error_analysis(predictions: list) -> dict:
    """Compute detailed error analysis from predictions."""
    import numpy as np
    import pandas as pd

    analysis = {
        "overall": {},
        "by_series": {},
        "by_split": {},
        "by_hour": {},
        "by_day_of_week": {},
        "error_percentiles": {},
    }

    # Collect all data
    all_errors = []
    all_true = []
    all_pred = []
    all_timestamps = []
    all_series = []
    all_splits = []

    for pred in predictions:
        if len(pred) == 0:
            continue

        errors = pred.y_pred.values - pred.y_true.values
        all_errors.extend(errors)
        all_true.extend(pred.y_true.values)
        all_pred.extend(pred.y_pred.values)

        if hasattr(pred.y_true, 'index') and hasattr(pred.y_true.index, 'hour'):
            all_timestamps.extend(pred.y_true.index.tolist())
        elif hasattr(pred, 'has_datetime_index') and pred.has_datetime_index:
            all_timestamps.extend(pred.y_true.index.tolist())

        if pred.series_id:
            all_series.extend([pred.series_id] * len(pred))
        if pred.split:
            all_splits.extend([pred.split] * len(pred))

    if not all_errors:
        return analysis

    errors = np.array(all_errors)
    abs_errors = np.abs(errors)
    true_vals = np.array(all_true)

    # Overall statistics
    analysis["overall"] = {
        "n_samples": len(errors),
        "bias": float(np.mean(errors)),
        "mae": float(np.mean(abs_errors)),
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "mape": float(np.mean(abs_errors / np.abs(true_vals.clip(min=1e-6))) * 100),
        "error_std": float(np.std(errors)),
        "max_error": float(np.max(abs_errors)),
        "min_error": float(np.min(abs_errors)),
    }

    # Error percentiles
    for p in [50, 75, 90, 95, 99]:
        analysis["error_percentiles"][f"p{p}"] = float(np.percentile(abs_errors, p))

    # By series
    if all_series:
        series_arr = np.array(all_series)
        for series_id in set(all_series):
            mask = series_arr == series_id
            series_errors = abs_errors[mask]
            series_true = true_vals[mask]
            analysis["by_series"][series_id] = {
                "n_samples": int(mask.sum()),
                "mae": float(np.mean(series_errors)),
                "rmse": float(np.sqrt(np.mean(errors[mask]**2))),
                "mape": float(np.mean(series_errors / np.abs(series_true.clip(min=1e-6))) * 100),
            }

    # By split
    if all_splits:
        split_arr = np.array(all_splits)
        for split in set(all_splits):
            mask = split_arr == split
            split_errors = abs_errors[mask]
            analysis["by_split"][split] = {
                "n_samples": int(mask.sum()),
                "mae": float(np.mean(split_errors)),
            }

    # By hour (if timestamps available)
    if all_timestamps:
        try:
            hours = [t.hour if hasattr(t, 'hour') else pd.Timestamp(t).hour for t in all_timestamps]
            hours = np.array(hours)
            for hour in range(24):
                mask = hours == hour
                if mask.any():
                    analysis["by_hour"][str(hour)] = {
                        "mae": float(np.mean(abs_errors[mask])),
                        "n_samples": int(mask.sum()),
                    }
        except Exception:
            pass

    # By day of week
    if all_timestamps:
        try:
            days = [t.dayofweek if hasattr(t, 'dayofweek') else pd.Timestamp(t).dayofweek for t in all_timestamps]
            days = np.array(days)
            day_names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
            for day_idx, day_name in enumerate(day_names):
                mask = days == day_idx
                if mask.any():
                    analysis["by_day_of_week"][day_name] = {
                        "mae": float(np.mean(abs_errors[mask])),
                        "n_samples": int(mask.sum()),
                    }
        except Exception:
            pass

    return analysis


def _compute_error_analysis_from_df(df: pd.DataFrame) -> dict:
    """Compute error analysis from a DataFrame (for baseline models)."""
    import numpy as np

    analysis = {
        "overall": {},
        "by_series": {},
        "by_split": {},
        "by_hour": {},
        "by_day_of_week": {},
        "error_percentiles": {},
    }

    if df.empty:
        return analysis

    y_true = df["y_true"].values
    y_pred = df["y_pred"].values
    errors = y_pred - y_true
    abs_errors = np.abs(errors)

    # Overall statistics
    analysis["overall"] = {
        "n_samples": len(errors),
        "bias": float(np.mean(errors)),
        "mae": float(np.mean(abs_errors)),
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "mape": float(np.mean(abs_errors / np.clip(np.abs(y_true), 1e-6, None)) * 100),
        "error_std": float(np.std(errors)),
        "max_error": float(np.max(abs_errors)),
        "min_error": float(np.min(abs_errors)),
    }

    # Error percentiles
    for p in [50, 75, 90, 95, 99]:
        analysis["error_percentiles"][f"p{p}"] = float(np.percentile(abs_errors, p))

    # By series (node)
    if "node" in df.columns:
        for node in df["node"].unique():
            mask = df["node"] == node
            node_errors = abs_errors[mask]
            node_true = y_true[mask]
            analysis["by_series"][node] = {
                "n_samples": int(mask.sum()),
                "mae": float(np.mean(node_errors)),
                "rmse": float(np.sqrt(np.mean(errors[mask]**2))),
                "mape": float(np.mean(node_errors / np.clip(np.abs(node_true), 1e-6, None)) * 100),
            }

    # By split
    if "split" in df.columns:
        for split in df["split"].unique():
            mask = df["split"] == split
            split_errors = abs_errors[mask]
            analysis["by_split"][split] = {
                "n_samples": int(mask.sum()),
                "mae": float(np.mean(split_errors)),
            }

    # By hour (if timestamp available)
    ts_col = "timestamp" if "timestamp" in df.columns else "Date_Time" if "Date_Time" in df.columns else None
    if ts_col:
        try:
            hours = pd.to_datetime(df[ts_col]).dt.hour
            for hour in range(24):
                mask = hours == hour
                if mask.any():
                    analysis["by_hour"][str(hour)] = {
                        "mae": float(np.mean(abs_errors[mask])),
                        "n_samples": int(mask.sum()),
                    }
        except Exception:
            pass

    # By day of week
    if ts_col:
        try:
            days = pd.to_datetime(df[ts_col]).dt.dayofweek
            day_names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
            for day_idx, day_name in enumerate(day_names):
                mask = days == day_idx
                if mask.any():
                    analysis["by_day_of_week"][day_name] = {
                        "mae": float(np.mean(abs_errors[mask])),
                        "n_samples": int(mask.sum()),
                    }
        except Exception:
            pass

    return analysis


def _export_metrics_csv(result: dict, output_path: Path) -> None:
    """Export metrics to a flat CSV format."""
    import csv

    rows = []

    # Extract metrics from the correct structure
    for split_name in ["train", "val", "test"]:
        split_key = f"{split_name}_metrics"
        split_data = result.get(split_key, {})
        if not split_data:
            continue

        # Overall metrics for the split
        overall = split_data.get("overall_metrics", {})
        if overall:
            row = {
                "split": split_name,
                "series": "all",
                "category": "overall",
            }
            for metric_name, metric_val in overall.items():
                if isinstance(metric_val, dict):
                    row[metric_name] = metric_val.get("value", 0)
                else:
                    row[metric_name] = metric_val
            rows.append(row)

        # Per-series metrics
        per_series = split_data.get("per_series_metrics", [])
        for series_data in per_series:
            series_id = series_data.get("series_id", "Unknown")
            metrics = series_data.get("overall_metrics", {})
            row = {
                "split": split_name,
                "series": series_id,
                "category": "per_series",
            }
            for metric_name, metric_val in metrics.items():
                if isinstance(metric_val, dict):
                    row[metric_name] = metric_val.get("value", 0)
                else:
                    row[metric_name] = metric_val
            rows.append(row)

        # Per-horizon metrics
        per_horizon = split_data.get("horizon_metrics", [])
        for horizon_data in per_horizon:
            hours = horizon_data.get("horizon_hours", 0)
            metrics = horizon_data.get("metrics", {})
            row = {
                "split": split_name,
                "series": "all",
                "category": f"horizon_h{hours}",
            }
            for metric_name, metric_val in metrics.items():
                if isinstance(metric_val, dict):
                    row[metric_name] = metric_val.get("value", 0)
                else:
                    row[metric_name] = metric_val
            rows.append(row)

    if not rows:
        return

    # Get all column names
    all_keys = ["split", "series", "category"]
    for row in rows:
        for k in row.keys():
            if k not in all_keys:
                all_keys.append(k)

    # Write CSV
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=all_keys)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Re-evaluate a saved TFT model using the full evaluation pipeline"
    )
    parser.add_argument("--run-id", required=True, help="MLflow run ID")
    parser.add_argument(
        "--tracking-uri", default=None, help="MLflow tracking URI (optional)"
    )
    parser.add_argument(
        "--data-path", default=None, help="Path to combined dataset (optional)"
    )
    parser.add_argument(
        "--series", nargs="+", default=None, help="Series IDs to evaluate (optional)"
    )
    parser.add_argument(
        "--output", "-o", default=None, help="Output file path (optional)"
    )
    parser.add_argument(
        "--format",
        "-f",
        choices=["json", "csv", "summary"],
        default="summary",
        help="Output format (default: summary)",
    )
    parser.add_argument(
        "--log-to-mlflow",
        action="store_true",
        help="Log results back to MLflow run",
    )
    parser.add_argument(
        "--calibrate-intervals",
        action="store_true",
        help="Apply conformal prediction to calibrate prediction intervals. "
        "Improves Coverage without changing point metrics (MAE, MAPE, RMSE).",
    )
    parser.add_argument(
        "--target-coverage",
        type=float,
        default=0.80,
        help="Target coverage rate for interval calibration (default: 0.80)",
    )
    args = parser.parse_args()

    # Parse data path
    data_path = Path(args.data_path) if args.data_path else None

    # Run evaluation (MLflow logging handled inside if requested)
    result = evaluate_model(
        run_id=args.run_id,
        data_path=data_path,
        series_ids=args.series,
        tracking_uri=args.tracking_uri,
        log_to_mlflow=args.log_to_mlflow,
        calibrate_intervals=args.calibrate_intervals,
        target_coverage=args.target_coverage,
    )

    # Output based on format
    if args.format == "json":
        output = json.dumps(result, indent=2, default=str)
        if args.output:
            with open(args.output, "w") as f:
                f.write(output)
            print(f"\nExported to {args.output}")
        else:
            print(output)

    elif args.format == "csv":
        output_path = args.output or "evaluation_report.csv"
        export_csv(result, output_path)

    else:  # summary
        summary = format_summary(result)
        if args.output:
            with open(args.output, "w") as f:
                f.write(summary)
            print(f"\nExported to {args.output}")
        else:
            print("\n" + summary)


if __name__ == "__main__":
    main()
