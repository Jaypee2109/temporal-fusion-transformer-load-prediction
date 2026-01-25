"""
MLflow integration for evaluation results.

This module provides utilities for logging EvaluationResult
to MLflow with proper structure and naming conventions.
"""

from typing import Optional, Dict, Any, List
import json
import tempfile
import os

import numpy as np
import pandas as pd

from .containers import EvaluationResult, PredictionResult


class MLflowEvaluationLogger:
    """
    Handles structured logging of EvaluationResult to MLflow.

    Creates hierarchical metric naming:
    - test/MAE
    - test/horizon_24h/MAE
    - test/series/node1/MAE
    - aggregate/MAE

    Usage:
        logger = MLflowEvaluationLogger()
        logger.log(evaluation_result)
        logger.log_artifact(evaluation_result)

    Attributes:
        experiment_name: Optional experiment name to use
    """

    def __init__(self, experiment_name: Optional[str] = None):
        """
        Initialize the logger.

        Args:
            experiment_name: Optional experiment name. If provided,
                           will set the experiment before logging.
        """
        self.experiment_name = experiment_name

    def log(
        self,
        result: EvaluationResult,
        run_id: Optional[str] = None,
        prefix: str = "",
    ) -> None:
        """
        Log evaluation results to MLflow.

        Args:
            result: EvaluationResult to log
            run_id: Optional existing run ID to log to.
                   If None, logs to the currently active run.
            prefix: Optional prefix for metric names
        """
        import mlflow

        if self.experiment_name:
            mlflow.set_experiment(self.experiment_name)

        # Flatten metrics to dict
        flat_metrics = result.to_flat_dict(prefix=prefix)

        # Filter out NaN values (MLflow doesn't like them)
        flat_metrics = {
            k: v
            for k, v in flat_metrics.items()
            if not (isinstance(v, float) and np.isnan(v))
        }

        if run_id:
            with mlflow.start_run(run_id=run_id):
                self._log_metrics(flat_metrics)
                self._log_config_params(result.config, prefix)
        else:
            # Assume we're already in an active run
            self._log_metrics(flat_metrics)
            self._log_config_params(result.config, prefix)

    def _log_metrics(self, metrics: Dict[str, float]) -> None:
        """Log metrics in batches (MLflow has limits)."""
        import mlflow

        # MLflow limits to 100 metrics per batch
        batch_size = 100
        metric_items = list(metrics.items())

        for i in range(0, len(metric_items), batch_size):
            batch = dict(metric_items[i : i + batch_size])
            mlflow.log_metrics(batch)

    def _log_config_params(
        self, config: Dict[str, Any], prefix: str = ""
    ) -> None:
        """Log evaluation config as params."""
        import mlflow

        # Flatten config for MLflow params
        flat_config = {}
        for key, value in config.items():
            param_name = f"{prefix}eval_{key}" if prefix else f"eval_{key}"
            if isinstance(value, (list, dict)):
                flat_config[param_name] = str(value)[:250]  # MLflow param limit
            else:
                flat_config[param_name] = str(value)

        try:
            mlflow.log_params(flat_config)
        except Exception:
            # Params may already be logged
            pass

    def log_artifact(
        self,
        result: EvaluationResult,
        filename: str = "evaluation_result.json",
    ) -> None:
        """
        Save full result as JSON artifact.

        Args:
            result: EvaluationResult to save
            filename: Name for the artifact file
        """
        import mlflow

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, filename)

            # Convert to JSON-serializable dict
            result_dict = result.to_dict()

            with open(filepath, "w") as f:
                json.dump(result_dict, f, indent=2, default=str)

            mlflow.log_artifact(filepath)

    def log_summary(
        self,
        result: EvaluationResult,
        filename: str = "evaluation_summary.txt",
    ) -> None:
        """
        Save human-readable summary as artifact.

        Args:
            result: EvaluationResult to summarize
            filename: Name for the artifact file
        """
        import mlflow

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, filename)

            with open(filepath, "w") as f:
                f.write(result.summary())

            mlflow.log_artifact(filepath)

    def log_predictions(
        self,
        predictions: List[PredictionResult],
        filename: str = "predictions.parquet",
    ) -> None:
        """
        Save raw predictions as parquet artifact for later analysis.

        Creates a DataFrame with columns:
        - timestamp (index): DateTime of prediction
        - y_true: Actual value
        - y_pred: Point prediction
        - error: y_pred - y_true
        - abs_error: |error|
        - series_id: Series identifier (if multi-series)
        - split: Data split (train/val/test)
        - horizon_idx: Forecast horizon (if available)
        - q0.02, q0.1, ...: Quantile predictions (if available)

        Args:
            predictions: List of PredictionResult objects
            filename: Name for the artifact file
        """
        import mlflow

        if not predictions:
            return

        dfs = []
        for pred in predictions:
            df = pred.to_dataframe()

            # Add error columns
            df["error"] = df["y_pred"] - df["y_true"]
            df["abs_error"] = np.abs(df["error"])

            dfs.append(df)

        combined_df = pd.concat(dfs, ignore_index=False)

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, filename)
            combined_df.to_parquet(filepath)
            mlflow.log_artifact(filepath, artifact_path="predictions")

    def log_error_analysis(
        self,
        predictions: List[PredictionResult],
        filename: str = "error_analysis.json",
    ) -> None:
        """
        Save detailed error analysis as JSON artifact.

        Includes:
        - Error distribution statistics
        - Temporal error patterns
        - Per-series error breakdown

        Args:
            predictions: List of PredictionResult objects
            filename: Name for the artifact file
        """
        import mlflow

        if not predictions:
            return

        analysis = {
            "overall": {},
            "by_series": {},
            "by_hour": {},
            "by_day_of_week": {},
        }

        # Combine all predictions
        all_errors = []
        all_true = []
        all_pred = []
        all_timestamps = []
        all_series = []

        for pred in predictions:
            if len(pred) == 0:
                continue

            errors = pred.y_pred.values - pred.y_true.values
            all_errors.extend(errors)
            all_true.extend(pred.y_true.values)
            all_pred.extend(pred.y_pred.values)

            if pred.has_datetime_index:
                all_timestamps.extend(pred.y_true.index)

            if pred.series_id:
                all_series.extend([pred.series_id] * len(pred))

        if not all_errors:
            return

        errors = np.array(all_errors)
        abs_errors = np.abs(errors)

        # Overall statistics
        analysis["overall"] = {
            "n_samples": len(errors),
            "bias": float(np.mean(errors)),
            "mae": float(np.mean(abs_errors)),
            "rmse": float(np.sqrt(np.mean(errors**2))),
            "error_std": float(np.std(errors)),
            "p50": float(np.percentile(abs_errors, 50)),
            "p90": float(np.percentile(abs_errors, 90)),
            "p95": float(np.percentile(abs_errors, 95)),
            "p99": float(np.percentile(abs_errors, 99)),
            "max_overprediction": float(np.max(errors)),
            "max_underprediction": float(np.max(-errors)),
            "skewness": float(self._skewness(errors)),
        }

        # By hour (if timestamps available)
        if all_timestamps and isinstance(all_timestamps[0], pd.Timestamp):
            hours = [t.hour for t in all_timestamps]
            for hour in range(24):
                hour_mask = np.array([h == hour for h in hours])
                if hour_mask.any():
                    hour_errors = abs_errors[hour_mask]
                    analysis["by_hour"][str(hour)] = {
                        "mae": float(np.mean(hour_errors)),
                        "n_samples": int(hour_mask.sum()),
                    }

        # By day of week
        if all_timestamps and isinstance(all_timestamps[0], pd.Timestamp):
            days = [t.dayofweek for t in all_timestamps]
            day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
            for day in range(7):
                day_mask = np.array([d == day for d in days])
                if day_mask.any():
                    day_errors = abs_errors[day_mask]
                    analysis["by_day_of_week"][day_names[day]] = {
                        "mae": float(np.mean(day_errors)),
                        "n_samples": int(day_mask.sum()),
                    }

        # By series
        if all_series:
            unique_series = list(set(all_series))
            for series_id in unique_series:
                series_mask = np.array([s == series_id for s in all_series])
                if series_mask.any():
                    series_errors = abs_errors[series_mask]
                    analysis["by_series"][series_id] = {
                        "mae": float(np.mean(series_errors)),
                        "bias": float(np.mean(errors[series_mask])),
                        "n_samples": int(series_mask.sum()),
                    }

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, filename)
            with open(filepath, "w") as f:
                json.dump(analysis, f, indent=2)
            mlflow.log_artifact(filepath, artifact_path="analysis")

    def log_metrics_csv(
        self,
        result: EvaluationResult,
        filename: str = "metrics.csv",
    ) -> None:
        """
        Save all metrics as a structured CSV for easy analysis.

        Creates a flat table with one row per split/series combination:
        - model: Model name
        - split: train/val/test
        - series_id: Series identifier (or 'aggregate' for overall)
        - All metric columns (MAE, RMSE, MAPE, bias, coverage, etc.)

        This makes it easy to:
        - Compare models in pandas/Excel
        - Create visualizations
        - Do statistical analysis

        Args:
            result: EvaluationResult to export
            filename: Name for the CSV file
        """
        import mlflow

        rows = []
        model_name = result.model_name

        # Add split-level metrics
        for split_name, split_metrics in [
            ("train", result.train_metrics),
            ("val", result.val_metrics),
            ("test", result.test_metrics),
        ]:
            if split_metrics is None:
                continue

            row = {
                "model": model_name,
                "split": split_name,
                "series_id": "all",
                "n_samples": split_metrics.sample_count,
            }

            # Add all metrics
            for metric_name, metric_val in split_metrics.overall_metrics.items():
                row[metric_name] = metric_val.value

            rows.append(row)

            # Add per-series metrics if available
            if split_metrics.per_series_metrics:
                for series_metrics in split_metrics.per_series_metrics:
                    series_row = {
                        "model": model_name,
                        "split": split_name,
                        "series_id": series_metrics.series_id,
                        "n_samples": None,  # SeriesMetrics doesn't have sample_count
                    }
                    for metric_name, metric_val in series_metrics.overall_metrics.items():
                        series_row[metric_name] = metric_val.value
                    rows.append(series_row)

            # Add per-horizon metrics if available
            if split_metrics.horizon_metrics:
                for horizon_metrics in split_metrics.horizon_metrics:
                    horizon_row = {
                        "model": model_name,
                        "split": split_name,
                        "series_id": f"horizon_{horizon_metrics.horizon_hours}h",
                        "n_samples": horizon_metrics.sample_count,
                    }
                    for metric_name, metric_val in horizon_metrics.metrics.items():
                        horizon_row[metric_name] = metric_val.value
                    rows.append(horizon_row)

            # Add temporal metrics if available
            if split_metrics.temporal_metrics:
                for temporal in split_metrics.temporal_metrics:
                    temporal_row = {
                        "model": model_name,
                        "split": split_name,
                        "series_id": f"{temporal.dimension}_{temporal.category}",
                        "n_samples": temporal.sample_count,
                    }
                    for metric_name, metric_val in temporal.metrics.items():
                        temporal_row[metric_name] = metric_val.value
                    rows.append(temporal_row)

        # Add aggregate metrics
        if result.aggregate_metrics:
            agg_row = {
                "model": model_name,
                "split": "aggregate",
                "series_id": "all",
                "n_samples": None,
            }
            for metric_name, metric_val in result.aggregate_metrics.items():
                agg_row[metric_name] = metric_val.value
            rows.append(agg_row)

        if not rows:
            return

        df = pd.DataFrame(rows)

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, filename)
            df.to_csv(filepath, index=False)
            mlflow.log_artifact(filepath)

    @staticmethod
    def _skewness(x: np.ndarray) -> float:
        """Compute skewness of array."""
        n = len(x)
        if n < 3:
            return float("nan")
        mean = np.mean(x)
        std = np.std(x)
        if std == 0:
            return float("nan")
        return float(np.mean(((x - mean) / std) ** 3))


def log_evaluation_to_mlflow(
    result: EvaluationResult,
    experiment_name: Optional[str] = None,
    run_id: Optional[str] = None,
    log_artifact: bool = True,
) -> None:
    """
    Convenience function to log evaluation results to MLflow.

    Args:
        result: EvaluationResult to log
        experiment_name: Optional experiment name
        run_id: Optional run ID to log to
        log_artifact: Whether to also save the full JSON artifact
    """
    logger = MLflowEvaluationLogger(experiment_name)
    logger.log(result, run_id=run_id)

    if log_artifact:
        logger.log_artifact(result)
