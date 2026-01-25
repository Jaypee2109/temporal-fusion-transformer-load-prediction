"""
Core evaluation engine for time series forecasting.

This module provides the Evaluator class that computes metrics
according to configuration, supporting multi-split, per-horizon,
and per-series evaluation.
"""

from typing import Dict, List, Optional, Any, Union
import numpy as np
import pandas as pd

from .config import EvaluationConfig, TemporalConfig
from .containers import (
    PredictionResult,
    EvaluationResult,
    SplitMetrics,
    HorizonMetrics,
    SeriesMetrics,
    TemporalMetrics,
    MetricValue,
)
from .metrics import MetricRegistry
from .metrics.base import BaseMetric


class Evaluator:
    """
    Core evaluation engine that computes metrics according to configuration.

    Separates computation from logging - returns structured EvaluationResult
    that can be logged to MLflow, saved to JSON, or processed further.

    Usage:
        evaluator = Evaluator(config)

        # Add predictions for different splits
        evaluator.add_predictions("test", prediction_result)
        evaluator.add_predictions("val", val_prediction_result)

        # Compute all metrics
        result = evaluator.evaluate(model_name="TFT", model_params={...})

        # Log to MLflow
        mlflow_logger.log(result)

    Attributes:
        config: EvaluationConfig controlling the evaluation
        predictions: Dict mapping split names to lists of PredictionResults
    """

    def __init__(self, config: Optional[EvaluationConfig] = None):
        """
        Initialize the Evaluator.

        Args:
            config: Evaluation configuration. Uses default if not provided.
        """
        self.config = config or EvaluationConfig()
        self.predictions: Dict[str, List[PredictionResult]] = {
            "train": [],
            "val": [],
            "test": [],
        }

        # Initialize metrics from registry
        self._point_metrics = MetricRegistry.get_multiple(self.config.point_metrics)
        self._quantile_metrics = (
            MetricRegistry.get_multiple(self.config.quantile_metrics)
            if self.config.quantile_metrics
            else []
        )

    def add_predictions(
        self,
        split: str,
        predictions: Union[PredictionResult, List[PredictionResult]],
    ) -> None:
        """
        Add predictions for a split.

        Args:
            split: Split name ('train', 'val', 'test')
            predictions: Single PredictionResult or list of them (for multi-series)
        """
        if split not in self.predictions:
            raise ValueError(f"Invalid split: {split}. Must be train, val, or test")

        if isinstance(predictions, PredictionResult):
            predictions = [predictions]

        self.predictions[split].extend(predictions)

    def clear(self) -> None:
        """Clear all stored predictions."""
        for split in self.predictions:
            self.predictions[split] = []

    def evaluate(
        self,
        model_name: str,
        model_params: Dict[str, Any],
    ) -> EvaluationResult:
        """
        Run full evaluation and return structured results.

        Args:
            model_name: Name of the model being evaluated
            model_params: Model hyperparameters

        Returns:
            EvaluationResult with all computed metrics
        """
        result = EvaluationResult(
            model_name=model_name,
            model_params=model_params,
            config=self.config.to_dict(),
        )

        # Evaluate each configured split
        for split in self.config.splits:
            preds = self.predictions.get(split, [])
            if not preds:
                continue

            split_metrics = self._evaluate_split(split, preds)

            if split == "train":
                result.train_metrics = split_metrics
            elif split == "val":
                result.val_metrics = split_metrics
            elif split == "test":
                result.test_metrics = split_metrics

        # Compute aggregate metrics across all series (for test split)
        if result.test_metrics and result.test_metrics.per_series_metrics:
            result.aggregate_metrics = self._compute_aggregates(
                result.test_metrics.per_series_metrics
            )

        return result

    def _evaluate_split(
        self,
        split: str,
        predictions: List[PredictionResult],
    ) -> SplitMetrics:
        """Evaluate a single split."""
        # Combine all predictions for overall metrics
        combined = self._combine_predictions(predictions)

        # Overall metrics
        overall_metrics = self._compute_metrics(combined)

        # Per-horizon metrics
        horizon_metrics = None
        if self.config.horizons and combined.has_horizon:
            horizon_metrics = self._compute_horizon_metrics(combined)

        # Temporal metrics
        temporal_metrics = None
        if self.config.temporal and combined.has_datetime_index:
            temporal_metrics = self._compute_temporal_metrics(combined)

        # Per-series metrics
        per_series_metrics = None
        if self.config.per_series and len(predictions) > 1:
            per_series_metrics = [
                self._compute_series_metrics(pred)
                for pred in predictions
                if pred.series_id is not None
            ]

        return SplitMetrics(
            split_name=split,
            overall_metrics=overall_metrics,
            horizon_metrics=horizon_metrics,
            temporal_metrics=temporal_metrics,
            per_series_metrics=per_series_metrics if per_series_metrics else None,
            sample_count=len(combined),
        )

    def _compute_metrics(
        self,
        pred: PredictionResult,
        extra_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, MetricValue]:
        """Compute all applicable metrics for a prediction."""
        result = {}
        kwargs = extra_kwargs or {}

        # Point metrics
        for metric in self._point_metrics:
            try:
                metric_result = metric.compute(
                    pred.y_true,
                    pred.y_pred,
                    pred.quantile_preds,
                    **kwargs,
                )
                result[metric_result.name] = MetricValue(
                    value=metric_result.value,
                    details=metric_result.details,
                )
            except Exception as e:
                result[metric.name] = MetricValue(value=float("nan"))

        # Quantile metrics (only if quantile predictions available)
        if pred.has_quantiles:
            for metric in self._quantile_metrics:
                try:
                    metric_result = metric.compute(
                        pred.y_true,
                        pred.y_pred,
                        pred.quantile_preds,
                        **kwargs,
                    )
                    result[metric_result.name] = MetricValue(
                        value=metric_result.value,
                        details=metric_result.details,
                    )
                except Exception as e:
                    result[metric.name] = MetricValue(value=float("nan"))

        return result

    def _compute_horizon_metrics(
        self,
        pred: PredictionResult,
    ) -> List[HorizonMetrics]:
        """Compute metrics for each forecast horizon."""
        horizons = self.config.horizons.horizons
        tolerance = self.config.horizons.tolerance

        result = []
        for horizon in horizons:
            try:
                filtered = pred.filter_by_horizon(horizon, tolerance)
                if len(filtered) == 0:
                    continue

                metrics = self._compute_metrics(filtered)
                result.append(
                    HorizonMetrics(
                        horizon_hours=horizon,
                        metrics=metrics,
                        sample_count=len(filtered),
                    )
                )
            except Exception:
                continue

        return result

    def _compute_temporal_metrics(
        self,
        pred: PredictionResult,
    ) -> List[TemporalMetrics]:
        """Compute metrics for each temporal category."""
        if not self.config.temporal:
            return []

        result = []
        temporal_cfg = self.config.temporal

        # Day type (weekend vs weekday)
        if temporal_cfg.by_day_type:
            for is_weekend, label in [(True, "weekend"), (False, "weekday")]:
                try:
                    filtered = pred.filter_by_day_type(is_weekend)
                    if len(filtered) == 0:
                        continue

                    metrics = self._compute_metrics(filtered)
                    result.append(
                        TemporalMetrics(
                            category=label,
                            dimension="day_type",
                            metrics=metrics,
                            sample_count=len(filtered),
                        )
                    )
                except Exception:
                    continue

        # Hour buckets (morning, afternoon, evening, night)
        if temporal_cfg.by_hour_of_day:
            for bucket_name, (start_hour, end_hour) in temporal_cfg.hour_buckets.items():
                try:
                    filtered = pred.filter_by_hour_range(start_hour, end_hour)
                    if len(filtered) == 0:
                        continue

                    metrics = self._compute_metrics(filtered)
                    result.append(
                        TemporalMetrics(
                            category=bucket_name,
                            dimension="hour_bucket",
                            metrics=metrics,
                            sample_count=len(filtered),
                        )
                    )
                except Exception:
                    continue

        # Day of week (Monday=0, Sunday=6)
        if temporal_cfg.by_day_of_week:
            day_names = [
                "Monday",
                "Tuesday",
                "Wednesday",
                "Thursday",
                "Friday",
                "Saturday",
                "Sunday",
            ]
            for day_num, day_name in enumerate(day_names):
                try:
                    filtered = pred.filter_by_day_of_week(day_num)
                    if len(filtered) == 0:
                        continue

                    metrics = self._compute_metrics(filtered)
                    result.append(
                        TemporalMetrics(
                            category=day_name,
                            dimension="day_of_week",
                            metrics=metrics,
                            sample_count=len(filtered),
                        )
                    )
                except Exception:
                    continue

        # Holiday vs non-holiday (if holiday dates provided)
        if temporal_cfg.holiday_dates:
            try:
                holiday_filtered = pred.filter_by_dates(temporal_cfg.holiday_dates)
                if len(holiday_filtered) > 0:
                    metrics = self._compute_metrics(holiday_filtered)
                    result.append(
                        TemporalMetrics(
                            category="holiday",
                            dimension="holiday",
                            metrics=metrics,
                            sample_count=len(holiday_filtered),
                        )
                    )
            except Exception:
                pass

            # Non-holiday: exclude holiday dates
            try:
                # Get all dates that are NOT in the holiday list
                date_set = set(pd.to_datetime(temporal_cfg.holiday_dates).date)
                non_holiday_mask = ~pd.Series(
                    pred.y_true.index.date, index=pred.y_true.index
                ).isin(date_set)
                non_holiday_filtered = pred._apply_mask(non_holiday_mask.values)

                if len(non_holiday_filtered) > 0:
                    metrics = self._compute_metrics(non_holiday_filtered)
                    result.append(
                        TemporalMetrics(
                            category="non_holiday",
                            dimension="holiday",
                            metrics=metrics,
                            sample_count=len(non_holiday_filtered),
                        )
                    )
            except Exception:
                pass

        return result

    def _compute_series_metrics(
        self,
        pred: PredictionResult,
    ) -> SeriesMetrics:
        """Compute metrics for a single series."""
        overall_metrics = self._compute_metrics(pred)

        horizon_metrics = None
        if self.config.horizons and pred.has_horizon:
            horizon_metrics = self._compute_horizon_metrics(pred)

        return SeriesMetrics(
            series_id=pred.series_id or "unknown",
            overall_metrics=overall_metrics,
            horizon_metrics=horizon_metrics if horizon_metrics else None,
        )

    def _combine_predictions(
        self,
        predictions: List[PredictionResult],
    ) -> PredictionResult:
        """Combine multiple PredictionResults into one."""
        if len(predictions) == 1:
            return predictions[0]

        # Combine y_true and y_pred
        y_trues = pd.concat([p.y_true for p in predictions])
        y_preds = pd.concat([p.y_pred for p in predictions])

        # Combine quantile predictions if all have them
        quantile_preds = None
        if all(p.has_quantiles for p in predictions):
            quantile_preds = pd.concat([p.quantile_preds for p in predictions])

        # Combine horizon indices if all have them
        horizon_idx = None
        if all(p.has_horizon for p in predictions):
            horizon_idx = np.concatenate([p.horizon_idx for p in predictions])

        return PredictionResult(
            y_true=y_trues,
            y_pred=y_preds,
            quantile_preds=quantile_preds,
            horizon_idx=horizon_idx,
            split=predictions[0].split,
        )

    def _compute_aggregates(
        self,
        series_metrics: List[SeriesMetrics],
    ) -> Dict[str, MetricValue]:
        """Aggregate metrics across all series."""
        if not series_metrics:
            return {}

        # Collect all metric names
        metric_names = set()
        for sm in series_metrics:
            metric_names.update(sm.overall_metrics.keys())

        result = {}
        for name in metric_names:
            values = [
                sm.overall_metrics[name].value
                for sm in series_metrics
                if name in sm.overall_metrics
                and not np.isnan(sm.overall_metrics[name].value)
            ]

            if not values:
                continue

            if self.config.aggregate_fn == "mean":
                agg_value = np.mean(values)
            elif self.config.aggregate_fn == "median":
                agg_value = np.median(values)
            else:
                agg_value = np.mean(values)

            result[name] = MetricValue(
                value=float(agg_value),
                details={
                    "n_series": len(values),
                    "std": float(np.std(values)),
                    "min": float(np.min(values)),
                    "max": float(np.max(values)),
                },
            )

        return result


def evaluate_predictions(
    y_true: pd.Series,
    y_pred: pd.Series,
    quantile_preds: Optional[pd.DataFrame] = None,
    config: Optional[EvaluationConfig] = None,
) -> Dict[str, float]:
    """
    Convenience function for quick evaluation.

    This provides a simple interface similar to the legacy evaluate_forecast()
    function but uses the new metric system.

    Args:
        y_true: Actual values
        y_pred: Point predictions
        quantile_preds: Optional quantile predictions
        config: Evaluation config (uses default_quick if not provided)

    Returns:
        Dict mapping metric names to values
    """
    config = config or EvaluationConfig.default_quick()
    evaluator = Evaluator(config)

    pred_result = PredictionResult(
        y_true=y_true,
        y_pred=y_pred,
        quantile_preds=quantile_preds,
        split="test",
    )

    evaluator.add_predictions("test", pred_result)
    result = evaluator.evaluate(model_name="unknown", model_params={})

    # Flatten to simple dict
    if result.test_metrics:
        return {
            name: mv.value
            for name, mv in result.test_metrics.overall_metrics.items()
        }
    return {}
