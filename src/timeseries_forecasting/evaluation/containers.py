"""
Data containers for evaluation results.

This module defines the data structures used to store and transfer
prediction and evaluation results:
- PredictionResult: Container for model predictions
- EvaluationResult: Complete evaluation result with all metrics
- Supporting structures for hierarchical results
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, Dict, List, Any, Union
import numpy as np
import pandas as pd


@dataclass
class PredictionResult:
    """
    Container for model predictions including point and quantile forecasts.

    This is the primary input to the Evaluator. It contains all the
    information needed to compute metrics for a single split/series.

    Attributes:
        y_true: Actual values with datetime index
        y_pred: Point predictions (median for quantile models)
        quantile_preds: DataFrame with columns like 'q0.02', 'q0.1', etc.
        horizon_idx: Optional array indicating horizon step for each prediction
        series_id: Optional identifier for multi-series data
        split: Which split this prediction is from ('train', 'val', 'test')
    """

    y_true: pd.Series
    y_pred: pd.Series
    quantile_preds: Optional[pd.DataFrame] = None
    horizon_idx: Optional[np.ndarray] = None
    series_id: Optional[str] = None
    split: str = "test"

    def __post_init__(self):
        """Align indices and validate data."""
        # Ensure y_true and y_pred have compatible lengths
        # Note: For non-aggregated predictions, indices may have duplicates
        # In that case, we rely on positional alignment (already done in adapter)
        if len(self.y_true) > 0 and len(self.y_pred) > 0:
            # Skip alignment if indices have duplicates (already aligned positionally)
            if self.y_true.index.has_duplicates or self.y_pred.index.has_duplicates:
                # Just validate lengths match
                if len(self.y_true) != len(self.y_pred):
                    min_len = min(len(self.y_true), len(self.y_pred))
                    self.y_true = self.y_true.iloc[:min_len]
                    self.y_pred = self.y_pred.iloc[:min_len]
                    if self.quantile_preds is not None:
                        self.quantile_preds = self.quantile_preds.iloc[:min_len]
                    if self.horizon_idx is not None and len(self.horizon_idx) > min_len:
                        self.horizon_idx = self.horizon_idx[:min_len]
            else:
                # Original logic for unique indices
                common_idx = self.y_true.index.intersection(self.y_pred.index)
                if len(common_idx) > 0:
                    self.y_true = self.y_true.loc[common_idx]
                    self.y_pred = self.y_pred.loc[common_idx]
                    if self.quantile_preds is not None:
                        q_common = common_idx.intersection(self.quantile_preds.index)
                        self.quantile_preds = self.quantile_preds.loc[q_common]
                    if self.horizon_idx is not None:
                        # Assume horizon_idx aligns with original y_true
                        # This may need adjustment based on actual usage
                        pass

    def __len__(self) -> int:
        """Return number of predictions."""
        return len(self.y_true)

    @property
    def has_quantiles(self) -> bool:
        """Whether quantile predictions are available."""
        return self.quantile_preds is not None and not self.quantile_preds.empty

    @property
    def has_horizon(self) -> bool:
        """Whether horizon information is available."""
        return self.horizon_idx is not None and len(self.horizon_idx) > 0

    def filter_by_horizon(
        self, horizon: int, tolerance: int = 1
    ) -> "PredictionResult":
        """
        Filter predictions to a specific forecast horizon.

        Args:
            horizon: Target horizon (e.g., 24 for 24-hour ahead)
            tolerance: Tolerance for horizon matching (hours)

        Returns:
            New PredictionResult with filtered data
        """
        if not self.has_horizon:
            raise ValueError("horizon_idx required for horizon filtering")

        mask = np.abs(self.horizon_idx - horizon) <= tolerance

        # Filter all arrays
        filtered_y_true = self.y_true.iloc[mask]
        filtered_y_pred = self.y_pred.iloc[mask]

        filtered_quantiles = None
        if self.has_quantiles:
            filtered_quantiles = self.quantile_preds.iloc[mask]

        filtered_horizon = self.horizon_idx[mask]

        return PredictionResult(
            y_true=filtered_y_true,
            y_pred=filtered_y_pred,
            quantile_preds=filtered_quantiles,
            horizon_idx=filtered_horizon,
            series_id=self.series_id,
            split=self.split,
        )

    @property
    def has_datetime_index(self) -> bool:
        """Whether the index is a DatetimeIndex."""
        return isinstance(self.y_true.index, pd.DatetimeIndex)

    def filter_by_day_type(self, is_weekend: bool) -> "PredictionResult":
        """
        Filter predictions by weekend/weekday.

        Args:
            is_weekend: True for weekend (Sat/Sun), False for weekday (Mon-Fri)

        Returns:
            New PredictionResult with filtered data
        """
        if not self.has_datetime_index:
            raise ValueError("DatetimeIndex required for day type filtering")

        # dayofweek: Monday=0, Sunday=6
        if is_weekend:
            mask = self.y_true.index.dayofweek >= 5
        else:
            mask = self.y_true.index.dayofweek < 5

        return self._apply_mask(mask)

    def filter_by_hour_range(
        self, start_hour: int, end_hour: int
    ) -> "PredictionResult":
        """
        Filter predictions by hour of day range.

        Args:
            start_hour: Start hour (inclusive, 0-23)
            end_hour: End hour (exclusive, 1-24)

        Returns:
            New PredictionResult with filtered data
        """
        if not self.has_datetime_index:
            raise ValueError("DatetimeIndex required for hour filtering")

        hours = self.y_true.index.hour
        mask = (hours >= start_hour) & (hours < end_hour)

        return self._apply_mask(mask)

    def filter_by_day_of_week(self, day: int) -> "PredictionResult":
        """
        Filter predictions by day of week.

        Args:
            day: Day of week (0=Monday, 6=Sunday)

        Returns:
            New PredictionResult with filtered data
        """
        if not self.has_datetime_index:
            raise ValueError("DatetimeIndex required for day of week filtering")

        mask = self.y_true.index.dayofweek == day

        return self._apply_mask(mask)

    def filter_by_dates(self, dates: List[str]) -> "PredictionResult":
        """
        Filter predictions to specific dates (e.g., holidays).

        Args:
            dates: List of date strings in ISO format (YYYY-MM-DD)

        Returns:
            New PredictionResult with filtered data
        """
        if not self.has_datetime_index:
            raise ValueError("DatetimeIndex required for date filtering")

        date_set = set(pd.to_datetime(dates).date)
        mask = pd.Series(self.y_true.index.date, index=self.y_true.index).isin(date_set)

        return self._apply_mask(mask.values)

    def _apply_mask(self, mask: np.ndarray) -> "PredictionResult":
        """Apply a boolean mask to filter predictions."""
        filtered_y_true = self.y_true.iloc[mask]
        filtered_y_pred = self.y_pred.iloc[mask]

        filtered_quantiles = None
        if self.has_quantiles:
            filtered_quantiles = self.quantile_preds.iloc[mask]

        filtered_horizon = None
        if self.has_horizon:
            filtered_horizon = self.horizon_idx[mask]

        return PredictionResult(
            y_true=filtered_y_true,
            y_pred=filtered_y_pred,
            quantile_preds=filtered_quantiles,
            horizon_idx=filtered_horizon,
            series_id=self.series_id,
            split=self.split,
        )

    def to_dataframe(self) -> pd.DataFrame:
        """Convert to a DataFrame for analysis."""
        # Use reset_index to avoid issues with duplicate indices from rolling forecasts
        df = pd.DataFrame({
            "ds": self.y_true.index,
            "y_true": self.y_true.values,
            "y_pred": self.y_pred.values,
        })

        if self.has_quantiles and self.quantile_preds is not None:
            # Add quantile columns by position, not by index join
            for col in self.quantile_preds.columns:
                df[col] = self.quantile_preds[col].values

        if self.has_horizon and self.horizon_idx is not None:
            df["horizon_idx"] = self.horizon_idx

        if self.series_id:
            df["series_id"] = self.series_id

        df["split"] = self.split

        return df


@dataclass
class MetricValue:
    """
    Single metric value with optional details.

    Attributes:
        value: The computed metric value
        details: Optional breakdown or additional info
    """

    value: float
    details: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        result = {"value": self.value}
        if self.details:
            result["details"] = self.details
        return result


@dataclass
class HorizonMetrics:
    """
    Metrics for a specific forecast horizon.

    Attributes:
        horizon_hours: The forecast horizon in hours
        metrics: Dict of metric name to MetricValue
        sample_count: Number of samples at this horizon
    """

    horizon_hours: int
    metrics: Dict[str, MetricValue]
    sample_count: int

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "horizon_hours": self.horizon_hours,
            "metrics": {k: v.to_dict() for k, v in self.metrics.items()},
            "sample_count": self.sample_count,
        }


@dataclass
class SeriesMetrics:
    """
    Metrics for a single time series.

    Attributes:
        series_id: Identifier for this series
        overall_metrics: Dict of metric name to MetricValue
        horizon_metrics: Optional list of per-horizon metrics
    """

    series_id: str
    overall_metrics: Dict[str, MetricValue]
    horizon_metrics: Optional[List[HorizonMetrics]] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        result = {
            "series_id": self.series_id,
            "overall_metrics": {
                k: v.to_dict() for k, v in self.overall_metrics.items()
            },
        }
        if self.horizon_metrics:
            result["horizon_metrics"] = [hm.to_dict() for hm in self.horizon_metrics]
        return result


@dataclass
class TemporalMetrics:
    """
    Metrics for a specific temporal category.

    Attributes:
        category: Category name (e.g., 'weekend', 'weekday', 'morning', 'Monday')
        dimension: Dimension type (e.g., 'day_type', 'hour_bucket', 'day_of_week')
        metrics: Dict of metric name to MetricValue
        sample_count: Number of samples in this category
    """

    category: str
    dimension: str
    metrics: Dict[str, MetricValue]
    sample_count: int

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "category": self.category,
            "dimension": self.dimension,
            "metrics": {k: v.to_dict() for k, v in self.metrics.items()},
            "sample_count": self.sample_count,
        }


@dataclass
class SplitMetrics:
    """
    Metrics for a data split (train/val/test).

    Attributes:
        split_name: Name of the split ('train', 'val', 'test')
        overall_metrics: Dict of metric name to MetricValue
        horizon_metrics: Optional list of per-horizon metrics
        temporal_metrics: Optional list of per-temporal-category metrics
        per_series_metrics: Optional list of per-series metrics
        sample_count: Total number of samples in this split
    """

    split_name: str
    overall_metrics: Dict[str, MetricValue]
    horizon_metrics: Optional[List[HorizonMetrics]] = None
    temporal_metrics: Optional[List[TemporalMetrics]] = None
    per_series_metrics: Optional[List[SeriesMetrics]] = None
    sample_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        result = {
            "split_name": self.split_name,
            "overall_metrics": {
                k: v.to_dict() for k, v in self.overall_metrics.items()
            },
            "sample_count": self.sample_count,
        }
        if self.horizon_metrics:
            result["horizon_metrics"] = [hm.to_dict() for hm in self.horizon_metrics]
        if self.temporal_metrics:
            result["temporal_metrics"] = [tm.to_dict() for tm in self.temporal_metrics]
        if self.per_series_metrics:
            result["per_series_metrics"] = [
                sm.to_dict() for sm in self.per_series_metrics
            ]
        return result


@dataclass
class EvaluationResult:
    """
    Complete evaluation result container.

    Hierarchical structure:
    - Model-level metadata
    - Split-level metrics (train, val, test)
      - Overall metrics
      - Per-horizon metrics
      - Per-series metrics
        - Overall
        - Per-horizon

    Attributes:
        model_name: Name of the model being evaluated
        model_params: Model hyperparameters
        evaluation_timestamp: When the evaluation was run
        config: Evaluation configuration used
        train_metrics: Optional training split metrics
        val_metrics: Optional validation split metrics
        test_metrics: Optional test split metrics
        aggregate_metrics: Optional aggregate metrics across all series
    """

    model_name: str
    model_params: Dict[str, Any]
    evaluation_timestamp: datetime = field(default_factory=datetime.now)
    config: Dict[str, Any] = field(default_factory=dict)

    # Split-level results
    train_metrics: Optional[SplitMetrics] = None
    val_metrics: Optional[SplitMetrics] = None
    test_metrics: Optional[SplitMetrics] = None

    # Aggregate across all series (if multi-series)
    aggregate_metrics: Optional[Dict[str, MetricValue]] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        result = {
            "model_name": self.model_name,
            "model_params": self.model_params,
            "evaluation_timestamp": self.evaluation_timestamp.isoformat(),
            "config": self.config,
        }

        if self.train_metrics:
            result["train_metrics"] = self.train_metrics.to_dict()
        if self.val_metrics:
            result["val_metrics"] = self.val_metrics.to_dict()
        if self.test_metrics:
            result["test_metrics"] = self.test_metrics.to_dict()
        if self.aggregate_metrics:
            result["aggregate_metrics"] = {
                k: v.to_dict() for k, v in self.aggregate_metrics.items()
            }

        return result

    def to_flat_dict(self, prefix: str = "") -> Dict[str, float]:
        """
        Flatten to dict for MLflow logging.

        Creates hierarchical metric names like:
        - test/MAE
        - test/horizon_24h/MAE
        - test/series/node1/MAE
        - aggregate/MAE

        Args:
            prefix: Optional prefix for all metric names

        Returns:
            Dict mapping metric names to values
        """
        result = {}

        for split_name, split_metrics in [
            ("train", self.train_metrics),
            ("val", self.val_metrics),
            ("test", self.test_metrics),
        ]:
            if split_metrics is None:
                continue

            # Overall metrics
            for name, mv in split_metrics.overall_metrics.items():
                key = f"{prefix}{split_name}/{name}"
                if not np.isnan(mv.value):
                    result[key] = mv.value

            # Horizon metrics
            if split_metrics.horizon_metrics:
                for hm in split_metrics.horizon_metrics:
                    for name, mv in hm.metrics.items():
                        key = f"{prefix}{split_name}/horizon_{hm.horizon_hours}h/{name}"
                        if not np.isnan(mv.value):
                            result[key] = mv.value

            # Temporal metrics
            if split_metrics.temporal_metrics:
                for tm in split_metrics.temporal_metrics:
                    for name, mv in tm.metrics.items():
                        # e.g., test/day_type/weekend/MAE or test/hour_bucket/morning/MAE
                        key = f"{prefix}{split_name}/{tm.dimension}/{tm.category}/{name}"
                        if not np.isnan(mv.value):
                            result[key] = mv.value

            # Per-series metrics
            if split_metrics.per_series_metrics:
                for sm in split_metrics.per_series_metrics:
                    for name, mv in sm.overall_metrics.items():
                        # Sanitize series_id for metric naming
                        safe_id = sm.series_id.replace("/", "_").replace(" ", "_")
                        key = f"{prefix}{split_name}/series/{safe_id}/{name}"
                        if not np.isnan(mv.value):
                            result[key] = mv.value

        # Aggregate metrics
        if self.aggregate_metrics:
            for name, mv in self.aggregate_metrics.items():
                key = f"{prefix}aggregate/{name}"
                if not np.isnan(mv.value):
                    result[key] = mv.value

        return result

    def get_metric(
        self,
        metric_name: str,
        split: str = "test",
        series_id: Optional[str] = None,
        horizon: Optional[int] = None,
        temporal_category: Optional[str] = None,
    ) -> Optional[float]:
        """
        Get a specific metric value.

        Args:
            metric_name: Name of the metric (e.g., 'MAE')
            split: Which split ('train', 'val', 'test')
            series_id: Optional series ID for per-series metric
            horizon: Optional horizon for per-horizon metric
            temporal_category: Optional temporal category (e.g., 'weekend', 'morning')

        Returns:
            Metric value or None if not found
        """
        split_metrics = getattr(self, f"{split}_metrics", None)
        if split_metrics is None:
            return None

        # Per-horizon + per-series
        if series_id and horizon:
            if split_metrics.per_series_metrics:
                for sm in split_metrics.per_series_metrics:
                    if sm.series_id == series_id and sm.horizon_metrics:
                        for hm in sm.horizon_metrics:
                            if hm.horizon_hours == horizon:
                                if metric_name in hm.metrics:
                                    return hm.metrics[metric_name].value
            return None

        # Per-horizon only
        if horizon:
            if split_metrics.horizon_metrics:
                for hm in split_metrics.horizon_metrics:
                    if hm.horizon_hours == horizon:
                        if metric_name in hm.metrics:
                            return hm.metrics[metric_name].value
            return None

        # Per-series only
        if series_id:
            if split_metrics.per_series_metrics:
                for sm in split_metrics.per_series_metrics:
                    if sm.series_id == series_id:
                        if metric_name in sm.overall_metrics:
                            return sm.overall_metrics[metric_name].value
            return None

        # Temporal category
        if temporal_category:
            if split_metrics.temporal_metrics:
                for tm in split_metrics.temporal_metrics:
                    if tm.category == temporal_category:
                        if metric_name in tm.metrics:
                            return tm.metrics[metric_name].value
            return None

        # Overall
        if metric_name in split_metrics.overall_metrics:
            return split_metrics.overall_metrics[metric_name].value

        return None

    def summary(self, include_temporal: bool = True) -> str:
        """Generate a human-readable summary."""
        lines = [
            f"Evaluation Results for {self.model_name}",
            f"Timestamp: {self.evaluation_timestamp.isoformat()}",
            "",
        ]

        for split_name, split_metrics in [
            ("Train", self.train_metrics),
            ("Validation", self.val_metrics),
            ("Test", self.test_metrics),
        ]:
            if split_metrics is None:
                continue

            lines.append(f"{split_name} Set (n={split_metrics.sample_count}):")
            for name, mv in split_metrics.overall_metrics.items():
                lines.append(f"  {name}: {mv.value:.4f}")

            # Include temporal breakdown if available
            if include_temporal and split_metrics.temporal_metrics:
                lines.append("")
                lines.append(f"  Temporal Breakdown:")
                # Group by dimension
                by_dim: Dict[str, List[TemporalMetrics]] = {}
                for tm in split_metrics.temporal_metrics:
                    if tm.dimension not in by_dim:
                        by_dim[tm.dimension] = []
                    by_dim[tm.dimension].append(tm)

                for dim, tms in by_dim.items():
                    lines.append(f"    {dim}:")
                    for tm in tms:
                        # Show primary metric (first one) for brevity
                        first_metric = list(tm.metrics.items())[0]
                        lines.append(
                            f"      {tm.category}: {first_metric[0]}={first_metric[1].value:.4f} (n={tm.sample_count})"
                        )

            lines.append("")

        if self.aggregate_metrics:
            lines.append("Aggregate (across series):")
            for name, mv in self.aggregate_metrics.items():
                lines.append(f"  {name}: {mv.value:.4f}")

        return "\n".join(lines)
