"""
Base classes for evaluation metrics.

This module defines the abstract interfaces for all metrics:
- BaseMetric: Abstract base for all metrics
- PointMetric: Base for point prediction metrics (MAE, RMSE, etc.)
- QuantileMetric: Base for probabilistic metrics (Coverage, Calibration, etc.)
- MetricResult: Standardized result container
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, Dict, Any
import numpy as np
import pandas as pd


@dataclass
class MetricResult:
    """
    Standardized metric result container.

    Attributes:
        name: Metric identifier (e.g., "MAE", "RMSE")
        value: Computed metric value
        details: Optional additional breakdown (e.g., per-quantile values)
    """

    name: str
    value: float
    details: Optional[Dict[str, Any]] = field(default=None)

    def __post_init__(self):
        # Ensure value is a proper float (handles numpy types)
        if self.value is not None:
            try:
                self.value = float(self.value)
            except (TypeError, ValueError):
                self.value = float("nan")

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        result = {"name": self.name, "value": self.value}
        if self.details:
            result["details"] = self.details
        return result


class BaseMetric(ABC):
    """
    Abstract base class for all evaluation metrics.

    Subclasses must implement:
    - name: Property returning the metric identifier
    - compute: Method computing the metric from predictions

    Optional overrides:
    - requires_quantiles: Whether this metric needs quantile predictions
    - higher_is_better: Whether higher values indicate better performance
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique identifier for the metric (e.g., 'MAE', 'RMSE')."""
        pass

    @property
    def requires_quantiles(self) -> bool:
        """Whether this metric requires quantile predictions."""
        return False

    @property
    def higher_is_better(self) -> bool:
        """Whether higher values indicate better performance."""
        return False

    @abstractmethod
    def compute(
        self,
        y_true: pd.Series,
        y_pred: pd.Series,
        quantile_preds: Optional[pd.DataFrame] = None,
        **kwargs,
    ) -> MetricResult:
        """
        Compute the metric.

        Args:
            y_true: Actual values with datetime index
            y_pred: Point predictions (median/mean) with datetime index
            quantile_preds: Optional DataFrame with quantile columns
                           (e.g., 'q0.02', 'q0.1', 'q0.5', ...)
            **kwargs: Additional arguments (e.g., y_train for MASE)

        Returns:
            MetricResult with name, value, and optional details
        """
        pass

    def _align_and_clean(
        self, y_true: pd.Series, y_pred: pd.Series
    ) -> tuple[pd.Series, pd.Series, np.ndarray]:
        """
        Align indices and create mask for valid (non-NaN) values.

        Returns:
            Tuple of (y_true, y_pred, valid_mask)
        """
        # Align on common index
        y_true, y_pred = y_true.align(y_pred, join="inner")

        # Create mask for valid values
        mask = (~y_true.isna()) & (~y_pred.isna())

        return y_true, y_pred, mask.values


class PointMetric(BaseMetric):
    """
    Base class for point prediction metrics.

    Point metrics only require y_true and y_pred (no quantile predictions).
    Examples: MAE, RMSE, MAPE, SMAPE, MASE
    """

    @property
    def requires_quantiles(self) -> bool:
        return False


class QuantileMetric(BaseMetric):
    """
    Base class for quantile/probabilistic metrics.

    Quantile metrics require the full quantile prediction DataFrame
    in addition to point predictions.
    Examples: Coverage, Calibration, IntervalWidth, PinballLoss, CRPS
    """

    @property
    def requires_quantiles(self) -> bool:
        return True

    def _get_quantile_columns(
        self, quantile_preds: pd.DataFrame
    ) -> Dict[float, str]:
        """
        Extract quantile levels and their column names.

        Returns:
            Dict mapping quantile level (float) to column name (str)
            e.g., {0.1: 'q0.1', 0.5: 'q0.5', 0.9: 'q0.9'}
        """
        result = {}
        for col in quantile_preds.columns:
            if col.startswith("q"):
                try:
                    q_level = float(col[1:])
                    result[q_level] = col
                except ValueError:
                    continue
        return result
