"""
Metrics module for time series forecasting evaluation.

This module provides a registry-based metric system for computing
point prediction metrics (MAE, RMSE, MAPE, etc.) and quantile metrics
(Coverage, Calibration, etc.).

Usage:
    from timeseries_forecasting.evaluation.metrics import MetricRegistry

    # Get a single metric
    mae = MetricRegistry.get("mae")
    result = mae.compute(y_true, y_pred)

    # Get multiple metrics
    metrics = MetricRegistry.get_multiple(["mae", "rmse", "mape"])

    # List available metrics
    print(MetricRegistry.list_available())
"""

from .base import BaseMetric, PointMetric, QuantileMetric, MetricResult
from .registry import MetricRegistry

# Import metrics to trigger registration
from . import point_metrics
from . import quantile_metrics
from . import error_analysis_metrics

__all__ = [
    "BaseMetric",
    "PointMetric",
    "QuantileMetric",
    "MetricResult",
    "MetricRegistry",
]
