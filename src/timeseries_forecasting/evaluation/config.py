"""
Evaluation configuration for time series forecasting.

This module provides configuration classes for controlling
the evaluation process:
- What splits to evaluate (train, val, test)
- Which metrics to compute
- Per-horizon analysis settings
- Per-series analysis settings
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Dict, Any


@dataclass
class HorizonConfig:
    """
    Configuration for per-horizon analysis.

    Attributes:
        horizons: Forecast horizons to evaluate (in hours)
        tolerance: Tolerance for horizon matching (hours)
    """

    horizons: List[int] = field(
        default_factory=lambda: [1, 6, 12, 24, 48, 72]
    )
    tolerance: int = 0  # Exact horizon match for accurate per-horizon metrics

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "horizons": self.horizons,
            "tolerance": self.tolerance,
        }


@dataclass
class TemporalConfig:
    """
    Configuration for temporal analysis (day type, hour of day, etc.).

    Allows analyzing model performance by temporal patterns:
    - Weekend vs weekday
    - Time of day (morning, afternoon, evening, night)
    - Day of week
    - Holiday vs non-holiday (requires holiday_dates list)

    Attributes:
        by_day_type: Analyze weekend vs weekday
        by_hour_of_day: Analyze by hour buckets (morning, afternoon, etc.)
        by_day_of_week: Analyze by individual day of week
        hour_buckets: Hour ranges for time-of-day buckets
        holiday_dates: Optional list of holiday dates (ISO format strings)
    """

    by_day_type: bool = True
    by_hour_of_day: bool = True
    by_day_of_week: bool = False
    hour_buckets: Dict[str, Tuple[int, int]] = field(
        default_factory=lambda: {
            "night": (0, 6),      # 00:00-05:59
            "morning": (6, 12),   # 06:00-11:59
            "afternoon": (12, 18), # 12:00-17:59
            "evening": (18, 24),  # 18:00-23:59
        }
    )
    holiday_dates: Optional[List[str]] = None  # ISO format: ["2024-12-25", ...]

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "by_day_type": self.by_day_type,
            "by_hour_of_day": self.by_hour_of_day,
            "by_day_of_week": self.by_day_of_week,
            "hour_buckets": self.hour_buckets,
            "holiday_dates": self.holiday_dates,
        }


@dataclass
class QuantileConfig:
    """
    Configuration for quantile metrics.

    Attributes:
        quantiles: Quantile levels for evaluation
        intervals: Prediction interval bounds (lower_q, upper_q)
    """

    quantiles: List[float] = field(
        default_factory=lambda: [0.1, 0.25, 0.5, 0.75, 0.9]
    )
    intervals: List[Tuple[float, float]] = field(
        default_factory=lambda: [(0.1, 0.9), (0.25, 0.75)]
    )

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "quantiles": self.quantiles,
            "intervals": self.intervals,
        }


@dataclass
class EvaluationConfig:
    """
    Complete evaluation configuration.

    Controls which metrics are computed, on which splits,
    and with what level of detail (per-horizon, per-series).

    Example:
        config = EvaluationConfig(
            splits=["train", "val", "test"],
            point_metrics=["mae", "rmse", "mape"],
            quantile_metrics=["coverage", "calibration"],
            horizons=HorizonConfig(horizons=[1, 6, 12, 24, 48, 72]),
            per_series=True,
        )

    Attributes:
        splits: Data splits to evaluate ('train', 'val', 'test')
        point_metrics: Point prediction metrics to compute
        quantile_metrics: Quantile metrics (only for models with quantile predictions)
        horizons: Per-horizon analysis configuration (None to disable)
        quantiles: Quantile metric configuration
        per_series: Whether to compute per-series metrics
        aggregate_fn: Aggregation function for per-series metrics ('mean', 'median')
    """

    # Which splits to evaluate
    splits: List[str] = field(default_factory=lambda: ["test"])

    # Point metrics to compute
    point_metrics: List[str] = field(
        default_factory=lambda: ["mae", "rmse", "mape"]
    )

    # Quantile metrics (only for models with quantile predictions)
    quantile_metrics: List[str] = field(
        default_factory=lambda: ["coverage", "calibration"]
    )

    # Horizon analysis config (None to disable)
    horizons: Optional[HorizonConfig] = None

    # Temporal analysis config (None to disable)
    temporal: Optional[TemporalConfig] = None

    # Quantile config
    quantiles: Optional[QuantileConfig] = field(default_factory=QuantileConfig)

    # Per-series analysis
    per_series: bool = True

    # Aggregation function for per-series metrics
    aggregate_fn: str = "mean"

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        result = {
            "splits": self.splits,
            "point_metrics": self.point_metrics,
            "quantile_metrics": self.quantile_metrics,
            "per_series": self.per_series,
            "aggregate_fn": self.aggregate_fn,
        }
        if self.horizons:
            result["horizons"] = self.horizons.to_dict()
        if self.temporal:
            result["temporal"] = self.temporal.to_dict()
        if self.quantiles:
            result["quantiles"] = self.quantiles.to_dict()
        return result

    @classmethod
    def default_comprehensive(cls) -> "EvaluationConfig":
        """
        Full evaluation with all metrics, horizons, and temporal analysis.

        Use this for detailed model analysis and reporting.
        """
        return cls(
            splits=["train", "val", "test"],
            point_metrics=[
                # Standard metrics
                "mae",
                "rmse",
                "mape",
                "smape",
                "mase",
                # Error analysis
                "bias",
                "error_percentiles",
                "max_error",
                # Production metrics
                "peak_load_mae",
                "worst_day_mae",
                "ramp_error",
                "error_autocorr",
            ],
            quantile_metrics=[
                "coverage",
                "calibration",
                "interval_width",
                "pinball",
                "crps",
                "winkler",
            ],
            horizons=HorizonConfig(),
            temporal=TemporalConfig(),
            quantiles=QuantileConfig(),
            per_series=True,
            aggregate_fn="mean",
        )

    @classmethod
    def default_quick(cls) -> "EvaluationConfig":
        """
        Quick evaluation with essential metrics only.

        Use this for rapid iteration and testing.
        """
        return cls(
            splits=["test"],
            point_metrics=["mae", "rmse", "mape"],
            quantile_metrics=["coverage"],
            horizons=None,
            quantiles=QuantileConfig(),
            per_series=False,
            aggregate_fn="mean",
        )

    @classmethod
    def default_production(cls) -> "EvaluationConfig":
        """
        Production evaluation focusing on test performance.

        Includes per-series, per-horizon, and temporal analysis for detailed monitoring.
        Also includes production-critical metrics like peak load accuracy.
        """
        return cls(
            splits=["test"],
            point_metrics=[
                "mae",
                "rmse",
                "mape",
                "bias",
                "error_percentiles",
                "peak_load_mae",
                "worst_day_mae",
            ],
            quantile_metrics=["coverage", "interval_width"],
            horizons=HorizonConfig(horizons=[1, 6, 12, 24, 48, 72]),
            temporal=TemporalConfig(by_day_type=True, by_hour_of_day=True),
            quantiles=QuantileConfig(),
            per_series=True,
            aggregate_fn="mean",
        )

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "EvaluationConfig":
        """Create from dictionary."""
        horizons = None
        if "horizons" in config_dict and config_dict["horizons"]:
            horizons = HorizonConfig(**config_dict["horizons"])

        temporal = None
        if "temporal" in config_dict and config_dict["temporal"]:
            temporal = TemporalConfig(**config_dict["temporal"])

        quantiles = None
        if "quantiles" in config_dict and config_dict["quantiles"]:
            quantiles = QuantileConfig(**config_dict["quantiles"])

        return cls(
            splits=config_dict.get("splits", ["test"]),
            point_metrics=config_dict.get("point_metrics", ["mae", "rmse", "mape"]),
            quantile_metrics=config_dict.get("quantile_metrics", ["coverage"]),
            horizons=horizons,
            temporal=temporal,
            quantiles=quantiles,
            per_series=config_dict.get("per_series", True),
            aggregate_fn=config_dict.get("aggregate_fn", "mean"),
        )
