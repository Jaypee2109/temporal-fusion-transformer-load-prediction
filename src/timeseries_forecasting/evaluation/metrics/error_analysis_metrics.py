"""
Error analysis and production metrics for time series forecasting.

This module implements advanced metrics for understanding error characteristics
and production-relevant performance:
- Bias: Mean error (systematic over/under-prediction)
- ErrorPercentiles: Tail behavior (p50, p90, p95, p99)
- MaxError: Worst over-prediction and under-prediction
- PeakLoadMAE: Accuracy on high-consumption periods
- WorstDayMAE: Performance on hardest day
- RampError: Error in predicting load changes
"""

from typing import Optional, Dict, Any
import numpy as np
import pandas as pd

from .base import PointMetric, MetricResult
from .registry import MetricRegistry


@MetricRegistry.register("bias", aliases=["mean_error"])
class BiasMetric(PointMetric):
    """
    Mean Error (Bias).

    Bias = mean(y_pred - y_true)

    Properties:
    - Positive bias: model systematically over-predicts
    - Negative bias: model systematically under-predicts
    - Bias near 0: model is unbiased on average
    - Does NOT indicate accuracy (can have 0 bias but high variance)
    """

    @property
    def name(self) -> str:
        return "Bias"

    def compute(
        self,
        y_true: pd.Series,
        y_pred: pd.Series,
        quantile_preds: Optional[pd.DataFrame] = None,
        **kwargs,
    ) -> MetricResult:
        y_true, y_pred, mask = self._align_and_clean(y_true, y_pred)

        if not mask.any():
            return MetricResult(name=self.name, value=float("nan"))

        errors = y_pred.values[mask] - y_true.values[mask]
        bias = np.mean(errors)

        return MetricResult(
            name=self.name,
            value=float(bias),
            details={
                "bias_std": float(np.std(errors)),
                "bias_abs_mean": float(np.mean(np.abs(errors))),
            },
        )


@MetricRegistry.register("error_percentiles", aliases=["error_pct"])
class ErrorPercentilesMetric(PointMetric):
    """
    Error Percentiles.

    Computes percentiles of absolute errors to understand tail behavior.

    Properties:
    - p50: Median absolute error (robust center)
    - p90: 90th percentile (most errors below this)
    - p95: 95th percentile (captures tail)
    - p99: 99th percentile (extreme errors)
    """

    @property
    def name(self) -> str:
        return "ErrorP90"  # Main value is p90

    def compute(
        self,
        y_true: pd.Series,
        y_pred: pd.Series,
        quantile_preds: Optional[pd.DataFrame] = None,
        **kwargs,
    ) -> MetricResult:
        y_true, y_pred, mask = self._align_and_clean(y_true, y_pred)

        if not mask.any():
            return MetricResult(name=self.name, value=float("nan"))

        abs_errors = np.abs(y_true.values[mask] - y_pred.values[mask])

        p50 = np.percentile(abs_errors, 50)
        p90 = np.percentile(abs_errors, 90)
        p95 = np.percentile(abs_errors, 95)
        p99 = np.percentile(abs_errors, 99)

        return MetricResult(
            name=self.name,
            value=float(p90),  # Main value is p90
            details={
                "p50": float(p50),
                "p90": float(p90),
                "p95": float(p95),
                "p99": float(p99),
                "iqr": float(np.percentile(abs_errors, 75) - np.percentile(abs_errors, 25)),
            },
        )


@MetricRegistry.register("max_error", aliases=["worst_error"])
class MaxErrorMetric(PointMetric):
    """
    Maximum Error (worst cases).

    Computes:
    - Max overprediction: max(y_pred - y_true) when positive
    - Max underprediction: max(y_true - y_pred) when positive

    Properties:
    - Identifies worst-case scenarios
    - Useful for risk assessment
    - Sensitive to outliers (by design)
    """

    @property
    def name(self) -> str:
        return "MaxAbsError"

    def compute(
        self,
        y_true: pd.Series,
        y_pred: pd.Series,
        quantile_preds: Optional[pd.DataFrame] = None,
        **kwargs,
    ) -> MetricResult:
        y_true, y_pred, mask = self._align_and_clean(y_true, y_pred)

        if not mask.any():
            return MetricResult(name=self.name, value=float("nan"))

        errors = y_pred.values[mask] - y_true.values[mask]

        max_overpred = float(np.max(errors))  # Largest positive error
        max_underpred = float(np.max(-errors))  # Largest negative error (as positive)
        max_abs_error = float(np.max(np.abs(errors)))

        return MetricResult(
            name=self.name,
            value=max_abs_error,
            details={
                "max_overprediction": max_overpred,
                "max_underprediction": max_underpred,
            },
        )


@MetricRegistry.register("peak_load_mae", aliases=["peak_mae"])
class PeakLoadMAEMetric(PointMetric):
    """
    Peak Load MAE.

    MAE computed only on high-consumption periods (top X percentile of actual load).

    Properties:
    - Production-relevant: Peak periods are critical for grid operations
    - Default: top 10% of load (configurable via percentile kwarg)
    - Higher MAE during peaks indicates the model struggles when it matters most
    """

    def __init__(self, percentile: float = 90):
        """
        Args:
            percentile: Threshold percentile for "peak" (default 90 = top 10%)
        """
        self.percentile = percentile

    @property
    def name(self) -> str:
        return "PeakLoadMAE"

    def compute(
        self,
        y_true: pd.Series,
        y_pred: pd.Series,
        quantile_preds: Optional[pd.DataFrame] = None,
        **kwargs,
    ) -> MetricResult:
        y_true, y_pred, mask = self._align_and_clean(y_true, y_pred)

        if not mask.any():
            return MetricResult(name=self.name, value=float("nan"))

        y_true_vals = y_true.values[mask]
        y_pred_vals = y_pred.values[mask]

        # Find threshold for peak load
        threshold = np.percentile(y_true_vals, self.percentile)

        # Filter to peak periods
        peak_mask = y_true_vals >= threshold

        if not peak_mask.any():
            return MetricResult(name=self.name, value=float("nan"))

        peak_mae = np.mean(np.abs(y_true_vals[peak_mask] - y_pred_vals[peak_mask]))
        overall_mae = np.mean(np.abs(y_true_vals - y_pred_vals))

        return MetricResult(
            name=self.name,
            value=float(peak_mae),
            details={
                "threshold": float(threshold),
                "n_peak_samples": int(peak_mask.sum()),
                "peak_mae_ratio": float(peak_mae / overall_mae) if overall_mae > 0 else float("nan"),
            },
        )


@MetricRegistry.register("worst_day_mae", aliases=["worst_day"])
class WorstDayMAEMetric(PointMetric):
    """
    Worst Day MAE.

    Finds the day with the highest MAE and reports it.

    Properties:
    - Identifies failure cases for debugging
    - Useful for post-mortem analysis
    - Helps understand when the model fails
    """

    @property
    def name(self) -> str:
        return "WorstDayMAE"

    def compute(
        self,
        y_true: pd.Series,
        y_pred: pd.Series,
        quantile_preds: Optional[pd.DataFrame] = None,
        **kwargs,
    ) -> MetricResult:
        y_true, y_pred, mask = self._align_and_clean(y_true, y_pred)

        if not mask.any():
            return MetricResult(name=self.name, value=float("nan"))

        # Need datetime index
        if not isinstance(y_true.index, pd.DatetimeIndex):
            return MetricResult(
                name=self.name,
                value=float("nan"),
                details={"error": "DatetimeIndex required"},
            )

        # Compute absolute errors
        abs_errors = pd.Series(
            np.abs(y_true.values[mask] - y_pred.values[mask]),
            index=y_true.index[mask],
        )

        # Group by date and compute daily MAE
        daily_mae = abs_errors.groupby(abs_errors.index.date).mean()

        if len(daily_mae) == 0:
            return MetricResult(name=self.name, value=float("nan"))

        # Find worst day
        worst_day = daily_mae.idxmax()
        worst_day_mae = daily_mae.max()
        best_day = daily_mae.idxmin()
        best_day_mae = daily_mae.min()
        median_day_mae = daily_mae.median()

        return MetricResult(
            name=self.name,
            value=float(worst_day_mae),
            details={
                "worst_day": str(worst_day),
                "best_day": str(best_day),
                "best_day_mae": float(best_day_mae),
                "median_day_mae": float(median_day_mae),
                "n_days": int(len(daily_mae)),
                "day_mae_std": float(daily_mae.std()),
            },
        )


@MetricRegistry.register("ramp_error", aliases=["ramp_mae"])
class RampErrorMetric(PointMetric):
    """
    Ramp Error (Load Change Prediction Error).

    Measures how well the model predicts changes in load from one hour to the next.

    ramp_true = y_true[t] - y_true[t-1]
    ramp_pred = y_pred[t] - y_pred[t-1]
    ramp_error = |ramp_true - ramp_pred|

    Properties:
    - Critical for grid operations (ramping resources)
    - Model might predict level well but miss rapid changes
    - Captures dynamic behavior
    """

    @property
    def name(self) -> str:
        return "RampMAE"

    def compute(
        self,
        y_true: pd.Series,
        y_pred: pd.Series,
        quantile_preds: Optional[pd.DataFrame] = None,
        **kwargs,
    ) -> MetricResult:
        y_true, y_pred, mask = self._align_and_clean(y_true, y_pred)

        if mask.sum() < 2:
            return MetricResult(name=self.name, value=float("nan"))

        y_true_vals = y_true.values[mask]
        y_pred_vals = y_pred.values[mask]

        # Compute ramps (first differences)
        ramp_true = np.diff(y_true_vals)
        ramp_pred = np.diff(y_pred_vals)

        # Ramp error = error in predicting the change
        ramp_errors = np.abs(ramp_true - ramp_pred)
        ramp_mae = np.mean(ramp_errors)

        # Also compute ramp bias (systematic over/under-prediction of changes)
        ramp_bias = np.mean(ramp_pred - ramp_true)

        # Large ramp detection (top 10% of actual ramps)
        large_ramp_threshold = np.percentile(np.abs(ramp_true), 90)
        large_ramp_mask = np.abs(ramp_true) >= large_ramp_threshold
        large_ramp_mae = (
            float(np.mean(ramp_errors[large_ramp_mask]))
            if large_ramp_mask.any()
            else float("nan")
        )

        return MetricResult(
            name=self.name,
            value=float(ramp_mae),
            details={
                "ramp_bias": float(ramp_bias),
                "large_ramp_mae": large_ramp_mae,
                "large_ramp_threshold": float(large_ramp_threshold),
                "ramp_rmse": float(np.sqrt(np.mean(ramp_errors**2))),
            },
        )


@MetricRegistry.register("error_autocorr", aliases=["error_autocorrelation"])
class ErrorAutocorrelationMetric(PointMetric):
    """
    Error Autocorrelation (lag-1).

    Measures if consecutive errors are correlated.

    Properties:
    - High autocorrelation: errors are persistent (model missing a pattern)
    - Low autocorrelation: errors are random (good)
    - Helps diagnose systematic model failures
    """

    @property
    def name(self) -> str:
        return "ErrorAutocorr"

    def compute(
        self,
        y_true: pd.Series,
        y_pred: pd.Series,
        quantile_preds: Optional[pd.DataFrame] = None,
        **kwargs,
    ) -> MetricResult:
        y_true, y_pred, mask = self._align_and_clean(y_true, y_pred)

        if mask.sum() < 3:
            return MetricResult(name=self.name, value=float("nan"))

        # Compute errors
        errors = y_pred.values[mask] - y_true.values[mask]

        # Compute lag-1 autocorrelation
        n = len(errors)
        mean_err = np.mean(errors)
        var_err = np.var(errors)

        if var_err == 0:
            return MetricResult(name=self.name, value=float("nan"))

        autocorr_lag1 = np.sum((errors[:-1] - mean_err) * (errors[1:] - mean_err)) / (
            (n - 1) * var_err
        )

        return MetricResult(
            name=self.name,
            value=float(autocorr_lag1),
            details={
                "interpretation": (
                    "high_persistence" if abs(autocorr_lag1) > 0.5 else "random_errors"
                ),
            },
        )
