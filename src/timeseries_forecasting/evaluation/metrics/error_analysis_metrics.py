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
    Peak Load Metrics.

    Computes MAE, RMSE, and MAPE on high-consumption periods (top X percentile).

    Properties:
    - Production-relevant: Peak periods are critical for grid operations
    - Default: top 10% of load (configurable via percentile kwarg)
    - Higher errors during peaks indicate the model struggles when it matters most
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

        # Compute all error metrics on peak periods
        peak_true = y_true_vals[peak_mask]
        peak_pred = y_pred_vals[peak_mask]
        peak_errors = peak_true - peak_pred
        peak_abs_errors = np.abs(peak_errors)

        peak_mae = float(np.mean(peak_abs_errors))
        peak_rmse = float(np.sqrt(np.mean(peak_errors**2)))

        # MAPE (avoid division by zero)
        nonzero_mask = peak_true != 0
        if nonzero_mask.any():
            peak_mape = float(np.mean(np.abs(peak_errors[nonzero_mask] / peak_true[nonzero_mask])) * 100)
        else:
            peak_mape = float("nan")

        # Overall metrics for comparison
        overall_mae = float(np.mean(np.abs(y_true_vals - y_pred_vals)))

        return MetricResult(
            name=self.name,
            value=peak_mae,
            details={
                "peak_rmse": peak_rmse,
                "peak_mape": peak_mape,
                "threshold": float(threshold),
                "n_peak_samples": int(peak_mask.sum()),
                "peak_mae_ratio": float(peak_mae / overall_mae) if overall_mae > 0 else float("nan"),
            },
        )


@MetricRegistry.register("worst_day_mae", aliases=["worst_day"])
class WorstDayMAEMetric(PointMetric):
    """
    Worst Day Metrics.

    Finds the day with the highest MAE and reports MAE, RMSE, MAPE for that day.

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

        # Get aligned values
        y_true_aligned = y_true.iloc[mask]
        y_pred_aligned = y_pred.iloc[mask]
        errors = y_true_aligned - y_pred_aligned
        abs_errors = np.abs(errors)

        # Create series for grouping
        abs_errors_series = pd.Series(abs_errors.values, index=y_true_aligned.index)
        errors_series = pd.Series(errors.values, index=y_true_aligned.index)
        y_true_series = pd.Series(y_true_aligned.values, index=y_true_aligned.index)

        # Group by date and compute daily metrics
        daily_mae = abs_errors_series.groupby(abs_errors_series.index.date).mean()
        daily_rmse = errors_series.groupby(errors_series.index.date).apply(
            lambda x: np.sqrt(np.mean(x**2))
        )

        if len(daily_mae) == 0:
            return MetricResult(name=self.name, value=float("nan"))

        # Find worst day (by MAE)
        worst_day = daily_mae.idxmax()
        worst_day_mae = float(daily_mae.max())
        worst_day_rmse = float(daily_rmse.loc[worst_day])

        # Compute MAPE for worst day
        worst_day_mask = y_true_series.index.date == worst_day
        worst_day_true = y_true_series[worst_day_mask]
        worst_day_errors = abs_errors_series[worst_day_mask]
        nonzero_mask = worst_day_true != 0
        if nonzero_mask.any():
            worst_day_mape = float(np.mean(worst_day_errors[nonzero_mask] / worst_day_true[nonzero_mask]) * 100)
        else:
            worst_day_mape = float("nan")

        # Best day stats
        best_day = daily_mae.idxmin()
        best_day_mae = float(daily_mae.min())
        median_day_mae = float(daily_mae.median())

        return MetricResult(
            name=self.name,
            value=worst_day_mae,
            details={
                "worst_day": str(worst_day),
                "worst_day_rmse": worst_day_rmse,
                "worst_day_mape": worst_day_mape,
                "best_day": str(best_day),
                "best_day_mae": best_day_mae,
                "median_day_mae": median_day_mae,
                "n_days": int(len(daily_mae)),
                "day_mae_std": float(daily_mae.std()),
            },
        )


@MetricRegistry.register("ramp_error", aliases=["ramp_mae"])
class RampErrorMetric(PointMetric):
    """
    Ramp Error (Load Change Prediction Error).

    Measures how well the model predicts changes in load from one hour to the next.
    Reports MAE, RMSE, and MAPE for ramp predictions.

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
        ramp_errors_raw = ramp_true - ramp_pred
        ramp_errors = np.abs(ramp_errors_raw)
        ramp_mae = float(np.mean(ramp_errors))
        ramp_rmse = float(np.sqrt(np.mean(ramp_errors_raw**2)))

        # MAPE for ramps (avoid division by zero, use absolute ramps)
        nonzero_ramps = np.abs(ramp_true) > 1e-6  # Small threshold for near-zero ramps
        if nonzero_ramps.any():
            ramp_mape = float(np.mean(ramp_errors[nonzero_ramps] / np.abs(ramp_true[nonzero_ramps])) * 100)
        else:
            ramp_mape = float("nan")

        # Also compute ramp bias (systematic over/under-prediction of changes)
        ramp_bias = float(np.mean(ramp_pred - ramp_true))

        # Large ramp detection (top 10% of actual ramps)
        large_ramp_threshold = np.percentile(np.abs(ramp_true), 90)
        large_ramp_mask = np.abs(ramp_true) >= large_ramp_threshold
        if large_ramp_mask.any():
            large_ramp_mae = float(np.mean(ramp_errors[large_ramp_mask]))
            large_ramp_rmse = float(np.sqrt(np.mean(ramp_errors_raw[large_ramp_mask]**2)))
        else:
            large_ramp_mae = float("nan")
            large_ramp_rmse = float("nan")

        return MetricResult(
            name=self.name,
            value=ramp_mae,
            details={
                "ramp_rmse": ramp_rmse,
                "ramp_mape": ramp_mape,
                "ramp_bias": ramp_bias,
                "large_ramp_mae": large_ramp_mae,
                "large_ramp_rmse": large_ramp_rmse,
                "large_ramp_threshold": float(large_ramp_threshold),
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
