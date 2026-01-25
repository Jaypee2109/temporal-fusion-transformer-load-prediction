"""
Quantile/probabilistic metrics for time series forecasting evaluation.

This module implements metrics for evaluating probabilistic forecasts:
- Coverage: Prediction interval coverage rate
- Calibration: Quantile calibration error
- IntervalWidth: Mean prediction interval width
- PinballLoss: Proper scoring rule for quantiles
- CRPS: Continuous Ranked Probability Score

All metrics are registered with the MetricRegistry and can be
retrieved by name.
"""

from typing import Optional, List, Tuple
import numpy as np
import pandas as pd

from .base import QuantileMetric, MetricResult
from .registry import MetricRegistry


@MetricRegistry.register("coverage", aliases=["interval_coverage"])
class CoverageMetric(QuantileMetric):
    """
    Prediction Interval Coverage.

    Computes the percentage of actual values falling within prediction intervals.
    For well-calibrated intervals, coverage should match the nominal level.

    Example: A 90% prediction interval (q0.05 to q0.95) should contain
    approximately 90% of actual values.

    Args:
        intervals: List of (lower_q, upper_q) tuples defining intervals.
                   Default: [(0.1, 0.9), (0.25, 0.75)] for 80% and 50% intervals
    """

    def __init__(self, intervals: Optional[List[Tuple[float, float]]] = None):
        self.intervals = intervals or [
            (0.1, 0.9),  # 80% interval
            (0.25, 0.75),  # 50% interval
        ]

    @property
    def name(self) -> str:
        return "Coverage"

    @property
    def higher_is_better(self) -> bool:
        # Higher coverage is generally better (up to the nominal level)
        # For an 80% interval, coverage close to 80% is ideal
        return True

    def compute(
        self,
        y_true: pd.Series,
        y_pred: pd.Series,
        quantile_preds: Optional[pd.DataFrame] = None,
        **kwargs,
    ) -> MetricResult:
        if quantile_preds is None or quantile_preds.empty:
            return MetricResult(name=self.name, value=float("nan"))

        # Align indices
        common_idx = y_true.index.intersection(quantile_preds.index)
        if len(common_idx) == 0:
            return MetricResult(name=self.name, value=float("nan"))

        y_true = y_true.loc[common_idx]
        quantile_preds = quantile_preds.loc[common_idx]

        q_cols = self._get_quantile_columns(quantile_preds)
        details = {}
        coverage_errors = []

        for lower_q, upper_q in self.intervals:
            lower_col = q_cols.get(lower_q)
            upper_col = q_cols.get(upper_q)

            if lower_col is None or upper_col is None:
                continue

            lower = quantile_preds[lower_col].values
            upper = quantile_preds[upper_col].values
            actual = y_true.values

            # Mask for valid values
            valid = ~(np.isnan(lower) | np.isnan(upper) | np.isnan(actual))
            if not valid.any():
                continue

            in_interval = (actual[valid] >= lower[valid]) & (
                actual[valid] <= upper[valid]
            )
            coverage = np.mean(in_interval) * 100

            nominal = (upper_q - lower_q) * 100
            interval_name = f"{int(nominal)}%"
            details[f"coverage_{interval_name}"] = float(coverage)
            details[f"nominal_{interval_name}"] = float(nominal)
            details[f"error_{interval_name}"] = float(abs(coverage - nominal))
            coverage_errors.append(abs(coverage - nominal))

        if not coverage_errors:
            return MetricResult(name=self.name, value=float("nan"))

        # Return mean actual coverage (more intuitive than error)
        # For an 80% interval, we expect ~80% coverage
        actual_coverages = [
            details[f"coverage_{int((upper_q - lower_q) * 100)}%"]
            for lower_q, upper_q in self.intervals
            if f"coverage_{int((upper_q - lower_q) * 100)}%" in details
        ]
        mean_coverage = np.mean(actual_coverages) if actual_coverages else float("nan")

        # Also include error for reference
        details["mean_coverage_error"] = float(np.mean(coverage_errors))

        return MetricResult(
            name=self.name,
            value=float(mean_coverage),
            details=details,
        )


@MetricRegistry.register("calibration", aliases=["quantile_calibration"])
class CalibrationMetric(QuantileMetric):
    """
    Quantile Calibration Error.

    For a well-calibrated model, the fraction of observations below
    quantile q should be approximately q.

    Example: For q=0.1, approximately 10% of actual values should be
    below the 10th percentile prediction.

    Args:
        quantiles: List of quantile levels to evaluate.
                   Default: [0.1, 0.25, 0.5, 0.75, 0.9]
    """

    def __init__(self, quantiles: Optional[List[float]] = None):
        self.quantiles = quantiles or [0.1, 0.25, 0.5, 0.75, 0.9]

    @property
    def name(self) -> str:
        return "Calibration"

    def compute(
        self,
        y_true: pd.Series,
        y_pred: pd.Series,
        quantile_preds: Optional[pd.DataFrame] = None,
        **kwargs,
    ) -> MetricResult:
        if quantile_preds is None or quantile_preds.empty:
            return MetricResult(name=self.name, value=float("nan"))

        # Align indices
        common_idx = y_true.index.intersection(quantile_preds.index)
        if len(common_idx) == 0:
            return MetricResult(name=self.name, value=float("nan"))

        y_true = y_true.loc[common_idx]
        quantile_preds = quantile_preds.loc[common_idx]

        q_cols = self._get_quantile_columns(quantile_preds)
        details = {}
        calibration_errors = []

        for q in self.quantiles:
            q_col = q_cols.get(q)
            if q_col is None:
                continue

            predicted_quantile = quantile_preds[q_col].values
            actual = y_true.values

            # Mask for valid values
            valid = ~(np.isnan(predicted_quantile) | np.isnan(actual))
            if not valid.any():
                continue

            # Fraction of actuals below the predicted quantile
            actual_below = np.mean(actual[valid] <= predicted_quantile[valid])

            calibration_error = abs(actual_below - q)
            details[f"q{q}_expected"] = float(q)
            details[f"q{q}_actual"] = float(actual_below)
            details[f"q{q}_error"] = float(calibration_error)
            calibration_errors.append(calibration_error)

        if not calibration_errors:
            return MetricResult(name=self.name, value=float("nan"))

        # Mean calibration error across all quantiles
        mean_error = np.mean(calibration_errors)

        return MetricResult(
            name=self.name,
            value=float(mean_error),
            details=details,
        )


@MetricRegistry.register("interval_width", aliases=["prediction_interval_width"])
class IntervalWidthMetric(QuantileMetric):
    """
    Mean Prediction Interval Width.

    Measures the average width of prediction intervals.
    Narrower intervals are better, assuming coverage is maintained.

    Args:
        intervals: List of (lower_q, upper_q) tuples defining intervals.
                   Default: [(0.1, 0.9), (0.25, 0.75)]
    """

    def __init__(self, intervals: Optional[List[Tuple[float, float]]] = None):
        self.intervals = intervals or [
            (0.1, 0.9),  # 80% interval
            (0.25, 0.75),  # 50% interval
        ]

    @property
    def name(self) -> str:
        return "IntervalWidth"

    def compute(
        self,
        y_true: pd.Series,
        y_pred: pd.Series,
        quantile_preds: Optional[pd.DataFrame] = None,
        **kwargs,
    ) -> MetricResult:
        if quantile_preds is None or quantile_preds.empty:
            return MetricResult(name=self.name, value=float("nan"))

        q_cols = self._get_quantile_columns(quantile_preds)
        details = {}
        widths = []

        for lower_q, upper_q in self.intervals:
            lower_col = q_cols.get(lower_q)
            upper_col = q_cols.get(upper_q)

            if lower_col is None or upper_col is None:
                continue

            lower = quantile_preds[lower_col].values
            upper = quantile_preds[upper_col].values

            # Mask for valid values
            valid = ~(np.isnan(lower) | np.isnan(upper))
            if not valid.any():
                continue

            width = np.mean(upper[valid] - lower[valid])
            nominal = (upper_q - lower_q) * 100
            interval_name = f"{int(nominal)}%"
            details[f"width_{interval_name}"] = float(width)
            widths.append(width)

        if not widths:
            return MetricResult(name=self.name, value=float("nan"))

        # Average width across all intervals
        avg_width = np.mean(widths)

        return MetricResult(
            name=self.name,
            value=float(avg_width),
            details=details,
        )


@MetricRegistry.register("pinball", aliases=["quantile_loss", "pinball_loss"])
class PinballLossMetric(QuantileMetric):
    """
    Pinball Loss (Quantile Loss).

    The proper scoring rule for quantile forecasts:
    L(q, y, y_hat) = (y - y_hat) * q     if y >= y_hat
                   = (y_hat - y) * (1-q)  if y < y_hat

    Lower is better. A well-calibrated forecast minimizes pinball loss.

    Args:
        quantiles: List of quantile levels to evaluate.
                   Default: [0.1, 0.25, 0.5, 0.75, 0.9]
    """

    def __init__(self, quantiles: Optional[List[float]] = None):
        self.quantiles = quantiles or [0.1, 0.25, 0.5, 0.75, 0.9]

    @property
    def name(self) -> str:
        return "PinballLoss"

    def compute(
        self,
        y_true: pd.Series,
        y_pred: pd.Series,
        quantile_preds: Optional[pd.DataFrame] = None,
        **kwargs,
    ) -> MetricResult:
        if quantile_preds is None or quantile_preds.empty:
            return MetricResult(name=self.name, value=float("nan"))

        # Align indices
        common_idx = y_true.index.intersection(quantile_preds.index)
        if len(common_idx) == 0:
            return MetricResult(name=self.name, value=float("nan"))

        y_true = y_true.loc[common_idx]
        quantile_preds = quantile_preds.loc[common_idx]

        q_cols = self._get_quantile_columns(quantile_preds)
        details = {}
        losses = []

        for q in self.quantiles:
            q_col = q_cols.get(q)
            if q_col is None:
                continue

            pred = quantile_preds[q_col].values
            true = y_true.values

            # Mask for valid values
            valid = ~(np.isnan(pred) | np.isnan(true))
            if not valid.any():
                continue

            error = true[valid] - pred[valid]
            # Pinball loss formula
            loss = np.where(error >= 0, q * error, (q - 1) * error)
            mean_loss = np.mean(loss)

            details[f"pinball_q{q}"] = float(mean_loss)
            losses.append(mean_loss)

        if not losses:
            return MetricResult(name=self.name, value=float("nan"))

        # Average pinball loss across all quantiles
        avg_loss = np.mean(losses)

        return MetricResult(
            name=self.name,
            value=float(avg_loss),
            details=details,
        )


@MetricRegistry.register("crps", aliases=["continuous_ranked_probability_score"])
class CRPSMetric(QuantileMetric):
    """
    Continuous Ranked Probability Score (approximated from quantiles).

    CRPS is a proper scoring rule that measures both calibration and sharpness.
    It integrates the squared difference between the predicted CDF and the
    empirical CDF (step function at the observed value).

    CRPS = integral over x of (F(x) - 1{x >= y})^2 dx

    Lower is better. CRPS is in the same units as the target variable.
    """

    @property
    def name(self) -> str:
        return "CRPS"

    def compute(
        self,
        y_true: pd.Series,
        y_pred: pd.Series,
        quantile_preds: Optional[pd.DataFrame] = None,
        **kwargs,
    ) -> MetricResult:
        if quantile_preds is None or quantile_preds.empty:
            return MetricResult(name=self.name, value=float("nan"))

        # Align indices
        common_idx = y_true.index.intersection(quantile_preds.index)
        if len(common_idx) == 0:
            return MetricResult(name=self.name, value=float("nan"))

        y_true = y_true.loc[common_idx]
        quantile_preds = quantile_preds.loc[common_idx]

        # Extract quantile columns and levels
        q_cols = self._get_quantile_columns(quantile_preds)
        if len(q_cols) < 2:
            return MetricResult(name=self.name, value=float("nan"))

        quantile_levels = sorted(q_cols.keys())
        col_order = [q_cols[q] for q in quantile_levels]

        # Approximate CRPS using trapezoidal integration
        crps_values = []

        for i, (idx, row) in enumerate(quantile_preds.iterrows()):
            true_val = y_true.loc[idx]
            if np.isnan(true_val):
                continue

            # Get predicted quantile values in order
            pred_values = row[col_order].values.astype(float)
            if np.any(np.isnan(pred_values)):
                continue

            # Compute CRPS via trapezoidal integration
            crps = 0.0
            for j in range(len(quantile_levels) - 1):
                x0, x1 = pred_values[j], pred_values[j + 1]
                f0, f1 = quantile_levels[j], quantile_levels[j + 1]

                if x1 > x0:
                    # Indicator function value in this interval
                    if true_val <= x0:
                        ind = 1.0
                    elif true_val >= x1:
                        ind = 0.0
                    else:
                        # Linear interpolation of indicator
                        ind = (x1 - true_val) / (x1 - x0)

                    # Trapezoidal approximation of integral
                    # integral of (F(x) - I)^2 from x0 to x1
                    crps += 0.5 * (x1 - x0) * ((f0 - ind) ** 2 + (f1 - ind) ** 2)

            crps_values.append(crps)

        if not crps_values:
            return MetricResult(name=self.name, value=float("nan"))

        mean_crps = np.mean(crps_values)

        return MetricResult(
            name=self.name,
            value=float(mean_crps),
            details={"n_samples": len(crps_values)},
        )


@MetricRegistry.register("winkler", aliases=["winkler_score"])
class WinklerScoreMetric(QuantileMetric):
    """
    Winkler Score for prediction intervals.

    Combines interval width and coverage into a single score:
    - If observation is within interval: score = width
    - If observation is below lower: score = width + 2/alpha * (lower - y)
    - If observation is above upper: score = width + 2/alpha * (y - upper)

    Where alpha = 1 - (upper_q - lower_q) is the miscoverage rate.

    Lower is better.

    Args:
        interval: (lower_q, upper_q) tuple for the interval to evaluate.
                  Default: (0.1, 0.9) for 80% interval
    """

    def __init__(self, interval: Tuple[float, float] = (0.1, 0.9)):
        self.interval = interval

    @property
    def name(self) -> str:
        return "WinklerScore"

    def compute(
        self,
        y_true: pd.Series,
        y_pred: pd.Series,
        quantile_preds: Optional[pd.DataFrame] = None,
        **kwargs,
    ) -> MetricResult:
        if quantile_preds is None or quantile_preds.empty:
            return MetricResult(name=self.name, value=float("nan"))

        lower_q, upper_q = self.interval
        alpha = 1 - (upper_q - lower_q)

        q_cols = self._get_quantile_columns(quantile_preds)
        lower_col = q_cols.get(lower_q)
        upper_col = q_cols.get(upper_q)

        if lower_col is None or upper_col is None:
            return MetricResult(name=self.name, value=float("nan"))

        # Align indices
        common_idx = y_true.index.intersection(quantile_preds.index)
        if len(common_idx) == 0:
            return MetricResult(name=self.name, value=float("nan"))

        y_true = y_true.loc[common_idx]
        lower = quantile_preds.loc[common_idx, lower_col].values
        upper = quantile_preds.loc[common_idx, upper_col].values
        actual = y_true.values

        # Mask for valid values
        valid = ~(np.isnan(lower) | np.isnan(upper) | np.isnan(actual))
        if not valid.any():
            return MetricResult(name=self.name, value=float("nan"))

        lower = lower[valid]
        upper = upper[valid]
        actual = actual[valid]

        # Compute Winkler score for each observation
        width = upper - lower
        scores = width.copy()

        # Penalty for observations below lower bound
        below = actual < lower
        scores[below] += (2 / alpha) * (lower[below] - actual[below])

        # Penalty for observations above upper bound
        above = actual > upper
        scores[above] += (2 / alpha) * (actual[above] - upper[above])

        mean_score = np.mean(scores)

        return MetricResult(
            name=self.name,
            value=float(mean_score),
            details={
                "mean_width": float(np.mean(width)),
                "n_below": int(np.sum(below)),
                "n_above": int(np.sum(above)),
                "n_within": int(np.sum(~below & ~above)),
            },
        )
