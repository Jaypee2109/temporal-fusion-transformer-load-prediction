"""
Point prediction metrics for time series forecasting evaluation.

This module implements standard point prediction metrics:
- MAE: Mean Absolute Error
- RMSE: Root Mean Squared Error
- MAPE: Mean Absolute Percentage Error
- SMAPE: Symmetric Mean Absolute Percentage Error
- MASE: Mean Absolute Scaled Error

All metrics are registered with the MetricRegistry and can be
retrieved by name.
"""

from typing import Optional
import numpy as np
import pandas as pd

from .base import PointMetric, MetricResult
from .registry import MetricRegistry


@MetricRegistry.register("mae", aliases=["mean_absolute_error"])
class MAEMetric(PointMetric):
    """
    Mean Absolute Error.

    MAE = mean(|y_true - y_pred|)

    Properties:
    - Scale-dependent (in the same units as the target)
    - Robust to outliers (compared to RMSE)
    - Easy to interpret
    """

    @property
    def name(self) -> str:
        return "MAE"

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

        value = np.mean(np.abs(y_true.values[mask] - y_pred.values[mask]))
        return MetricResult(name=self.name, value=float(value))


@MetricRegistry.register("rmse", aliases=["root_mean_squared_error"])
class RMSEMetric(PointMetric):
    """
    Root Mean Squared Error.

    RMSE = sqrt(mean((y_true - y_pred)^2))

    Properties:
    - Scale-dependent (in the same units as the target)
    - Penalizes large errors more than small ones
    - More sensitive to outliers than MAE
    """

    @property
    def name(self) -> str:
        return "RMSE"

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

        squared_errors = (y_true.values[mask] - y_pred.values[mask]) ** 2
        value = np.sqrt(np.mean(squared_errors))
        return MetricResult(name=self.name, value=float(value))


@MetricRegistry.register("mape", aliases=["mean_absolute_percentage_error"])
class MAPEMetric(PointMetric):
    """
    Mean Absolute Percentage Error.

    MAPE = mean(|y_true - y_pred| / |y_true|) * 100

    Properties:
    - Scale-independent (percentage)
    - Undefined when y_true = 0 (we skip these values)
    - Asymmetric: over-predictions penalized more than under-predictions
    """

    @property
    def name(self) -> str:
        return "MAPE"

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

        # Exclude zero values to avoid division by zero
        nonzero_mask = y_true_vals != 0
        if not nonzero_mask.any():
            return MetricResult(name=self.name, value=float("nan"))

        percentage_errors = (
            np.abs(y_true_vals[nonzero_mask] - y_pred_vals[nonzero_mask])
            / np.abs(y_true_vals[nonzero_mask])
        )
        value = np.mean(percentage_errors) * 100

        return MetricResult(
            name=self.name,
            value=float(value),
            details={"n_zero_excluded": int((~nonzero_mask).sum())},
        )


@MetricRegistry.register("smape", aliases=["symmetric_mape"])
class SMAPEMetric(PointMetric):
    """
    Symmetric Mean Absolute Percentage Error.

    SMAPE = mean(|y_true - y_pred| / ((|y_true| + |y_pred|) / 2)) * 100

    Properties:
    - Scale-independent (percentage)
    - Bounded between 0% and 200%
    - Symmetric: treats over- and under-predictions equally
    - More stable than MAPE near zero values
    """

    @property
    def name(self) -> str:
        return "SMAPE"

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

        numerator = np.abs(y_true_vals - y_pred_vals)
        denominator = (np.abs(y_true_vals) + np.abs(y_pred_vals)) / 2

        # Avoid division by zero
        valid = denominator > 0
        if not valid.any():
            return MetricResult(name=self.name, value=float("nan"))

        value = np.mean(numerator[valid] / denominator[valid]) * 100
        return MetricResult(name=self.name, value=float(value))


@MetricRegistry.register("mase", aliases=["mean_absolute_scaled_error"])
class MASEMetric(PointMetric):
    """
    Mean Absolute Scaled Error.

    MASE = MAE / MAE_naive

    Where MAE_naive is the MAE of a seasonal naive forecast on the training data.

    Properties:
    - Scale-independent
    - MASE < 1 means model is better than naive
    - MASE > 1 means model is worse than naive
    - Requires training data for scaling

    Args:
        seasonality: Seasonal period for naive forecast (default: 24 for hourly data)
    """

    def __init__(self, seasonality: int = 24):
        self.seasonality = seasonality

    @property
    def name(self) -> str:
        return "MASE"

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

        # Compute MAE
        mae = np.mean(np.abs(y_true.values[mask] - y_pred.values[mask]))

        # Get training data for computing the scale
        y_train = kwargs.get("y_train")

        if y_train is not None and len(y_train) > self.seasonality:
            # Compute scale from seasonal naive forecast on training data
            train_vals = y_train.values
            naive_errors = np.abs(
                train_vals[self.seasonality :] - train_vals[: -self.seasonality]
            )
            scale = np.mean(naive_errors)
        else:
            # Fallback: use simple differencing on test data
            scale = np.mean(np.abs(np.diff(y_true.values[mask])))

        if scale == 0 or np.isnan(scale):
            return MetricResult(name=self.name, value=float("nan"))

        value = mae / scale

        return MetricResult(
            name=self.name,
            value=float(value),
            details={"mae": float(mae), "scale": float(scale)},
        )


@MetricRegistry.register("medae", aliases=["median_absolute_error"])
class MedAEMetric(PointMetric):
    """
    Median Absolute Error.

    MedAE = median(|y_true - y_pred|)

    Properties:
    - Scale-dependent (in the same units as the target)
    - Very robust to outliers
    - Good for skewed error distributions
    """

    @property
    def name(self) -> str:
        return "MedAE"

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

        value = np.median(np.abs(y_true.values[mask] - y_pred.values[mask]))
        return MetricResult(name=self.name, value=float(value))


@MetricRegistry.register("r2", aliases=["r_squared", "coefficient_of_determination"])
class R2Metric(PointMetric):
    """
    Coefficient of Determination (R-squared).

    R2 = 1 - (SS_res / SS_tot)

    Where:
    - SS_res = sum((y_true - y_pred)^2)
    - SS_tot = sum((y_true - mean(y_true))^2)

    Properties:
    - Bounded: Can be negative for very poor predictions
    - R2 = 1: Perfect predictions
    - R2 = 0: Predictions equal to mean of y_true
    - R2 < 0: Predictions worse than mean
    """

    @property
    def name(self) -> str:
        return "R2"

    @property
    def higher_is_better(self) -> bool:
        return True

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

        ss_res = np.sum((y_true_vals - y_pred_vals) ** 2)
        ss_tot = np.sum((y_true_vals - np.mean(y_true_vals)) ** 2)

        if ss_tot == 0:
            # All true values are the same
            return MetricResult(name=self.name, value=float("nan"))

        value = 1 - (ss_res / ss_tot)
        return MetricResult(name=self.name, value=float(value))
