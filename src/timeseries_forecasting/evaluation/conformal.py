"""
Conformal Prediction for interval calibration.

This module provides post-hoc calibration of prediction intervals using
conformal prediction. It adjusts quantile predictions to achieve the
target coverage rate without changing point predictions.

The key idea:
1. Compute conformity scores on validation data (how far actuals fall outside intervals)
2. Find the correction factor that would achieve target coverage
3. Apply this correction to widen/narrow test intervals

This is a "split conformal" approach that uses a held-out calibration set.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from .containers import PredictionResult


@dataclass
class CalibrationResult:
    """
    Result of conformal calibration.

    Attributes:
        correction_factor: Multiplicative factor to apply to interval half-widths
        corrections_by_interval: Per-interval correction factors
        val_coverage_before: Validation coverage before calibration
        val_coverage_after: Estimated validation coverage after calibration
        n_calibration_samples: Number of samples used for calibration
    """

    correction_factor: float
    corrections_by_interval: Dict[str, float]
    val_coverage_before: Dict[str, float]
    val_coverage_after: Dict[str, float]
    n_calibration_samples: int

    def to_dict(self) -> Dict:
        return {
            "correction_factor": self.correction_factor,
            "corrections_by_interval": self.corrections_by_interval,
            "val_coverage_before": self.val_coverage_before,
            "val_coverage_after": self.val_coverage_after,
            "n_calibration_samples": self.n_calibration_samples,
        }


def compute_conformity_scores(
    y_true: np.ndarray,
    q_lower: np.ndarray,
    q_upper: np.ndarray,
) -> np.ndarray:
    """
    Compute conformity scores for each observation.

    The conformity score measures how far an observation falls outside
    the prediction interval. For observations inside the interval, the
    score is negative (or zero at the boundary).

    Score = max(q_lower - y_true, y_true - q_upper)

    Args:
        y_true: Actual values
        q_lower: Lower quantile predictions
        q_upper: Upper quantile predictions

    Returns:
        Array of conformity scores (positive = outside interval)
    """
    return np.maximum(q_lower - y_true, y_true - q_upper)


def calibrate_from_validation(
    val_predictions: List[PredictionResult],
    target_coverage: float = 0.80,
    intervals: Optional[List[Tuple[float, float]]] = None,
) -> CalibrationResult:
    """
    Compute calibration correction from validation predictions.

    Uses split conformal prediction to find the correction factor that
    achieves the target coverage rate on the calibration set.

    Args:
        val_predictions: List of PredictionResult from validation set
        target_coverage: Target coverage rate (e.g., 0.80 for 80%)
        intervals: List of (lower_q, upper_q) tuples. Default: [(0.1, 0.9)]

    Returns:
        CalibrationResult with correction factors
    """
    intervals = intervals or [(0.1, 0.9)]

    # Collect all validation predictions
    all_y_true = []
    all_quantiles = []

    for pred in val_predictions:
        if pred.quantile_preds is None or pred.quantile_preds.empty:
            continue

        all_y_true.append(pred.y_true.values)
        all_quantiles.append(pred.quantile_preds)

    if not all_y_true:
        # No quantile predictions available, return no-op calibration
        return CalibrationResult(
            correction_factor=1.0,
            corrections_by_interval={},
            val_coverage_before={},
            val_coverage_after={},
            n_calibration_samples=0,
        )

    y_true = np.concatenate(all_y_true)
    quantile_df = pd.concat(all_quantiles, ignore_index=True)

    # Get quantile column mapping
    q_cols = _get_quantile_columns(quantile_df)

    corrections_by_interval = {}
    val_coverage_before = {}
    val_coverage_after = {}
    all_corrections = []

    for lower_q, upper_q in intervals:
        lower_col = q_cols.get(lower_q)
        upper_col = q_cols.get(upper_q)

        if lower_col is None or upper_col is None:
            continue

        q_lower = quantile_df[lower_col].values
        q_upper = quantile_df[upper_col].values

        # Remove NaN values
        valid = ~(np.isnan(y_true) | np.isnan(q_lower) | np.isnan(q_upper))
        y_valid = y_true[valid]
        q_lower_valid = q_lower[valid]
        q_upper_valid = q_upper[valid]

        if len(y_valid) == 0:
            continue

        # Current coverage
        in_interval = (y_valid >= q_lower_valid) & (y_valid <= q_upper_valid)
        current_coverage = np.mean(in_interval)

        interval_name = f"{int((upper_q - lower_q) * 100)}%"
        val_coverage_before[interval_name] = float(current_coverage)

        # Compute conformity scores
        scores = compute_conformity_scores(y_valid, q_lower_valid, q_upper_valid)

        # Find the correction that achieves target coverage
        # We need the (1 - target_coverage) quantile of conformity scores
        # to be <= 0 after correction
        alpha = 1 - target_coverage
        n = len(scores)

        # Conformal quantile (with finite sample correction)
        q_level = np.ceil((n + 1) * (1 - alpha)) / n
        q_level = min(q_level, 1.0)

        # The correction is the quantile of conformity scores
        correction = np.quantile(scores, q_level)

        # If correction is negative, intervals are already too wide
        correction = max(correction, 0.0)

        corrections_by_interval[interval_name] = float(correction)
        all_corrections.append(correction)

        # Estimate coverage after correction
        half_width = (q_upper_valid - q_lower_valid) / 2
        # New bounds after adding correction
        new_in_interval = (
            (y_valid >= q_lower_valid - correction)
            & (y_valid <= q_upper_valid + correction)
        )
        val_coverage_after[interval_name] = float(np.mean(new_in_interval))

    # Overall correction factor (average or max depending on use case)
    overall_correction = np.mean(all_corrections) if all_corrections else 0.0

    return CalibrationResult(
        correction_factor=float(overall_correction),
        corrections_by_interval=corrections_by_interval,
        val_coverage_before=val_coverage_before,
        val_coverage_after=val_coverage_after,
        n_calibration_samples=len(y_true),
    )


def apply_calibration(
    predictions: List[PredictionResult],
    calibration: CalibrationResult,
    intervals: Optional[List[Tuple[float, float]]] = None,
) -> List[PredictionResult]:
    """
    Apply calibration correction to prediction intervals.

    Widens the prediction intervals by adding the correction factor
    to the upper bound and subtracting from the lower bound.

    IMPORTANT: This does NOT modify point predictions (y_pred).
    Only quantile_preds are adjusted.

    Args:
        predictions: List of PredictionResult to calibrate
        calibration: CalibrationResult from calibrate_from_validation
        intervals: List of (lower_q, upper_q) tuples to calibrate

    Returns:
        List of PredictionResult with calibrated quantile_preds
    """
    intervals = intervals or [(0.1, 0.9)]

    calibrated_predictions = []

    for pred in predictions:
        if pred.quantile_preds is None or pred.quantile_preds.empty:
            calibrated_predictions.append(pred)
            continue

        # Create a copy of quantile predictions
        new_quantiles = pred.quantile_preds.copy()

        q_cols = _get_quantile_columns(new_quantiles)

        for lower_q, upper_q in intervals:
            lower_col = q_cols.get(lower_q)
            upper_col = q_cols.get(upper_q)

            if lower_col is None or upper_col is None:
                continue

            interval_name = f"{int((upper_q - lower_q) * 100)}%"
            correction = calibration.corrections_by_interval.get(interval_name, 0.0)

            # Widen intervals by correction
            new_quantiles[lower_col] = new_quantiles[lower_col] - correction
            new_quantiles[upper_col] = new_quantiles[upper_col] + correction

        # Create new PredictionResult with calibrated quantiles
        calibrated_pred = PredictionResult(
            y_true=pred.y_true.copy(),
            y_pred=pred.y_pred.copy(),  # Point predictions unchanged!
            quantile_preds=new_quantiles,
            horizon_idx=pred.horizon_idx.copy() if pred.horizon_idx is not None else None,
            series_id=pred.series_id,
            split=pred.split,
        )
        calibrated_predictions.append(calibrated_pred)

    return calibrated_predictions


def _get_quantile_columns(df: pd.DataFrame) -> Dict[float, str]:
    """
    Extract quantile level to column name mapping.

    Supports column formats:
    - 'q0.1', 'q0.9' (standard)
    - 'quantile_0.1', 'quantile_0.9' (pytorch-forecasting)
    - '0.1', '0.9' (numeric strings)

    Args:
        df: DataFrame with quantile columns

    Returns:
        Dict mapping quantile level (float) to column name (str)
    """
    mapping = {}

    for col in df.columns:
        col_str = str(col)

        # Try 'q0.1' format
        if col_str.startswith("q"):
            try:
                q = float(col_str[1:])
                mapping[q] = col
                continue
            except ValueError:
                pass

        # Try 'quantile_0.1' format
        if col_str.startswith("quantile_"):
            try:
                q = float(col_str[9:])
                mapping[q] = col
                continue
            except ValueError:
                pass

        # Try numeric string format
        try:
            q = float(col_str)
            if 0 <= q <= 1:
                mapping[q] = col
        except ValueError:
            pass

    return mapping
