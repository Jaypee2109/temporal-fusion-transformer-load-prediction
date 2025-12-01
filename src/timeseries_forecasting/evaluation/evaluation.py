from typing import Dict
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


def mape(y_true, y_pred) -> float:
    """
    Mean Absolute Percentage Error.
    Ignores points where y_true == 0 to avoid division by zero.
    """
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mask = y_true != 0
    if not np.any(mask):
        return np.nan
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def evaluate_forecast(y_true: pd.Series, y_pred: pd.Series) -> Dict[str, float]:
    """
    Compute common regression metrics for time series forecasting.
    Handles misaligned indices and NaNs.
    """
    # Align on common index (just in case)
    y_true, y_pred = y_true.align(y_pred, join="inner")

    # Drop NaNs on either side
    mask = (~y_true.isna()) & (~y_pred.isna())
    y_true_clean = y_true[mask]
    y_pred_clean = y_pred[mask]

    if len(y_true_clean) == 0:
        # No valid points left – return NaN metrics instead of crashing
        return {
            "MAE": float("nan"),
            "RMSE": float("nan"),
            "MAPE": float("nan"),
        }

    mae = mean_absolute_error(y_true_clean, y_pred_clean)
    rmse = np.sqrt(mean_squared_error(y_true_clean, y_pred_clean))
    mape_val = mape(y_true_clean, y_pred_clean)

    return {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "MAPE": float(mape_val),
    }
