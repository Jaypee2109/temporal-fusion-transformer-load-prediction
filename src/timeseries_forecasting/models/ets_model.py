from typing import Optional, Dict, Any
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from timeseries_forecasting.models.base_model import BaseForecaster
from timeseries_forecasting.utils.data_utils import train_test_split_series


class ETSForecaster(BaseForecaster):
    def __init__(
        self,
        trend: Optional[str] = "add",
        seasonal: Optional[str] = "add",
        seasonal_periods: Optional[int] = None,
    ):
        self.trend = trend
        self.seasonal = seasonal
        self.seasonal_periods = seasonal_periods
        self.model_ = None
        self.results_ = None

    def get_name(self) -> str:
        return "ETS_HoltWinters"

    def get_params(self) -> Dict[str, Any]:
        return {
            "model_type": "ETS",
            "trend": self.trend,
            "seasonal": str(self.seasonal),
            "seasonal_periods": str(self.seasonal_periods),
        }

    def prepare_data(self, series: pd.Series, test_size_ratio: float) -> Dict[str, Any]:
        train, test = train_test_split_series(series, test_size=test_size_ratio)
        return {
            "train": train,
            "test": test,
            "train_size": len(train),
            "test_size": len(test),
            "features_used": ["time_series_values"],
        }

    def fit(self, data: Dict[str, Any]) -> None:
        train_series = data["train"]
        self.model_ = ExponentialSmoothing(
            train_series,
            trend=self.trend,
            seasonal=self.seasonal,
            seasonal_periods=self.seasonal_periods,
        )
        self.results_ = self.model_.fit()

    def predict(self, data: Dict[str, Any]) -> pd.Series:
        if self.results_ is None:
            raise RuntimeError("Model must be fitted before forecasting.")
        test = data["test"]
        forecast_steps = len(test)
        y_pred = self.results_.forecast(forecast_steps)
        y_pred.index = test.index
        return y_pred

    def forecast(self, steps: int) -> pd.Series:
        if self.results_ is None:
            raise RuntimeError("Model must be fitted before forecasting.")
        forecast = self.results_.forecast(steps)
        return forecast

    def predict_in_sample(self, start=None, end=None) -> pd.Series:
        """
        Get in-sample fitted values.

        Note: ExponentialSmoothing uses `fittedvalues` for in-sample predictions,
        not `predict()` which is for out-of-sample forecasting.
        """
        if self.results_ is None:
            raise RuntimeError("Model must be fitted before predicting.")
        # Use fittedvalues for in-sample predictions (not predict())
        fitted = self.results_.fittedvalues
        if start is not None or end is not None:
            # Slice if bounds are provided
            if start is None:
                start = 0
            if end is None:
                end = len(fitted)
            fitted = fitted.iloc[start:end]
        return fitted
