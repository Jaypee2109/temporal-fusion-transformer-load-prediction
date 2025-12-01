from typing import Optional
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


class ETSForecaster:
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

    def fit(self, train_series: pd.Series):
        self.model_ = ExponentialSmoothing(
            train_series,
            trend=self.trend,
            seasonal=self.seasonal,
            seasonal_periods=self.seasonal_periods,
        )
        self.results_ = self.model_.fit()

    def forecast(self, steps: int) -> pd.Series:
        if self.results_ is None:
            raise RuntimeError("Model must be fitted before forecasting.")
        forecast = self.results_.forecast(steps)
        return forecast

    def predict_in_sample(self, start=None, end=None) -> pd.Series:
        if self.results_ is None:
            raise RuntimeError("Model must be fitted before predicting.")
        return self.results_.predict(start=start, end=end)
