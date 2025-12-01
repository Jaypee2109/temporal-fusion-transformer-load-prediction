from typing import Tuple, Optional
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX


class ArimaForecaster:
    def __init__(
        self,
        order: Tuple[int, int, int],
        seasonal_order: Tuple[int, int, int, int],
        enforce_stationarity: bool = False,
        enforce_invertibility: bool = False,
    ):
        self.order = order
        self.seasonal_order = seasonal_order
        self.enforce_stationarity = enforce_stationarity
        self.enforce_invertibility = enforce_invertibility
        self.model_ = None
        self.results_ = None

    def fit(self, train_series: pd.Series):
        self.model_ = SARIMAX(
            train_series,
            order=self.order,
            seasonal_order=self.seasonal_order,
            enforce_stationarity=self.enforce_stationarity,
            enforce_invertibility=self.enforce_invertibility,
        )
        self.results_ = self.model_.fit(disp=False)

    def forecast(self, steps: int) -> pd.Series:
        if self.results_ is None:
            raise RuntimeError("Model must be fitted before forecasting.")
        forecast = self.results_.forecast(steps=steps)
        return forecast

    def predict_in_sample(
        self, start: Optional[int] = None, end: Optional[int] = None
    ) -> pd.Series:
        if self.results_ is None:
            raise RuntimeError("Model must be fitted before predicting.")
        return self.results_.predict(start=start, end=end)
