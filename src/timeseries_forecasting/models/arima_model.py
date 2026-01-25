from typing import Tuple, Optional, Dict, Any
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from timeseries_forecasting.models.base_model import BaseForecaster
from timeseries_forecasting.utils.data_utils import train_test_split_series


class ArimaForecaster(BaseForecaster):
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

    def get_name(self) -> str:
        return "SARIMA"

    def get_params(self) -> Dict[str, Any]:
        return {
            "model_type": "SARIMA",
            "order": str(self.order),
            "seasonal_order": str(self.seasonal_order),
            "enforce_stationarity": self.enforce_stationarity,
            "enforce_invertibility": self.enforce_invertibility,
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
        self.model_ = SARIMAX(
            train_series,
            order=self.order,
            seasonal_order=self.seasonal_order,
            enforce_stationarity=self.enforce_stationarity,
            enforce_invertibility=self.enforce_invertibility,
        )
        self.results_ = self.model_.fit(disp=False)

    def predict(self, data: Dict[str, Any]) -> pd.Series:
        if self.results_ is None:
            raise RuntimeError("Model must be fitted before forecasting.")
        test = data["test"]
        forecast_steps = len(test)
        y_pred = self.results_.forecast(steps=forecast_steps)
        y_pred.index = test.index
        return y_pred

    def forecast(self, steps: int) -> pd.Series:
        if self.results_ is None:
            raise RuntimeError("Model must be fitted before forecasting.")
        forecast = self.results_.forecast(steps=steps)
        return forecast

    def predict_in_sample(
        self, start: Optional[int] = None, end: Optional[int] = None
    ) -> pd.Series:
        """
        Get in-sample fitted values.

        Note: Using fittedvalues ensures proper index alignment with training data.
        The predict() method can have index alignment issues when start/end are None.
        """
        if self.results_ is None:
            raise RuntimeError("Model must be fitted before predicting.")
        # Use fittedvalues for proper index alignment (similar to ETS fix)
        fitted = self.results_.fittedvalues
        if start is not None or end is not None:
            if start is None:
                start = 0
            if end is None:
                end = len(fitted)
            fitted = fitted.iloc[start:end]
        return fitted
