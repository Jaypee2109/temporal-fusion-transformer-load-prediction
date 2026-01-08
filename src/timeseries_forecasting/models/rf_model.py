from typing import Optional, Dict, Any, List
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from timeseries_forecasting.models.base_model import BaseForecaster
from timeseries_forecasting.features import build_rf_train_test


class RandomForestForecaster(BaseForecaster):
    """
    Feature-based forecaster using RandomForestRegressor.
    For evaluation on a test set, we predict y one-step ahead
    using precomputed lag/rolling features.
    """

    def __init__(
        self,
        n_estimators: int = 200,
        random_state: Optional[int] = 42,
        n_jobs: int = -1,
        lags: Optional[List[int]] = None,
        rolling_windows: Optional[List[int]] = None,
    ):
        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            random_state=random_state,
            n_jobs=n_jobs,
        )
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.lags = lags or [1, 2, 3, 24, 25, 26]
        self.rolling_windows = rolling_windows or [8, 24]

    def get_name(self) -> str:
        return "RandomForest"

    def get_params(self) -> Dict[str, Any]:
        return {
            "model_type": "RandomForest",
            "n_estimators": self.n_estimators,
            "random_state": self.random_state,
            "n_jobs": self.model.n_jobs,
            "lags": str(self.lags),
            "rolling_windows": str(self.rolling_windows),
        }

    def prepare_data(self, series: pd.Series, test_size_ratio: float) -> Dict[str, Any]:
        X_train, X_test, y_train, y_test = build_rf_train_test(
            series,
            lags=self.lags,
            rolling_windows=self.rolling_windows,
            test_size_ratio=test_size_ratio,
        )
        return {
            "X_train": X_train,
            "X_test": X_test,
            "y_train": y_train,
            "y_test": y_test,
            "train_size": len(y_train),
            "test_size": len(y_test),
            "features_used": X_train.columns.tolist(),
        }

    def fit(self, data: Dict[str, Any]) -> None:
        X_train = data["X_train"]
        y_train = data["y_train"]
        self.model.fit(X_train, y_train)

    def predict(self, data: Dict[str, Any]) -> pd.Series:
        X_test = data["X_test"]
        preds = self.model.predict(X_test)
        return pd.Series(preds, index=X_test.index)
