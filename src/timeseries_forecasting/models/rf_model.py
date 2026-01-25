from typing import Optional, Dict, Any, List
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from timeseries_forecasting.models.base_model import BaseForecaster
from timeseries_forecasting.features import build_rf_train_test


class RandomForestForecaster(BaseForecaster):
    """
    Feature-based forecaster using RandomForestRegressor.

    Supports two modes:
    - Default mode (fair_mode=False): Uses lag/rolling features for best accuracy
    - Fair mode (fair_mode=True): Excludes lag features for fair comparison with
      multi-horizon models like TFT that don't have access to actual historical values
    """

    def __init__(
        self,
        n_estimators: int = 200,
        random_state: Optional[int] = 42,
        n_jobs: int = -1,
        lags: Optional[List[int]] = None,
        rolling_windows: Optional[List[int]] = None,
        fair_mode: bool = False,
        use_temporal_features: bool = True,
        use_calendar_features: bool = True,
        use_weather_features: bool = True,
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
        self.fair_mode = fair_mode
        self.use_temporal_features = use_temporal_features
        self.use_calendar_features = use_calendar_features
        self.use_weather_features = use_weather_features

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
            "fair_mode": self.fair_mode,
            "use_temporal_features": self.use_temporal_features,
            "use_calendar_features": self.use_calendar_features,
            "use_weather_features": self.use_weather_features,
        }

    def get_feature_columns(self, available_columns: List[str]) -> List[str]:
        """
        Select features based on configuration.

        Args:
            available_columns: List of column names available in the dataset

        Returns:
            List of feature column names to use for training/prediction
        """
        features = []

        # Lag/rolling features only if NOT in fair_mode
        if not self.fair_mode:
            features.extend([c for c in available_columns if c.startswith("lag_")])
            features.extend([c for c in available_columns if c.startswith("roll_mean_")])

        # Temporal features (known for all future timestamps)
        if self.use_temporal_features:
            for c in ["hour_of_day", "day_of_year"]:
                if c in available_columns:
                    features.append(c)

        # Calendar features
        if self.use_calendar_features:
            for c in ["day_of_week", "day_type"]:
                if c in available_columns:
                    features.append(c)

        # Weather features (assumes forecasts available)
        if self.use_weather_features:
            weather = [
                "temperature_2m (°C)",
                "cloud_cover (%)",
                "wind_speed_100m (km/h)",
                "weather_code",
            ]
            features.extend([c for c in weather if c in available_columns])

        return features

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
