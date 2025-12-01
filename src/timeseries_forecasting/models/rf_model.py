from typing import Optional
import pandas as pd
from sklearn.ensemble import RandomForestRegressor


class RandomForestForecaster:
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
    ):
        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            random_state=random_state,
            n_jobs=n_jobs,
        )

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series):
        self.model.fit(X_train, y_train)

    def predict(self, X: pd.DataFrame) -> pd.Series:
        preds = self.model.predict(X)
        return pd.Series(preds, index=X.index)
