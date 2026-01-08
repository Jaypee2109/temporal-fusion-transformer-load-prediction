from abc import ABC, abstractmethod
from typing import Any, Dict
import pandas as pd


class BaseForecaster(ABC):
    """
    Abstract base class for all time series forecasting models.

    Each model should implement:
    - get_name(): returns the model name for logging
    - get_params(): returns hyperparameters to log in MLflow
    - prepare_data(): prepares data in the format needed by the model
    - fit(): trains the model
    - predict(): makes predictions
    """

    @abstractmethod
    def get_name(self) -> str:
        """Return the model name for display and logging."""
        pass

    @abstractmethod
    def get_params(self) -> Dict[str, Any]:
        """Return model hyperparameters for MLflow logging."""
        pass

    @abstractmethod
    def prepare_data(self, series: pd.Series, test_size_ratio: float) -> Dict[str, Any]:
        """
        Prepare the data for training and testing.

        Returns a dictionary with keys needed for fit() and predict().
        Typically includes 'train', 'test', and any other model-specific data.
        """
        pass

    @abstractmethod
    def fit(self, data: Dict[str, Any]) -> None:
        """
        Fit the model using prepared data.

        Args:
            data: Dictionary returned by prepare_data()
        """
        pass

    @abstractmethod
    def predict(self, data: Dict[str, Any]) -> pd.Series:
        """
        Make predictions using the fitted model.

        Args:
            data: Dictionary returned by prepare_data()

        Returns:
            Predictions as a pandas Series with appropriate index
        """
        pass
