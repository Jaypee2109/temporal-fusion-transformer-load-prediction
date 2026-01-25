"""
Model adapters for extracting predictions from different model types.

Each adapter knows how to extract predictions (including quantiles)
from a specific model type and format them as PredictionResult.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List, TYPE_CHECKING
import pandas as pd
import numpy as np

from .containers import PredictionResult

if TYPE_CHECKING:
    from timeseries_forecasting.models.tft_model import TFTForecaster
    from timeseries_forecasting.models.arima_model import ArimaForecaster
    from timeseries_forecasting.models.ets_model import ETSForecaster
    from timeseries_forecasting.models.rf_model import RandomForestForecaster


class ModelAdapter(ABC):
    """
    Abstract base class for model adapters.

    Each adapter knows how to:
    - Extract predictions for different splits
    - Format predictions as PredictionResult
    - Handle model-specific quantile extraction
    """

    @abstractmethod
    def get_predictions(
        self,
        model: Any,
        data: Dict[str, Any],
        split: str,
        series_id: Optional[str] = None,
    ) -> PredictionResult:
        """
        Extract predictions for a given split.

        Args:
            model: The trained model
            data: Data dict from model.prepare_data()
            split: Which split ('train', 'val', 'test')
            series_id: Optional series ID for multi-series models

        Returns:
            PredictionResult with predictions and actuals
        """
        pass

    @abstractmethod
    def supports_quantiles(self) -> bool:
        """Whether this model produces quantile predictions."""
        pass

    @abstractmethod
    def supports_train_predictions(self) -> bool:
        """Whether this model can produce in-sample predictions."""
        pass

    @abstractmethod
    def supports_val_predictions(self) -> bool:
        """Whether this model can produce validation predictions."""
        pass


class TFTAdapter(ModelAdapter):
    """
    Adapter for TFT model with quantile predictions.

    TFT is the most capable model:
    - 7 quantile predictions
    - Train/val/test split support
    - Multi-series support
    """

    # TFT default quantiles from QuantileLoss
    QUANTILES = [0.02, 0.1, 0.25, 0.5, 0.75, 0.9, 0.98]

    def supports_quantiles(self) -> bool:
        return True

    def supports_train_predictions(self) -> bool:
        return True

    def supports_val_predictions(self) -> bool:
        return True

    def get_predictions(
        self,
        model: "TFTForecaster",
        data: Dict[str, Any],
        split: str,
        series_id: Optional[str] = None,
    ) -> PredictionResult:
        """
        Extract TFT predictions including all quantiles.

        Uses predict_with_quantiles() to get all 7 quantile predictions
        for probabilistic evaluation metrics.
        """
        full_data = data["data"]
        val_cutoff_idx = data["val_cutoff_idx"]
        test_cutoff_idx = data["test_cutoff_idx"]

        # Determine the cutoff for this split
        if split == "train":
            min_pred_idx = 0
        elif split == "val":
            min_pred_idx = val_cutoff_idx
        else:  # test
            min_pred_idx = test_cutoff_idx

        # Get split data for actuals
        if split == "train":
            split_data = full_data[full_data["time_idx"] <= val_cutoff_idx]
        elif split == "val":
            split_data = full_data[
                (full_data["time_idx"] > val_cutoff_idx)
                & (full_data["time_idx"] < test_cutoff_idx)
            ]
        else:
            split_data = full_data[full_data["time_idx"] >= test_cutoff_idx]

        if series_id:
            split_data = split_data[split_data["series_id"] == series_id]

        if len(split_data) == 0:
            return PredictionResult(
                y_true=pd.Series(dtype=float),
                y_pred=pd.Series(dtype=float),
                split=split,
                series_id=series_id,
            )

        # Get predictions with quantiles
        quantile_preds = None
        horizon_idx = None
        y_pred = None

        try:
            # Use predict_with_quantiles for full probabilistic output
            quantile_df = model.predict_with_quantiles(
                data, series_id=series_id, min_prediction_idx=min_pred_idx
            )

            if not quantile_df.empty:
                # Extract point prediction (median = q0.5)
                if "q0.5" in quantile_df.columns:
                    y_pred = quantile_df["q0.5"]

                # Extract quantile columns
                quantile_cols = [c for c in quantile_df.columns if c.startswith("q")]
                if quantile_cols:
                    quantile_preds = quantile_df[quantile_cols]

                # Extract horizon index if available
                if "horizon_idx" in quantile_df.columns:
                    horizon_idx = quantile_df["horizon_idx"].values

        except Exception:
            # Fallback to regular predict() without quantiles
            try:
                y_pred = model.predict(data, series_id=series_id)
            except Exception:
                return PredictionResult(
                    y_true=pd.Series(dtype=float),
                    y_pred=pd.Series(dtype=float),
                    split=split,
                    series_id=series_id,
                )

        if y_pred is None:
            return PredictionResult(
                y_true=pd.Series(dtype=float),
                y_pred=pd.Series(dtype=float),
                split=split,
                series_id=series_id,
            )

        # Get actual values
        y_true = split_data.set_index("ds")["kWh"]

        # Align predictions with actuals
        common_idx = y_true.index.intersection(y_pred.index)
        y_true = y_true.loc[common_idx]
        y_pred = y_pred.loc[common_idx]
        if quantile_preds is not None:
            quantile_preds = quantile_preds.loc[common_idx]
        if horizon_idx is not None and len(horizon_idx) > len(common_idx):
            horizon_idx = horizon_idx[: len(common_idx)]

        return PredictionResult(
            y_true=y_true,
            y_pred=y_pred,
            quantile_preds=quantile_preds,
            horizon_idx=horizon_idx,
            series_id=series_id,
            split=split,
        )


class ARIMAAdapter(ModelAdapter):
    """
    Adapter for ARIMA/SARIMA models.

    ARIMA supports:
    - Point predictions only (no quantiles by default)
    - Train predictions via predict_in_sample()
    - Test predictions via predict()
    """

    def supports_quantiles(self) -> bool:
        return False

    def supports_train_predictions(self) -> bool:
        return True

    def supports_val_predictions(self) -> bool:
        return False  # No explicit validation set

    def get_predictions(
        self,
        model: "ArimaForecaster",
        data: Dict[str, Any],
        split: str,
        series_id: Optional[str] = None,
    ) -> PredictionResult:
        """Extract ARIMA predictions."""
        if split == "train":
            try:
                y_pred = model.predict_in_sample()
                y_true = data["train"]
            except Exception:
                return PredictionResult(
                    y_true=pd.Series(dtype=float),
                    y_pred=pd.Series(dtype=float),
                    split=split,
                )
        elif split == "test":
            try:
                y_pred = model.predict(data)
                y_true = data["test"]
            except Exception:
                return PredictionResult(
                    y_true=pd.Series(dtype=float),
                    y_pred=pd.Series(dtype=float),
                    split=split,
                )
        else:
            # ARIMA doesn't have explicit validation set
            return PredictionResult(
                y_true=pd.Series(dtype=float),
                y_pred=pd.Series(dtype=float),
                split=split,
            )

        return PredictionResult(
            y_true=y_true,
            y_pred=y_pred,
            split=split,
            series_id=series_id,
        )


class ETSAdapter(ModelAdapter):
    """
    Adapter for ETS/Holt-Winters models.

    ETS supports:
    - Point predictions only
    - Train predictions via predict_in_sample()
    - Test predictions via predict()
    """

    def supports_quantiles(self) -> bool:
        return False

    def supports_train_predictions(self) -> bool:
        return True

    def supports_val_predictions(self) -> bool:
        return False

    def get_predictions(
        self,
        model: "ETSForecaster",
        data: Dict[str, Any],
        split: str,
        series_id: Optional[str] = None,
    ) -> PredictionResult:
        """Extract ETS predictions."""
        if split == "train":
            try:
                y_pred = model.predict_in_sample()
                y_true = data["train"]
            except Exception:
                return PredictionResult(
                    y_true=pd.Series(dtype=float),
                    y_pred=pd.Series(dtype=float),
                    split=split,
                )
        elif split == "test":
            try:
                y_pred = model.predict(data)
                y_true = data["test"]
            except Exception:
                return PredictionResult(
                    y_true=pd.Series(dtype=float),
                    y_pred=pd.Series(dtype=float),
                    split=split,
                )
        else:
            return PredictionResult(
                y_true=pd.Series(dtype=float),
                y_pred=pd.Series(dtype=float),
                split=split,
            )

        return PredictionResult(
            y_true=y_true,
            y_pred=y_pred,
            split=split,
            series_id=series_id,
        )


class RandomForestAdapter(ModelAdapter):
    """
    Adapter for RandomForest model.

    RF supports:
    - Point predictions only
    - Train predictions (by predicting on X_train)
    - Test predictions via predict()
    """

    def supports_quantiles(self) -> bool:
        return False

    def supports_train_predictions(self) -> bool:
        return True

    def supports_val_predictions(self) -> bool:
        return False

    def get_predictions(
        self,
        model: "RandomForestForecaster",
        data: Dict[str, Any],
        split: str,
        series_id: Optional[str] = None,
    ) -> PredictionResult:
        """Extract RandomForest predictions."""
        if split == "train":
            try:
                X_train = data["X_train"]
                y_train = data["y_train"]
                y_pred = pd.Series(
                    model.model.predict(X_train),
                    index=X_train.index,
                )
                y_true = y_train
            except Exception:
                return PredictionResult(
                    y_true=pd.Series(dtype=float),
                    y_pred=pd.Series(dtype=float),
                    split=split,
                )
        elif split == "test":
            try:
                y_pred = model.predict(data)
                y_true = data["y_test"]
            except Exception:
                return PredictionResult(
                    y_true=pd.Series(dtype=float),
                    y_pred=pd.Series(dtype=float),
                    split=split,
                )
        else:
            return PredictionResult(
                y_true=pd.Series(dtype=float),
                y_pred=pd.Series(dtype=float),
                split=split,
            )

        return PredictionResult(
            y_true=y_true,
            y_pred=y_pred,
            split=split,
            series_id=series_id,
        )


# Adapter registry
ADAPTERS: Dict[str, type] = {
    "TFT": TFTAdapter,
    "SARIMA": ARIMAAdapter,
    "ETS_HoltWinters": ETSAdapter,
    "RandomForest": RandomForestAdapter,
}


def get_adapter(model_name: str) -> ModelAdapter:
    """
    Get the appropriate adapter for a model type.

    Args:
        model_name: Name of the model (from model.get_name())

    Returns:
        ModelAdapter instance

    Raises:
        ValueError: If no adapter exists for the model
    """
    if model_name not in ADAPTERS:
        available = list(ADAPTERS.keys())
        raise ValueError(
            f"No adapter for model: {model_name}. Available: {available}"
        )
    return ADAPTERS[model_name]()


def register_adapter(model_name: str, adapter_class: type) -> None:
    """
    Register a new adapter for a model type.

    Args:
        model_name: Name of the model
        adapter_class: Adapter class (subclass of ModelAdapter)
    """
    ADAPTERS[model_name] = adapter_class
