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
        use_rolling: bool = True,
    ) -> PredictionResult:
        """
        Extract predictions for a given split.

        Args:
            model: The trained model
            data: Data dict from model.prepare_data()
            split: Which split ('train', 'val', 'test')
            series_id: Optional series ID for multi-series models
            use_rolling: For test split, use rolling forecast evaluation
                        (generates multiple forecast windows for robust metrics)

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
    - Rolling forecast evaluation for test set
    """

    # TFT default quantiles from QuantileLoss
    QUANTILES = [0.02, 0.1, 0.25, 0.5, 0.75, 0.9, 0.98]

    def __init__(
        self,
        rolling_step_size: Optional[int] = None,
        deduplicate_for_overall: bool = False,
    ):
        """
        Initialize the TFT adapter.

        Args:
            rolling_step_size: Hours between forecast windows for rolling evaluation.
                             If None, uses EVALUATION_ROLLING_STEP from config.
            deduplicate_for_overall: If True, deduplicate predictions by timestamp
                             for overall metrics (keeps h+1 prediction per timestamp).
                             Per-horizon metrics still use all predictions.
                             Default False for backward compatibility.
        """
        from timeseries_forecasting.config import EVALUATION_ROLLING_STEP
        self.rolling_step_size = rolling_step_size or EVALUATION_ROLLING_STEP
        self.deduplicate_for_overall = deduplicate_for_overall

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
        use_rolling: bool = True,
    ) -> PredictionResult:
        """
        Extract TFT predictions including all quantiles.

        Uses predict_with_quantiles() to get all 7 quantile predictions
        for probabilistic evaluation metrics.

        For test split with use_rolling=True, generates forecasts at multiple
        starting points (every 24 hours) across the entire test period for
        statistically robust per-horizon metrics.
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
            # Use rolling forecasts for test split for robust per-horizon metrics
            if split == "test" and use_rolling:
                quantile_df = model.predict_rolling(
                    data, series_id=series_id, step_size=self.rolling_step_size
                )
            else:
                # Single window for train/val or when rolling disabled
                quantile_df = model.predict_with_quantiles(
                    data, series_id=series_id, min_prediction_idx=min_pred_idx,
                    aggregate=False,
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
        actuals_df = split_data.set_index("ds")[["kWh"]]

        # Always use merge-based alignment to preserve horizon_idx correctly
        # This ensures horizon_idx stays aligned with predictions after filtering/reordering
        pred_df_aligned = y_pred.reset_index()
        pred_df_aligned = pred_df_aligned.rename(columns={"ds": "ds", y_pred.name or 0: "y_pred"})
        if quantile_preds is not None:
            for col in quantile_preds.columns:
                pred_df_aligned[col] = quantile_preds[col].values
        if horizon_idx is not None:
            pred_df_aligned["horizon_idx"] = horizon_idx

        # Merge with actuals - this keeps horizon_idx aligned with predictions
        actuals_reset = actuals_df.reset_index()
        merged = pred_df_aligned.merge(actuals_reset, on="ds", how="inner")

        # Optional: Deduplicate predictions for overall metrics
        # Keep only the h+1 prediction (lowest horizon_idx) per timestamp
        # This gives fairer MAPE by not overweighting timestamps with multiple predictions
        if self.deduplicate_for_overall and horizon_idx is not None and "horizon_idx" in merged.columns:
            # Sort by horizon_idx and keep first (lowest = most accurate h+1 prediction)
            merged = merged.sort_values("horizon_idx").groupby("ds", as_index=False).first()

        # Extract aligned data
        y_true = pd.Series(merged["kWh"].values, index=merged["ds"].values, name="kWh")
        y_pred = pd.Series(merged["y_pred"].values, index=merged["ds"].values, name="y_pred")
        if quantile_preds is not None:
            q_cols = [c for c in merged.columns if c.startswith("q")]
            quantile_preds = pd.DataFrame(
                merged[q_cols].values, index=merged["ds"].values, columns=q_cols
            )
        if horizon_idx is not None:
            horizon_idx = merged["horizon_idx"].values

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
        use_rolling: bool = True,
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
        use_rolling: bool = True,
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
        use_rolling: bool = True,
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


def get_adapter(
    model_name: str,
    rolling_step_size: Optional[int] = None,
    deduplicate_for_overall: bool = False,
) -> ModelAdapter:
    """
    Get the appropriate adapter for a model type.

    Args:
        model_name: Name of the model (from model.get_name())
        rolling_step_size: For TFT, hours between forecast windows.
                          If None, uses EVALUATION_ROLLING_STEP from config.
        deduplicate_for_overall: For TFT, if True, deduplicate predictions by
                          timestamp for overall metrics (keeps h+1 prediction).
                          This gives fairer MAPE by not overweighting timestamps
                          that appear in multiple rolling windows.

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

    adapter_class = ADAPTERS[model_name]
    # TFTAdapter accepts rolling_step_size and deduplicate_for_overall parameters
    if model_name == "TFT":
        return adapter_class(
            rolling_step_size=rolling_step_size,
            deduplicate_for_overall=deduplicate_for_overall,
        )
    return adapter_class()


def register_adapter(model_name: str, adapter_class: type) -> None:
    """
    Register a new adapter for a model type.

    Args:
        model_name: Name of the model
        adapter_class: Adapter class (subclass of ModelAdapter)
    """
    ADAPTERS[model_name] = adapter_class
