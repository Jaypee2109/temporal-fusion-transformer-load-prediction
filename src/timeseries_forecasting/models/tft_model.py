from typing import Dict, Any, Optional
import pandas as pd
import numpy as np
import torch
from pytorch_forecasting import TimeSeriesDataSet, TemporalFusionTransformer
from pytorch_forecasting.data import GroupNormalizer
from pytorch_forecasting.data.encoders import NaNLabelEncoder
from pytorch_forecasting.metrics import QuantileLoss
import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
import warnings

from timeseries_forecasting.models.base_model import BaseForecaster
from timeseries_forecasting.config import TIME_IDX_EPOCH

warnings.filterwarnings("ignore", category=UserWarning)


class TFTForecaster(BaseForecaster):
    """
    Temporal Fusion Transformer forecaster for multi-horizon time series prediction.

    This model trains globally across multiple time series (nodes) with:
    - Per-series normalization (NOT per-segment) for global learning
    - Gap-aware training using group_id to prevent crossing missing data
    - Proper covariate handling (categorical vs continuous, known vs unknown)
    - Correct splitting using from_dataset to avoid encoder inconsistencies
    """

    def __init__(
        self,
        max_encoder_length: int = 24 * 14,  # 14 days of hourly data
        max_prediction_length: int = 24,  # 1 day ahead
        hidden_size: int = 32,
        attention_head_size: int = 4,
        dropout: float = 0.1,
        hidden_continuous_size: int = 16,
        learning_rate: float = 1e-3,  # Safer default
        batch_size: int = 128,
        max_epochs: int = 50,
        patience: int = 5,
        random_state: Optional[int] = 42,
        use_future_weather: bool = False,  # If True, treat weather as known future
        use_lag_features: bool = False,  # If True, include lag/rolling features
    ):
        """
        Initialize TFT forecaster.

        Args:
            max_encoder_length: Number of time steps to use as history
            max_prediction_length: Number of time steps to predict
            hidden_size: Hidden layer size for TFT
            attention_head_size: Number of attention heads
            dropout: Dropout rate
            hidden_continuous_size: Hidden size for continuous variables
            learning_rate: Learning rate for optimizer (default 1e-3 for stability)
            batch_size: Training batch size
            max_epochs: Maximum training epochs
            patience: Early stopping patience
            random_state: Random seed for reproducibility
            use_future_weather: If True, weather is known in decoder (for perfect forecasts)
            use_lag_features: If True, include lag_* and roll_mean_* as encoder-only features
        """
        self.max_encoder_length = max_encoder_length
        self.max_prediction_length = max_prediction_length
        self.hidden_size = hidden_size
        self.attention_head_size = attention_head_size
        self.dropout = dropout
        self.hidden_continuous_size = hidden_continuous_size
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.random_state = random_state
        self.use_future_weather = use_future_weather
        self.use_lag_features = use_lag_features

        # Set seeds for reproducibility
        if random_state is not None:
            pl.seed_everything(random_state)
            torch.manual_seed(random_state)
            np.random.seed(random_state)

        self.model = None
        self.training_dataset = None  # Stores encoders fitted on train data only
        self.validation_dataset = None
        self.test_dataset = None
        self.trainer = None
        self.best_model_path = None
        self.reference_start = (
            None  # Earliest timestamp, needed for production time_idx
        )

    def get_name(self) -> str:
        return "TFT"

    def get_params(self) -> Dict[str, Any]:
        return {
            "model_type": "TemporalFusionTransformer",
            "max_encoder_length": self.max_encoder_length,
            "max_prediction_length": self.max_prediction_length,
            "hidden_size": self.hidden_size,
            "attention_head_size": self.attention_head_size,
            "dropout": self.dropout,
            "hidden_continuous_size": self.hidden_continuous_size,
            "learning_rate": self.learning_rate,
            "batch_size": self.batch_size,
            "max_epochs": self.max_epochs,
            "patience": self.patience,
            "random_state": self.random_state,
            "use_future_weather": self.use_future_weather,
            "use_lag_features": self.use_lag_features,
        }

    def prepare_data(self, df: pd.DataFrame, test_size_ratio: float) -> Dict[str, Any]:
        """
        Prepare multi-series data for TFT training using canonical PyTorch Forecasting approach.

        This method uses prepare_production_data() as the single source of truth for
        feature engineering, ensuring consistency between training and inference.

        Key steps:
        - Call prepare_production_data() for feature engineering (time_idx, Fourier, etc.)
        - Use time-based cutoffs to define train/val/test boundaries
        - Filter short sequences that can't support encoder + decoder

        Args:
            df: DataFrame with columns: series_id, ds, kWh,
                and covariates (temperature_2m (°C), cloud_cover (%), etc.)
                Optional: day_of_week, day_type (computed from ds if missing)
            test_size_ratio: Fraction of data to use for testing

        Returns:
            Dictionary with full cleaned data and cutoff information
        """
        # Step 1: Use prepare_production_data() as single source of truth
        # This ensures training and inference use identical feature engineering
        df_clean = self.prepare_production_data(df)

        # Step 2: Calculate cutoff time_idx for train/val/test
        # Use the maximum time_idx across all series to define cutoffs
        max_time_idx = df_clean["time_idx"].max()
        min_time_idx = df_clean["time_idx"].min()
        total_time_steps = max_time_idx - min_time_idx

        # Define cutoffs based on time_idx
        test_time_steps = int(total_time_steps * test_size_ratio)
        val_time_steps = int(total_time_steps * 0.1)  # 10% for validation

        # Cutoff indices
        test_cutoff_idx = max_time_idx - test_time_steps
        val_cutoff_idx = test_cutoff_idx - val_time_steps

        # Step 3: Filter short sequences
        # Each group must have enough data for encoder + decoder
        # Note: Aggressive filtering (e.g., small segments) should be done in data_combine.py
        # so all models (TFT, RF, ARIMA) see the same cleaned data for fair comparison
        min_length = self.max_encoder_length + self.max_prediction_length
        group_lengths = df_clean.groupby("group_id")["time_idx"].transform("count")
        df_clean = df_clean[group_lengths >= min_length].copy()

        # Store reference_start for production inference (earliest timestamp)
        self.reference_start = df_clean["ds"].min()

        return {
            "data": df_clean,  # Full cleaned data
            "val_cutoff_idx": val_cutoff_idx,
            "test_cutoff_idx": test_cutoff_idx,
            "total_rows": len(df_clean),
            "unique_series": df_clean["series_id"].nunique(),
            "unique_groups": df_clean["group_id"].nunique(),
            "reference_start": self.reference_start,  # For production data preprocessing
        }

    def _get_covariate_lists(self, data: pd.DataFrame) -> Dict[str, list]:
        """
        Determine which covariates to use based on data columns and settings.

        Returns:
            Dictionary with keys for each covariate type
        """
        time_varying_known_categoricals = []
        time_varying_known_reals = []
        time_varying_unknown_categoricals = []
        time_varying_unknown_reals = []

        # Calendar features are always known (support both naming conventions)
        # New English names
        if "day_of_week" in data.columns:
            time_varying_known_categoricals.append("day_of_week")
        if "day_type" in data.columns:
            time_varying_known_categoricals.append("day_type")
        # Old German names (backward compatibility)
        if "Wochentag" in data.columns:
            time_varying_known_categoricals.append("Wochentag")
        if "Tag_Typ" in data.columns:
            time_varying_known_categoricals.append("Tag_Typ")

        # Fourier temporal encoding (always known, preserves cyclicity)
        for col in ["hour_sin", "hour_cos", "day_sin", "day_cos"]:
            if col in data.columns:
                time_varying_known_reals.append(col)

        # Weather features: known or unknown based on flag
        if self.use_future_weather:
            # New English name
            if "weather_code" in data.columns:
                time_varying_known_categoricals.append("weather_code")
            # Old German name (backward compat)
            if "Wetter" in data.columns:
                time_varying_known_categoricals.append("Wetter")
            if "temperature_2m (°C)" in data.columns:
                time_varying_known_reals.append("temperature_2m (°C)")
            if "cloud_cover (%)" in data.columns:
                time_varying_known_reals.append("cloud_cover (%)")
            if "wind_speed_100m (km/h)" in data.columns:
                time_varying_known_reals.append("wind_speed_100m (km/h)")
        else:
            # New English name
            if "weather_code" in data.columns:
                time_varying_unknown_categoricals.append("weather_code")
            # Old German name (backward compat)
            if "Wetter" in data.columns:
                time_varying_unknown_categoricals.append("Wetter")
            if "temperature_2m (°C)" in data.columns:
                time_varying_unknown_reals.append("temperature_2m (°C)")
            if "cloud_cover (%)" in data.columns:
                time_varying_unknown_reals.append("cloud_cover (%)")
            if "wind_speed_100m (km/h)" in data.columns:
                time_varying_unknown_reals.append("wind_speed_100m (km/h)")

        # Lag and rolling features (encoder-only, unknown in decoder)
        if self.use_lag_features:
            lag_cols = ["lag_1h", "lag_24h", "lag_168h"]
            roll_cols = [
                "roll_mean_3h",
                "roll_mean_6h",
                "roll_mean_24h",
                "roll_mean_168h",
            ]
            for col in lag_cols + roll_cols:
                if col in data.columns:
                    time_varying_unknown_reals.append(col)

        return {
            "time_varying_known_categoricals": time_varying_known_categoricals,
            "time_varying_known_reals": time_varying_known_reals,
            "time_varying_unknown_categoricals": time_varying_unknown_categoricals,
            "time_varying_unknown_reals": time_varying_unknown_reals,
        }

    def _build_categorical_encoders(
        self, data: pd.DataFrame, covariates: Dict[str, list]
    ) -> Dict[str, NaNLabelEncoder]:
        """
        Build categorical encoders dynamically based on columns present in data.

        This supports both old German names and new English names for backward compatibility.

        Args:
            data: DataFrame with columns to encode
            covariates: Output from _get_covariate_lists()

        Returns:
            Dictionary mapping column names to NaNLabelEncoder instances
        """
        encoders = {
            # Group identifiers always need encoders
            "series_id": NaNLabelEncoder(add_nan=True),
            "group_id": NaNLabelEncoder(add_nan=True),
        }

        # Add encoders for all categorical covariates that are present
        all_categoricals = (
            covariates["time_varying_known_categoricals"]
            + covariates["time_varying_unknown_categoricals"]
        )
        for col in all_categoricals:
            if col in data.columns:
                encoders[col] = NaNLabelEncoder(add_nan=True)

        return encoders

    def _create_training_dataset(self, data: pd.DataFrame) -> TimeSeriesDataSet:
        """
        Create the training TimeSeriesDataSet on TRAIN data only.

        This is the canonical pattern: fit encoders/normalizers on training data only
        to avoid data leakage. Val/test datasets derive from this via from_dataset().

        Args:
            data: Training data (up to val_cutoff_idx)

        Returns:
            TimeSeriesDataSet with encoders fitted on training data
        """
        covariates = self._get_covariate_lists(data)

        dataset = TimeSeriesDataSet(
            data,
            time_idx="time_idx",
            target="kWh",
            group_ids=[
                "series_id",
                "group_id",
            ],  # series_id for normalizer, group_id for gap-aware windowing
            static_categoricals=["series_id"],  # Node embeddings for node-specific patterns
            time_varying_known_categoricals=covariates[
                "time_varying_known_categoricals"
            ],
            time_varying_known_reals=covariates["time_varying_known_reals"],
            time_varying_unknown_categoricals=covariates[
                "time_varying_unknown_categoricals"
            ],
            time_varying_unknown_reals=covariates["time_varying_unknown_reals"],
            max_encoder_length=self.max_encoder_length,
            max_prediction_length=self.max_prediction_length,
            target_normalizer=GroupNormalizer(
                groups=["series_id"],
                transformation="softplus",  # Normalize per station (subset of group_ids)
            ),
            categorical_encoders=self._build_categorical_encoders(data, covariates),
            add_relative_time_idx=True,
            add_target_scales=True,
            add_encoder_length=True,
            allow_missing_timesteps=False,
        )

        return dataset

    def fit(self, data: Dict[str, Any]) -> None:
        """
        Train the TFT model using canonical PyTorch Forecasting splitting.

        Strategy:
        1. Create training dataset on TRAIN data only (no target leakage)
        2. Use from_dataset with predict=True for val/test windows
        3. Use min_prediction_idx/max_prediction_idx to control prediction boundaries
        4. NaNLabelEncoder handles unseen group_ids in val/test

        Args:
            data: Dictionary from prepare_data()
        """
        full_data = data["data"]
        val_cutoff_idx = data["val_cutoff_idx"]
        test_cutoff_idx = data["test_cutoff_idx"]

        # Step 1: Create training dataset on TRAIN data only (no target leakage)
        # NaNLabelEncoder(add_nan=True) handles unseen group_ids in val/test
        train_data = full_data[full_data["time_idx"] <= val_cutoff_idx].copy()
        self.training_dataset = self._create_training_dataset(train_data)

        # Step 2: Create validation dataset using predict=True
        # Include encoder history from training period + validation targets
        # Note: PF 1.5.0 has no max_prediction_idx, so we filter data to enforce upper boundary
        val_data = full_data[full_data["time_idx"] < test_cutoff_idx].copy()
        self.validation_dataset = TimeSeriesDataSet.from_dataset(
            self.training_dataset,
            val_data,
            predict=True,  # Use predict mode for evaluation windows
            stop_randomization=True,
            min_prediction_idx=val_cutoff_idx,  # Predictions start from val period
        )

        # Create dataloaders
        train_dataloader = self.training_dataset.to_dataloader(
            train=True, batch_size=self.batch_size, num_workers=0
        )
        val_dataloader = self.validation_dataset.to_dataloader(
            train=False, batch_size=self.batch_size * 2, num_workers=0
        )

        # Configure TFT model
        self.model = TemporalFusionTransformer.from_dataset(
            self.training_dataset,
            learning_rate=self.learning_rate,
            hidden_size=self.hidden_size,
            attention_head_size=self.attention_head_size,
            dropout=self.dropout,
            hidden_continuous_size=self.hidden_continuous_size,
            output_size=7,  # 7 quantiles by default
            loss=QuantileLoss(),
            log_interval=10,
            reduce_on_plateau_patience=3,
        )

        # Setup callbacks
        early_stop_callback = EarlyStopping(
            monitor="val_loss",
            min_delta=1e-4,
            patience=self.patience,
            verbose=False,
            mode="min",
        )

        checkpoint_callback = ModelCheckpoint(
            monitor="val_loss",
            mode="min",
            save_top_k=1,
            dirpath="tft_checkpoints",
            filename="best_model",
        )

        # Setup trainer
        self.trainer = pl.Trainer(
            max_epochs=self.max_epochs,
            accelerator="auto",
            enable_model_summary=True,
            gradient_clip_val=0.1,
            callbacks=[early_stop_callback, checkpoint_callback],
            logger=False,  # Disable lightning logger, use MLflow instead
            enable_progress_bar=True,
            enable_checkpointing=True,
        )

        # Train model
        self.trainer.fit(
            self.model,
            train_dataloaders=train_dataloader,
            val_dataloaders=val_dataloader,
        )

        # Load best model
        self.best_model_path = checkpoint_callback.best_model_path
        if self.best_model_path:
            self.model = TemporalFusionTransformer.load_from_checkpoint(
                self.best_model_path
            )

    def predict(
        self, data: Dict[str, Any], series_id: Optional[str] = None
    ) -> pd.Series:
        """
        Make predictions on test data with proper alignment and overlap handling.

        Uses return_x=True to get decoder_time_idx for robust timestamp mapping.
        Aggregates overlapping predictions using median.

        Args:
            data: Dictionary from prepare_data()
            series_id: Specific series to return predictions for. If None, returns all.

        Returns:
            Predictions as pandas Series with timestamp index, properly aligned
        """
        full_data = data["data"]
        test_cutoff_idx = data["test_cutoff_idx"]

        # Create test dataset using predict=True for evaluation windows
        self.test_dataset = TimeSeriesDataSet.from_dataset(
            self.training_dataset,
            full_data,
            predict=True,  # Use predict mode for evaluation windows
            stop_randomization=True,
            min_prediction_idx=test_cutoff_idx,  # Only predict from test period onwards
        )

        # Create dataloader
        test_dataloader = self.test_dataset.to_dataloader(
            train=False, batch_size=self.batch_size * 4, num_workers=0
        )

        # Make predictions with x (batch data) for decoder_time_idx
        raw_predictions = self.model.predict(
            test_dataloader, mode="prediction", return_index=True, return_x=True
        )

        # Extract components: (predictions_tensor, index, x_dict)
        pred_values = (
            raw_predictions.output.cpu().numpy()
        )  # Shape: (n_samples, pred_length)
        pred_index = raw_predictions.index
        x_dict = raw_predictions.x

        # Build one-time lookup table for fast mapping
        lookup = (
            full_data[["group_id", "time_idx", "ds", "series_id"]]
            .drop_duplicates(subset=["group_id", "time_idx"], keep="last")
            .set_index(["group_id", "time_idx"])
        )

        # Build mapping using canonical decoder_time_idx from x_dict
        prediction_rows = []

        for i in range(len(pred_index)):
            # Get group_id for this sample
            # pred_index contains original string values, not encoded integers
            group_id = pred_index.iloc[i]["group_id"]

            # Get decoder time indices from x_dict (canonical source)
            decoder_time_idx = (
                x_dict["decoder_time_idx"][i].cpu().numpy()
            )  # Shape: (pred_length,)

            # Map each prediction to its actual time_idx using fast lookup
            for j, time_idx in enumerate(decoder_time_idx):
                if j < len(pred_values[i]):
                    time_idx_int = int(time_idx)  # Cast from numpy to int
                    try:
                        row = lookup.loc[(group_id, time_idx_int)]
                        prediction_rows.append(
                            {
                                "ds": row["ds"],
                                "series_id": row["series_id"],
                                "time_idx": time_idx_int,
                                "prediction": float(pred_values[i][j]),
                            }
                        )
                    except KeyError:
                        # Skip if no matching row found
                        pass

        if len(prediction_rows) == 0:
            return pd.Series(dtype=float)

        # Create DataFrame
        pred_df = pd.DataFrame(prediction_rows)

        # Filter to specific series if requested
        if series_id is not None:
            pred_df = pred_df[pred_df["series_id"] == series_id].copy()

        if len(pred_df) == 0:
            return pd.Series(dtype=float)

        # Handle overlapping predictions by taking the median per timestamp
        # This is deterministic and robust
        pred_df = pred_df.groupby("ds", as_index=False).agg({"prediction": "median"})

        # Create final series with datetime index
        pred_series = pd.Series(
            pred_df["prediction"].values,
            index=pd.DatetimeIndex(pred_df["ds"].values),
            name="prediction",
        )

        return pred_series.sort_index()

    def predict_with_quantiles(
        self,
        data: Dict[str, Any],
        series_id: Optional[str] = None,
        min_prediction_idx: Optional[int] = None,
        aggregate: bool = True,
    ) -> pd.DataFrame:
        """
        Make predictions returning all quantiles for probabilistic evaluation.

        Similar to predict() but returns a DataFrame with all 7 quantile columns
        instead of just the median point prediction.

        Args:
            data: Dictionary from prepare_data()
            series_id: Specific series to return predictions for. If None, returns all.
            min_prediction_idx: Optional minimum time_idx for predictions.
                               If None, uses test_cutoff_idx from data.
            aggregate: If True, aggregate overlapping predictions by median.
                      If False, keep all predictions with original horizon_idx
                      (useful for per-horizon evaluation).

        Returns:
            DataFrame with columns: ds, series_id, q0.02, q0.1, q0.25, q0.5, q0.75, q0.9, q0.98
            Index is datetime (ds column).
        """
        full_data = data["data"]
        cutoff_idx = min_prediction_idx or data["test_cutoff_idx"]

        # Create dataset for predictions
        pred_dataset = TimeSeriesDataSet.from_dataset(
            self.training_dataset,
            full_data,
            predict=True,
            stop_randomization=True,
            min_prediction_idx=cutoff_idx,
        )

        # Create dataloader
        pred_dataloader = pred_dataset.to_dataloader(
            train=False, batch_size=self.batch_size * 4, num_workers=0
        )

        # Make predictions with raw mode to get all quantiles
        raw_predictions = self.model.predict(
            pred_dataloader, mode="raw", return_index=True, return_x=True
        )

        # Extract quantile predictions: Shape (n_samples, pred_length, n_quantiles)
        pred_quantiles = raw_predictions.output.prediction.cpu().numpy()
        pred_index = raw_predictions.index
        x_dict = raw_predictions.x

        # Get quantile levels from the loss function
        quantiles = self.model.loss.quantiles  # e.g., [0.02, 0.1, 0.25, 0.5, 0.75, 0.9, 0.98]

        # Build lookup table
        lookup = (
            full_data[["group_id", "time_idx", "ds", "series_id"]]
            .drop_duplicates(subset=["group_id", "time_idx"], keep="last")
            .set_index(["group_id", "time_idx"])
        )

        # Build prediction rows with all quantiles
        prediction_rows = []

        for i in range(len(pred_index)):
            group_id = pred_index.iloc[i]["group_id"]
            decoder_time_idx = x_dict["decoder_time_idx"][i].cpu().numpy()

            for j, time_idx in enumerate(decoder_time_idx):
                if j < pred_quantiles.shape[1]:
                    time_idx_int = int(time_idx)
                    try:
                        row = lookup.loc[(group_id, time_idx_int)]
                        pred_row = {
                            "ds": row["ds"],
                            "series_id": row["series_id"],
                            "time_idx": time_idx_int,
                            "horizon_idx": j + 1,  # 1-indexed horizon
                        }
                        # Add all quantile values
                        for q_idx, q in enumerate(quantiles):
                            pred_row[f"q{q}"] = float(pred_quantiles[i, j, q_idx])
                        prediction_rows.append(pred_row)
                    except KeyError:
                        pass

        if len(prediction_rows) == 0:
            return pd.DataFrame()

        pred_df = pd.DataFrame(prediction_rows)

        # Filter to specific series if requested
        if series_id is not None:
            pred_df = pred_df[pred_df["series_id"] == series_id].copy()

        if len(pred_df) == 0:
            return pd.DataFrame()

        if aggregate:
            # Aggregate overlapping predictions using median for each quantile
            quantile_cols = [f"q{q}" for q in quantiles]
            agg_dict = {col: "median" for col in quantile_cols}
            agg_dict["horizon_idx"] = "first"  # Keep first horizon (arbitrary for overlaps)

            pred_df = pred_df.groupby("ds", as_index=False).agg(agg_dict)

            # Set datetime index
            pred_df = pred_df.set_index("ds").sort_index()
        else:
            # Keep all predictions with original horizon_idx for per-horizon evaluation
            # Add a unique index to avoid duplicates
            pred_df = pred_df.set_index("ds").sort_index()

        return pred_df

    def predict_rolling(
        self,
        data: Dict[str, Any],
        series_id: Optional[str] = None,
        step_size: int = 24,
    ) -> pd.DataFrame:
        """
        Generate rolling forecasts over the test period for robust evaluation.

        Instead of one forecast starting at test_cutoff, generates multiple
        non-overlapping forecast windows stepped by `step_size` hours through
        the entire test period.

        Args:
            data: Dictionary from prepare_data()
            series_id: Specific series to return predictions for. If None, returns all.
            step_size: Hours between forecast starting points (default: 24).
                      Use 72 for non-overlapping windows, 24 for denser sampling.

        Returns:
            DataFrame with columns: q0.02...q0.98, horizon_idx, forecast_start
            Index is datetime (ds column). Contains all predictions from all windows.
        """
        full_data = data["data"]
        test_cutoff = data["test_cutoff_idx"]
        max_time_idx = int(full_data["time_idx"].max())
        prediction_length = self.max_prediction_length

        # Calculate forecast starting points
        forecast_starts = list(range(
            test_cutoff,
            max_time_idx - prediction_length + 1,
            step_size
        ))

        all_predictions = []

        for start_idx in forecast_starts:
            # Generate forecast from this starting point
            quantile_df = self.predict_with_quantiles(
                data,
                series_id=series_id,
                min_prediction_idx=start_idx,
                aggregate=False,
            )

            if len(quantile_df) > 0:
                # Add forecast window identifier
                quantile_df = quantile_df.reset_index()
                quantile_df["forecast_start"] = start_idx
                all_predictions.append(quantile_df)

        if not all_predictions:
            return pd.DataFrame()

        # Combine all forecast windows
        combined = pd.concat(all_predictions, ignore_index=True)
        combined = combined.set_index("ds").sort_index()

        return combined

    def save_artifacts_for_mlflow(self, artifact_dir: str) -> None:
        """
        Save model artifacts to a directory for MLflow logging.

        Call this after fit() to save:
        - model_config.pkl: Model parameters
        - training_dataset.pkl: TimeSeriesDataSet with fitted encoders
        - best_model.ckpt: Model checkpoint (copied from training)

        Args:
            artifact_dir: Directory to save artifacts to

        Example:
            >>> model.fit(data)
            >>> model.save_artifacts_for_mlflow("./artifacts")
            >>> mlflow.log_artifacts("./artifacts", "model")
        """
        import pickle
        import shutil
        from pathlib import Path

        artifact_path = Path(artifact_dir)
        artifact_path.mkdir(parents=True, exist_ok=True)

        # Save model config including reference_start for production inference
        config = {
            "params": self.get_params(),
            "reference_start": self.reference_start,  # Needed for production time_idx
        }
        with open(artifact_path / "model_config.pkl", "wb") as f:
            pickle.dump(config, f)

        # Save training dataset (contains fitted encoders/normalizers on train data only)
        if self.training_dataset is not None:
            with open(artifact_path / "training_dataset.pkl", "wb") as f:
                pickle.dump(self.training_dataset, f)

        # Copy model checkpoint
        if self.best_model_path:
            checkpoint_name = Path(self.best_model_path).name
            shutil.copy(self.best_model_path, artifact_path / checkpoint_name)

    @classmethod
    def load_from_mlflow(
        cls, run_id: str, tracking_uri: Optional[str] = None
    ) -> "TFTForecaster":
        """
        Load a trained TFT model from MLflow for production inference.

        Args:
            run_id: MLflow run ID containing the model artifacts
            tracking_uri: MLflow tracking URI (defaults to local ./mlruns)

        Returns:
            TFTForecaster instance ready for prediction

        Example:
            >>> # Load model from MLflow run
            >>> model = TFTForecaster.load_from_mlflow("abc123def456")
            >>>
            >>> # Prepare production data
            >>> from timeseries_forecasting.utils.data_utils import prepare_production_data
            >>> df_prod = prepare_production_data(df_live)
            >>>
            >>> # Make predictions
            >>> data = {"data": df_prod, "test_cutoff_idx": df_prod["time_idx"].min()}
            >>> predictions = model.predict(data, series_id="node1_with_weather")
        """
        import mlflow
        import pickle
        from pathlib import Path

        # Set tracking URI if provided
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)

        # Download artifacts from MLflow
        client = mlflow.tracking.MlflowClient()
        artifact_path = client.download_artifacts(run_id, "model")
        artifact_dir = Path(artifact_path)

        # Load model config
        config_path = artifact_dir / "model_config.pkl"
        if not config_path.exists():
            raise FileNotFoundError(
                f"model_config.pkl not found in MLflow artifacts for run {run_id}"
            )

        with open(config_path, "rb") as f:
            config = pickle.load(f)

        # Create forecaster instance with saved parameters
        params = config["params"]
        forecaster = cls(
            max_encoder_length=params["max_encoder_length"],
            max_prediction_length=params["max_prediction_length"],
            hidden_size=params["hidden_size"],
            attention_head_size=params["attention_head_size"],
            dropout=params["dropout"],
            hidden_continuous_size=params["hidden_continuous_size"],
            learning_rate=params["learning_rate"],
            batch_size=params["batch_size"],
            max_epochs=params["max_epochs"],
            patience=params["patience"],
            random_state=params["random_state"],
            use_future_weather=params.get("use_future_weather", False),
            use_lag_features=params.get("use_lag_features", False),
        )

        # Restore reference_start for production data preprocessing
        forecaster.reference_start = config.get("reference_start")

        # Load training dataset (needed for from_dataset in inference)
        # Try new name first, fall back to old name for backwards compatibility
        dataset_path = artifact_dir / "training_dataset.pkl"
        if not dataset_path.exists():
            dataset_path = artifact_dir / "base_dataset.pkl"
        if not dataset_path.exists():
            raise FileNotFoundError(
                f"training_dataset.pkl not found in MLflow artifacts for run {run_id}"
            )

        with open(dataset_path, "rb") as f:
            forecaster.training_dataset = pickle.load(f)

        # Load model checkpoint
        # The checkpoint is saved with the original filename from training
        checkpoint_files = list(artifact_dir.glob("*.ckpt"))
        if not checkpoint_files:
            raise FileNotFoundError(
                f"No .ckpt checkpoint found in MLflow artifacts for run {run_id}"
            )

        checkpoint_path = checkpoint_files[0]

        # weights_only=False required for PyTorch 2.6+ compatibility
        # (pytorch_forecasting encoders need to be unpickled)
        # Try GPU first, fall back to CPU if CUDA is not properly available
        def _load_on_cpu():
            """Load model on CPU with comprehensive CUDA bypass for torchmetrics."""
            # torchmetrics.Metric._apply creates tensors on self.device (saved as "cuda")
            # before conversion. We must intercept torch.zeros to redirect cuda->cpu.
            original_zeros = torch.zeros
            original_cuda_available = torch.cuda.is_available

            def cpu_zeros(*args, device=None, **kwargs):
                if device is not None and "cuda" in str(device):
                    device = "cpu"
                return original_zeros(*args, device=device, **kwargs)

            torch.zeros = cpu_zeros
            torch.cuda.is_available = lambda: False
            try:
                model = TemporalFusionTransformer.load_from_checkpoint(
                    str(checkpoint_path),
                    map_location=torch.device("cpu"),
                    weights_only=False,
                )
                return model
            finally:
                torch.zeros = original_zeros
                torch.cuda.is_available = original_cuda_available

        try:
            if torch.cuda.is_available():
                forecaster.model = TemporalFusionTransformer.load_from_checkpoint(
                    str(checkpoint_path),
                    map_location="cuda",
                    weights_only=False,
                )
            else:
                raise RuntimeError("CUDA not available")
        except (RuntimeError, AssertionError) as e:
            # CUDA may report as available but fail (e.g., PyTorch built without CUDA)
            print(f"GPU loading failed ({e}), falling back to CPU")
            forecaster.model = _load_on_cpu()
        forecaster.model.eval()

        forecaster.best_model_path = str(checkpoint_path)

        print(f"Model loaded from MLflow run: {run_id}")
        return forecaster

    @staticmethod
    def prepare_production_data(
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Prepare live/production data for TFT inference.

        This helper ensures production data has the same structure as training data,
        with proper time_idx, segment_id, and group_id generation.

        IMPORTANT: time_idx is computed using TIME_IDX_EPOCH (2019-01-01 00:00:00),
        which is the same epoch used by data_combine.py during training data preparation.
        This ensures consistency between training and inference.

        Required input columns:
            - series_id: str, identifier for the station/node (e.g., "node1_with_weather")
            - ds: datetime, timestamp for each observation
            - kWh: float, the target variable (energy consumption)
            - Weather covariates: temperature_2m (°C), cloud_cover (%), wind_speed_100m (km/h)

        Optional input columns (computed from ds if not provided):
            - day_of_week / Wochentag: int 1-7 (ISO weekday, Monday=1)
            - day_type / Tag_Typ: int 0-3 (0=weekday, 1=weekend, 2=pre-holiday, 3=holiday)
              Note: If not provided, only 0/1 (weekday/weekend) is computed automatically.
              Holidays (2,3) require external calendar data.

        Generated columns:
            - time_idx: int, hours since TIME_IDX_EPOCH (2019-01-01 00:00:00)
            - segment_id: int, increments when gaps > 1 hour are detected
            - group_id: str, "{series_id}_{segment_id}" for gap-aware windowing
            - hour_sin/cos, day_sin/cos: Fourier encoding for temporal cycles
            - day_of_week, day_type: Calendar features (if not already present)

        Args:
            df: DataFrame with series_id, ds, kWh, and covariates

        Returns:
            DataFrame ready for TFTForecaster.predict()

        Example:
            >>> # Load model
            >>> model = TFTForecaster.load_from_mlflow("run_id_here")
            >>>
            >>> # Prepare live data (uses TIME_IDX_EPOCH automatically)
            >>> df_prod = TFTForecaster.prepare_production_data(df_live)
            >>>
            >>> # Create data dict and predict
            >>> data = {
            ...     "data": df_prod,
            ...     "test_cutoff_idx": df_prod["time_idx"].min(),  # Predict all
            ... }
            >>> predictions = model.predict(data, series_id="node1_with_weather")

        Note on lag features (if use_lag_features=True):
            Lag and rolling features MUST be computed per-group_id AFTER segment_id
            is assigned, to avoid leaking information across gaps. Example:
            ```
            for gid in df["group_id"].unique():
                mask = df["group_id"] == gid
                df.loc[mask, "lag_1h"] = df.loc[mask, "kWh"].shift(1)
                df.loc[mask, "lag_24h"] = df.loc[mask, "kWh"].shift(24)
                # etc.
            ```
        """
        df = df.copy()

        # Drop rows with missing kWh (gap periods in the dataset)
        # This matches training preprocessing behavior
        df = df.dropna(subset=["kWh"]).copy()

        # Ensure datetime
        df["ds"] = pd.to_datetime(df["ds"])

        # Generate time_idx: hours since TIME_IDX_EPOCH (2019-01-01 00:00:00)
        # This MUST match the epoch used by data_combine.py during training
        df["time_idx"] = (
            (df["ds"] - TIME_IDX_EPOCH).dt.total_seconds() / 3600
        ).astype(int)

        # Add temporal features (matching data_combine.py)
        df["hour_of_day"] = df["ds"].dt.hour           # [0-23]
        df["day_of_year"] = df["ds"].dt.dayofyear      # [1-366]

        # Add Fourier encoding features (matching data_combine.py)
        df["hour_sin"] = np.sin(2 * np.pi * df["hour_of_day"] / 24)
        df["hour_cos"] = np.cos(2 * np.pi * df["hour_of_day"] / 24)
        df["day_sin"] = np.sin(2 * np.pi * df["day_of_year"] / 365)
        df["day_cos"] = np.cos(2 * np.pi * df["day_of_year"] / 365)

        # Add calendar features if not present (matching training data encoding)
        # day_of_week: ISO weekday 1-7 (Monday=1, Sunday=7)
        # day_type: 0=weekday, 1=weekend (holidays 2,3 require external data)
        if "day_of_week" not in df.columns and "Wochentag" not in df.columns:
            df["day_of_week"] = df["ds"].dt.isocalendar().day  # ISO: 1=Monday, 7=Sunday
        if "day_type" not in df.columns and "Tag_Typ" not in df.columns:
            # Basic: 0=weekday, 1=weekend (holidays need external calendar)
            df["day_type"] = (df["ds"].dt.dayofweek >= 5).astype(int)

        # Sort by series and time
        df = df.sort_values(["series_id", "ds"]).reset_index(drop=True)

        # Detect gaps and assign segment_id per series
        # New segment when gap > 1.5 hours (tolerance for slight irregularities)
        # Start from 1 to match training data format (training uses 1, 2, 3, ... not 0, 1, 2, ...)
        df["segment_id"] = df.groupby("series_id", group_keys=False)["ds"].transform(
            lambda x: (x.diff() > pd.Timedelta(hours=1.5)).cumsum() + 1
        )

        # Create group_id
        df["group_id"] = (
            df["series_id"].astype(str) + "_" + df["segment_id"].astype(int).astype(str)
        )

        # Fill missing values in weather/calendar columns using forward-fill then backward-fill
        # This handles NaN values that would otherwise cause prediction errors
        # Weather columns (numeric)
        weather_cols = ["temperature_2m (°C)", "cloud_cover (%)", "wind_speed_100m (km/h)"]
        for col in weather_cols:
            if col in df.columns:
                df[col] = df.groupby("series_id")[col].transform(
                    lambda x: x.ffill().bfill()
                )

        # Categorical columns - convert to strings after filling
        # Use forward-fill then backward-fill within each series to handle NaN values
        # This is safer than using "-1" which may not be in the encoder's vocabulary
        # Support both old German names and new English names for backward compatibility
        categorical_cols = [
            "weather_code", "day_of_week", "day_type",  # New English names
            "Wetter", "Wochentag", "Tag_Typ",            # Old German names (backward compat)
        ]
        for col in categorical_cols:
            if col in df.columns:
                # Fill within each series to avoid cross-series leakage
                df[col] = df.groupby("series_id")[col].transform(
                    lambda x: x.ffill().bfill()
                )
                # Convert to int then string (matching training preprocessing)
                df[col] = df[col].astype(float).astype(int).astype(str)

        # Sort by group_id and time_idx
        df = df.sort_values(["group_id", "time_idx"]).reset_index(drop=True)

        return df
