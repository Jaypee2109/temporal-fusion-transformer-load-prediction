"""
TFT Inference API Server.

FastAPI REST API for serving TFT model predictions with uncertainty quantification.

Usage:
    python -m timeseries_forecasting serve --run-id <MLFLOW_RUN_ID>
"""

import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime
import time

import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import torch

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from timeseries_forecasting.models.tft_model import TFTForecaster
from timeseries_forecasting.config import TIME_IDX_EPOCH, TEST_SIZE_RATIO

# Global model instance (loaded on startup)
_model: Optional[TFTForecaster] = None
_model_info: Dict[str, Any] = {}
_prediction_stats: Dict[str, Any] = {
    "total_requests": 0,
    "total_predictions": 0,
    "avg_latency_ms": 0,
    "last_request_time": None,
}

import asyncio
from datetime import timezone, timedelta

LIVE_SERIES = ["node1_with_weather", "node2_with_weather", "node3_with_weather"]

_live_cache: Dict[str, Any] = {
    "generated_at": None,
    "series": {},  # series_id -> cached response
    "window_index": 0,
    "step_hours": 1,
}
_live_lock = asyncio.Lock()
_live_task: Optional[asyncio.Task] = None

# ============== Pydantic Models ==============

class DataPoint(BaseModel):
    """Single observation/row of input data."""
    series_id: str = Field(..., description="Node identifier (e.g., 'node1_with_weather')")
    ds: str = Field(..., description="Timestamp in ISO format (e.g., '2021-01-15 14:00:00')")
    kWh: float = Field(..., description="Energy consumption in kWh")
    # Calendar features - support both old German and new English names
    day_of_week: Optional[float] = Field(None, description="Day of week (0=Monday, 6=Sunday)")
    day_type: Optional[float] = Field(None, description="Day type (0=workday, 1=weekend, 2=holiday)")
    # Old German names (backward compatibility)
    Wochentag: Optional[float] = Field(None, description="[DEPRECATED: use day_of_week] Day of week")
    Tag_Typ: Optional[float] = Field(None, description="[DEPRECATED: use day_type] Day type")
    # Temporal features
    hour_of_day: Optional[int] = Field(None, description="Hour of day (0-23)")
    day_of_year: Optional[int] = Field(None, description="Day of year (1-366)")
    # Weather features
    temperature_2m: Optional[float] = Field(None, alias="temperature_2m (°C)", description="Temperature in Celsius")
    cloud_cover: Optional[float] = Field(None, alias="cloud_cover (%)", description="Cloud cover percentage")
    wind_speed_100m: Optional[float] = Field(None, alias="wind_speed_100m (km/h)", description="Wind speed km/h")
    weather_code: Optional[float] = Field(None, description="Weather category (0-2)")
    # Old German name (backward compatibility)
    Wetter: Optional[float] = Field(None, description="[DEPRECATED: use weather_code] Weather category")

    class Config:
        populate_by_name = True


class PredictionRequest(BaseModel):
    """Request body for predictions."""
    data: List[DataPoint] = Field(..., description="List of historical observations (min 336 hours for encoder)")
    series_id: Optional[str] = Field(None, description="Filter predictions to specific series")
    include_history: bool = Field(False, description="Include input data in response")


class QuantilePrediction(BaseModel):
    """Single prediction with uncertainty quantiles."""
    ds: str = Field(..., description="Prediction timestamp")
    series_id: str
    time_idx: int
    prediction: float = Field(..., description="Point prediction (median/q50)")
    q10: Optional[float] = Field(None, description="10th percentile")
    q25: Optional[float] = Field(None, description="25th percentile")
    q50: Optional[float] = Field(None, description="50th percentile (median)")
    q75: Optional[float] = Field(None, description="75th percentile")
    q90: Optional[float] = Field(None, description="90th percentile")
    prediction_interval_width: Optional[float] = Field(None, description="q90 - q10 (uncertainty)")


class PredictionResponse(BaseModel):
    """Response containing predictions and metadata."""
    predictions: List[QuantilePrediction]
    metadata: Dict[str, Any] = Field(default_factory=dict)
    latency_ms: float
    model_version: str


class ModelInfo(BaseModel):
    """Model configuration and metadata."""
    model_type: str
    run_id: str
    encoder_length: int
    prediction_length: int
    hidden_size: int
    attention_heads: int
    features: Dict[str, List[str]]
    reference_start: str
    training_series: List[str]
    prediction_stats: Dict[str, Any]


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool
    gpu_available: bool
    timestamp: str


# ============== FastAPI App ==============

app = FastAPI(
    title="TFT Energy Forecasting API",
    description="REST API for Temporal Fusion Transformer energy load predictions with uncertainty quantification",
    version="1.0.0",
)

# CORS middleware for browser access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============== Helper Functions ==============

def load_model(run_id: str, tracking_uri: Optional[str] = None) -> None:
    """Load TFT model from MLflow."""
    global _model, _model_info

    print(f"Loading model from MLflow run: {run_id}")
    _model = TFTForecaster.load_from_mlflow(run_id, tracking_uri)

    # Store model info
    params = _model.get_params()
    _model_info = {
        "run_id": run_id,
        "model_type": "TemporalFusionTransformer",
        "encoder_length": params["max_encoder_length"],
        "prediction_length": params["max_prediction_length"],
        "hidden_size": params["hidden_size"],
        "attention_heads": params["attention_head_size"],
        "use_future_weather": params.get("use_future_weather", False),
        "use_lag_features": params.get("use_lag_features", False),
        "reference_start": str(_model.reference_start),
        "training_series": list(_model.training_dataset.decoded_index["series_id"].unique()),
    }
    print(f"Model loaded successfully. Reference start: {_model.reference_start}")


def prepare_input_dataframe(data: List[DataPoint]) -> pd.DataFrame:
    """Convert request data to DataFrame with proper column names.

    Supports both old German names and new English names for backward compatibility.
    If both old and new names are provided, new names take precedence.

    Also computes derived features (Fourier encoding) that the model expects.
    """
    records = []
    for point in data:
        # Use new English names, fall back to old German names for backward compat
        day_of_week_val = point.day_of_week if point.day_of_week is not None else point.Wochentag
        day_type_val = point.day_type if point.day_type is not None else point.Tag_Typ
        weather_code_val = point.weather_code if point.weather_code is not None else point.Wetter

        record = {
            "series_id": point.series_id,
            "ds": point.ds,
            "kWh": point.kWh,
            # Use new English column names
            "day_of_week": day_of_week_val,
            "day_type": day_type_val,
            "hour_of_day": point.hour_of_day,
            "day_of_year": point.day_of_year,
            "temperature_2m (°C)": point.temperature_2m,
            "cloud_cover (%)": point.cloud_cover,
            "wind_speed_100m (km/h)": point.wind_speed_100m,
            "weather_code": weather_code_val,
        }
        records.append(record)

    df = pd.DataFrame(records)
    df["ds"] = pd.to_datetime(df["ds"])

    # Auto-compute temporal features if not provided
    if df["hour_of_day"].isna().all():
        df["hour_of_day"] = df["ds"].dt.hour
    if df["day_of_year"].isna().all():
        df["day_of_year"] = df["ds"].dt.dayofyear

    # Compute Fourier encoding features that the model expects
    df["hour_sin"] = np.sin(2 * np.pi * df["hour_of_day"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour_of_day"] / 24)
    df["day_sin"] = np.sin(2 * np.pi * df["day_of_year"] / 365)
    df["day_cos"] = np.cos(2 * np.pi * df["day_of_year"] / 365)

    return df


def predict_with_quantiles(
    model: TFTForecaster,
    df: pd.DataFrame,
    series_id: Optional[str] = None,
) -> List[QuantilePrediction]:
    """
    Make predictions with full quantile output.

    Returns predictions with uncertainty bounds (q10, q25, q50, q75, q90).
    """
    from pytorch_forecasting import TimeSeriesDataSet

    # Prepare data using TIME_IDX_EPOCH for consistent time_idx computation
    df_prepared = TFTForecaster.prepare_production_data(df)

    # Map series_id to match training dataset vocabulary
    # Training data used 'kWh_per_hour_node1_with_weather' format
    # but CSV has 'node1_with_weather' format
    training_series = model.training_dataset.decoded_index["series_id"].unique()
    if len(training_series) > 0:
        # Check if training used 'kWh_per_hour_' prefix
        sample_series = training_series[0]
        if sample_series.startswith("kWh_per_hour_"):
            # Add prefix to match training data format
            df_prepared["series_id"] = "kWh_per_hour_" + df_prepared["series_id"].astype(str)
            # Also update series_id filter if provided
            if series_id is not None and not series_id.startswith("kWh_per_hour_"):
                series_id = "kWh_per_hour_" + series_id
        elif not sample_series.startswith("kWh_per_hour_") and df_prepared["series_id"].str.startswith("kWh_per_hour_").any():
            # Training didn't use prefix but data has it - strip it
            df_prepared["series_id"] = df_prepared["series_id"].str.replace("kWh_per_hour_", "", regex=False)
            if series_id is not None and series_id.startswith("kWh_per_hour_"):
                series_id = series_id.replace("kWh_per_hour_", "")

    # Regenerate group_id after series_id change
    df_prepared["group_id"] = (
        df_prepared["series_id"].astype(str) + "_" + df_prepared["segment_id"].astype(int).astype(str)
    )

    # Get required columns from training dataset
    # The training dataset has specific column names we must match
    training_cols = set(model.training_dataset.reals + model.training_dataset.categoricals)

    # Column name mappings (English -> German and vice versa)
    col_mappings = {
        "day_of_week": "Wochentag",
        "day_type": "Tag_Typ",
        "weather_code": "Wetter",
        "Wochentag": "day_of_week",
        "Tag_Typ": "day_type",
        "Wetter": "weather_code",
    }

    # Check if training used German names and we have English, or vice versa
    for eng_name, ger_name in [("day_of_week", "Wochentag"), ("day_type", "Tag_Typ"), ("weather_code", "Wetter")]:
        if ger_name in training_cols and eng_name in df_prepared.columns and ger_name not in df_prepared.columns:
            # Training used German, we have English -> rename to German
            df_prepared = df_prepared.rename(columns={eng_name: ger_name})
        elif eng_name in training_cols and ger_name in df_prepared.columns and eng_name not in df_prepared.columns:
            # Training used English, we have German -> rename to English
            df_prepared = df_prepared.rename(columns={ger_name: eng_name})

    # Calculate min_prediction_idx: where PREDICTIONS start (after encoder window)
    # Not the start of the data, but the first timestep we want to forecast
    encoder_len = model.max_encoder_length
    min_time_idx = df_prepared["time_idx"].min()
    min_prediction_idx = min_time_idx + encoder_len

    # Create dataset for prediction
    test_dataset = TimeSeriesDataSet.from_dataset(
        model.training_dataset,
        df_prepared,
        predict=True,
        stop_randomization=True,
        min_prediction_idx=min_prediction_idx,
    )

    test_dataloader = test_dataset.to_dataloader(
        train=False, batch_size=model.batch_size * 4, num_workers=0
    )

    # Get raw predictions with quantiles
    # mode="quantiles" returns all quantile predictions
    raw_predictions = model.model.predict(
        test_dataloader,
        mode="quantiles",
        return_index=True,
        return_x=True,
    )

    # Extract quantile predictions
    # Shape: (n_samples, pred_length, n_quantiles)
    pred_quantiles = raw_predictions.output.cpu().numpy()
    pred_index = raw_predictions.index
    x_dict = raw_predictions.x

    # Get quantile indices from model
    quantiles = model.model.loss.quantiles  # e.g., [0.02, 0.1, 0.25, 0.5, 0.75, 0.9, 0.98]

    # Find indices for our target quantiles
    def find_quantile_idx(target_q):
        for i, q in enumerate(quantiles):
            if abs(q - target_q) < 0.01:
                return i
        return None

    q10_idx = find_quantile_idx(0.1)
    q25_idx = find_quantile_idx(0.25)
    q50_idx = find_quantile_idx(0.5)
    q75_idx = find_quantile_idx(0.75)
    q90_idx = find_quantile_idx(0.9)

    # Build lookup table
    lookup = (
        df_prepared[["group_id", "time_idx", "ds", "series_id"]]
        .drop_duplicates(subset=["group_id", "time_idx"], keep="last")
        .set_index(["group_id", "time_idx"])
    )

    # Build predictions with quantiles
    predictions = []
    seen_timestamps = {}  # For deduplication via median aggregation

    for i in range(len(pred_index)):
        group_id = pred_index.iloc[i]["group_id"]
        decoder_time_idx = x_dict["decoder_time_idx"][i].cpu().numpy()

        for j, time_idx in enumerate(decoder_time_idx):
            if j >= pred_quantiles.shape[1]:
                continue

            time_idx_int = int(time_idx)

            try:
                row = lookup.loc[(group_id, time_idx_int)]
                row_series_id = row["series_id"]

                # Filter by series_id if specified
                if series_id is not None and row_series_id != series_id:
                    continue

                key = (row_series_id, time_idx_int)

                # Strip 'kWh_per_hour_' prefix for output (return original format)
                output_series_id = row_series_id
                if isinstance(output_series_id, str) and output_series_id.startswith("kWh_per_hour_"):
                    output_series_id = output_series_id.replace("kWh_per_hour_", "")

                # Extract quantile values
                pred_row = {
                    "ds": str(row["ds"]),
                    "series_id": output_series_id,
                    "time_idx": time_idx_int,
                    "prediction": float(pred_quantiles[i, j, q50_idx]) if q50_idx is not None else float(pred_quantiles[i, j, len(quantiles)//2]),
                    "q10": float(pred_quantiles[i, j, q10_idx]) if q10_idx is not None else None,
                    "q25": float(pred_quantiles[i, j, q25_idx]) if q25_idx is not None else None,
                    "q50": float(pred_quantiles[i, j, q50_idx]) if q50_idx is not None else None,
                    "q75": float(pred_quantiles[i, j, q75_idx]) if q75_idx is not None else None,
                    "q90": float(pred_quantiles[i, j, q90_idx]) if q90_idx is not None else None,
                }

                # Calculate prediction interval width
                if pred_row["q90"] is not None and pred_row["q10"] is not None:
                    pred_row["prediction_interval_width"] = pred_row["q90"] - pred_row["q10"]

                # Aggregate overlapping predictions
                if key in seen_timestamps:
                    # Append for later median aggregation
                    seen_timestamps[key].append(pred_row)
                else:
                    seen_timestamps[key] = [pred_row]

            except KeyError:
                continue

    # Aggregate overlapping predictions using median
    for key, pred_list in seen_timestamps.items():
        if len(pred_list) == 1:
            predictions.append(QuantilePrediction(**pred_list[0]))
        else:
            # Aggregate via median
            agg_pred = pred_list[0].copy()
            for field in ["prediction", "q10", "q25", "q50", "q75", "q90", "prediction_interval_width"]:
                values = [p[field] for p in pred_list if p.get(field) is not None]
                if values:
                    agg_pred[field] = float(np.median(values))
            predictions.append(QuantilePrediction(**agg_pred))

    # Sort by timestamp
    predictions.sort(key=lambda x: x.ds)

    return predictions


# ============== API Endpoints ==============

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy" if _model is not None else "model_not_loaded",
        model_loaded=_model is not None,
        gpu_available=torch.cuda.is_available(),
        timestamp=datetime.now().isoformat(),
    )


@app.get("/model/info", response_model=ModelInfo)
async def get_model_info():
    """Get model configuration and metadata."""
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    # Get feature lists (using new English names)
    features = {
        "static_categoricals": ["series_id", "group_id"],
        "time_varying_known_categoricals": ["day_of_week", "day_type"],
        "time_varying_known_reals": ["hour_of_day", "day_of_year"],
        "time_varying_unknown_reals": ["kWh"],
    }

    if _model_info.get("use_future_weather"):
        features["time_varying_known_categoricals"].append("weather_code")
        features["time_varying_known_reals"].extend([
            "temperature_2m (°C)", "cloud_cover (%)", "wind_speed_100m (km/h)"
        ])
    else:
        features["time_varying_unknown_categoricals"] = ["weather_code"]
        features["time_varying_unknown_reals"].extend([
            "temperature_2m (°C)", "cloud_cover (%)", "wind_speed_100m (km/h)"
        ])

    return ModelInfo(
        model_type=_model_info["model_type"],
        run_id=_model_info["run_id"],
        encoder_length=_model_info["encoder_length"],
        prediction_length=_model_info["prediction_length"],
        hidden_size=_model_info["hidden_size"],
        attention_heads=_model_info["attention_heads"],
        features=features,
        reference_start=_model_info["reference_start"],
        training_series=_model_info["training_series"],
        prediction_stats=_prediction_stats,
    )


@app.get("/model/features")
async def get_required_features():
    """Get list of required input features."""
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    return {
        "required": ["series_id", "ds", "kWh"],
        "optional_temporal": ["hour_of_day", "day_of_year"],  # Auto-computed if not provided
        "optional_calendar": ["day_of_week", "day_type"],
        "optional_weather": [
            "temperature_2m (°C)",
            "cloud_cover (%)",
            "wind_speed_100m (km/h)",
            "weather_code"
        ],
        "deprecated_names": {
            "Wochentag": "day_of_week",
            "Tag_Typ": "day_type",
            "Wetter": "weather_code",
        },
        "minimum_history_hours": _model_info["encoder_length"],
        "prediction_horizon_hours": _model_info["prediction_length"],
        "note": f"Provide at least {_model_info['encoder_length']} hours of historical data for predictions",
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """
    Generate predictions with uncertainty quantiles.

    Requires at least 336 hours (14 days) of historical data.
    Returns 72-hour ahead predictions with quantile bounds.
    """
    global _prediction_stats

    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    start_time = time.time()

    # Validate input length
    min_required = _model_info["encoder_length"]
    if len(request.data) < min_required:
        raise HTTPException(
            status_code=400,
            detail=f"Insufficient data: got {len(request.data)} rows, need at least {min_required}"
        )

    try:
        # Convert to DataFrame
        df = prepare_input_dataframe(request.data)

        # Make predictions with quantiles
        predictions = predict_with_quantiles(
            _model, df, series_id=request.series_id
        )

        latency_ms = (time.time() - start_time) * 1000

        # Update stats
        _prediction_stats["total_requests"] += 1
        _prediction_stats["total_predictions"] += len(predictions)
        _prediction_stats["avg_latency_ms"] = (
            (_prediction_stats["avg_latency_ms"] * (_prediction_stats["total_requests"] - 1) + latency_ms)
            / _prediction_stats["total_requests"]
        )
        _prediction_stats["last_request_time"] = datetime.now().isoformat()

        # Build metadata
        metadata = {
            "input_rows": len(request.data),
            "input_series": list(df["series_id"].unique()),
            "input_date_range": {
                "start": str(df["ds"].min()),
                "end": str(df["ds"].max()),
            },
            "predictions_count": len(predictions),
        }

        if request.include_history:
            metadata["input_data"] = df.to_dict(orient="records")

        return PredictionResponse(
            predictions=predictions,
            metadata=metadata,
            latency_ms=round(latency_ms, 2),
            model_version=_model_info["run_id"],
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/predict/batch")
async def predict_batch(requests: List[PredictionRequest]):
    """
    Batch prediction endpoint for multiple series.

    Processes multiple prediction requests in a single call.
    """
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    results = []
    for req in requests:
        try:
            result = await predict(req)
            results.append({"status": "success", "response": result})
        except HTTPException as e:
            results.append({"status": "error", "detail": e.detail})

    return {"results": results, "total": len(results)}


# ============== Dashboard Endpoints ==============

@app.get("/dashboard/series")
async def get_available_series():
    """Get list of available series for dashboard dropdown."""
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    return {
        "series": _model_info.get("training_series", []),
        "default": _model_info.get("training_series", ["node1_with_weather"])[0],
    }


@app.post("/dashboard/forecast")
async def get_dashboard_forecast(request: PredictionRequest):
    """
    Dashboard-optimized forecast endpoint.

    Returns data structured for Plotly visualization with:
    - Time series for actual vs predicted
    - Uncertainty bands (q10-q90)
    - Summary metrics
    - Anomaly markers
    """
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    start_time = time.time()

    try:
        # Convert to DataFrame
        df = prepare_input_dataframe(request.data)

        # Make predictions
        predictions = predict_with_quantiles(
            _model, df, series_id=request.series_id
        )

        latency_ms = (time.time() - start_time) * 1000

        # Get actuals for comparison (from input data)
        actuals_df = df[["ds", "kWh", "series_id"]].copy()
        actuals_df = actuals_df.rename(columns={"kWh": "actual"})

        # Build dashboard response
        pred_df = pd.DataFrame([p.dict() for p in predictions])

        if len(pred_df) == 0:
            return {"error": "No predictions generated"}

        pred_df["ds"] = pd.to_datetime(pred_df["ds"])

        # Merge actuals where available
        actuals_df["ds"] = pd.to_datetime(actuals_df["ds"])
        merged = pred_df.merge(
            actuals_df[["ds", "actual"]],
            on="ds",
            how="left"
        )

        # Detect anomalies (actual outside prediction interval)
        anomalies = []
        if "q10" in merged.columns and "q90" in merged.columns:
            for _, row in merged.iterrows():
                if pd.notna(row.get("actual")):
                    if row["actual"] < row["q10"]:
                        anomalies.append({
                            "ds": row["ds"].isoformat(),
                            "actual": float(row["actual"]),
                            "predicted": float(row["prediction"]),
                            "type": "below_lower_bound",
                            "deviation_pct": float((row["q10"] - row["actual"]) / row["actual"] * 100),
                        })
                    elif row["actual"] > row["q90"]:
                        anomalies.append({
                            "ds": row["ds"].isoformat(),
                            "actual": float(row["actual"]),
                            "predicted": float(row["prediction"]),
                            "type": "above_upper_bound",
                            "deviation_pct": float((row["actual"] - row["q90"]) / row["actual"] * 100),
                        })

        # Calculate metrics where actuals exist
        eval_subset = merged.dropna(subset=["actual"])
        metrics = {}
        if len(eval_subset) > 0:
            errors = eval_subset["actual"] - eval_subset["prediction"]
            metrics = {
                "mae": float(errors.abs().mean()),
                "rmse": float(np.sqrt((errors ** 2).mean())),
                "mape": float((errors.abs() / eval_subset["actual"].abs() * 100).mean()),
                "coverage_90": float(
                    ((eval_subset["actual"] >= eval_subset["q10"]) &
                     (eval_subset["actual"] <= eval_subset["q90"])).mean() * 100
                ) if "q10" in eval_subset.columns else None,
            }

        # Structure for Plotly
        return {
            # Time series data for plotting
            "chart_data": {
                "timestamps": [ts.isoformat() for ts in merged["ds"]],
                "predictions": merged["prediction"].tolist(),
                "actuals": merged["actual"].tolist(),  # Contains None where no actual
                "q10": merged["q10"].tolist() if "q10" in merged.columns else None,
                "q25": merged["q25"].tolist() if "q25" in merged.columns else None,
                "q75": merged["q75"].tolist() if "q75" in merged.columns else None,
                "q90": merged["q90"].tolist() if "q90" in merged.columns else None,
                "interval_width": merged["prediction_interval_width"].tolist()
                if "prediction_interval_width" in merged.columns else None,
            },

            # Summary statistics
            "summary": {
                "series_id": request.series_id or "all",
                "forecast_start": merged["ds"].min().isoformat(),
                "forecast_end": merged["ds"].max().isoformat(),
                "n_predictions": len(merged),
                "n_actuals": int(merged["actual"].notna().sum()),
                "metrics": metrics,
            },

            # Anomalies for markers
            "anomalies": {
                "count": len(anomalies),
                "items": anomalies[:20],  # Limit to 20
            },

            # Model info
            "model": {
                "run_id": _model_info["run_id"],
                "encoder_length": _model_info["encoder_length"],
                "prediction_length": _model_info["prediction_length"],
            },

            # Performance
            "latency_ms": round(latency_ms, 2),
            "timestamp": datetime.now().isoformat(),
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Dashboard forecast failed: {str(e)}")


@app.get("/dashboard/metrics/history")
async def get_metrics_history():
    """
    Get historical prediction performance metrics.

    Returns aggregated stats for monitoring dashboard.
    """
    return {
        "prediction_stats": _prediction_stats,
        "model_info": {
            "run_id": _model_info.get("run_id"),
            "model_type": _model_info.get("model_type"),
            "encoder_length": _model_info.get("encoder_length"),
            "prediction_length": _model_info.get("prediction_length"),
        },
        "system": {
            "gpu_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "timestamp": datetime.now().isoformat(),
    }

def _run_simulation(series_id: str, step_hours: int, window_index: Optional[int]) -> Dict[str, Any]:
    """
    Same logic as simulate_forecast_step(), but callable from background tasks.
    Returns the same dashboard-ready dict.
    """
    # Load test data
    data_path = PROJECT_ROOT / "dashboard" / "data" / "combined_all_nodes.csv"
    if not data_path.exists():
        raise HTTPException(status_code=404, detail="Test data not found")

    df = pd.read_csv(data_path)
    df["ds"] = pd.to_datetime(df["ds"])

    # Filter to series and only valid kWh rows (no gaps)
    df = df[df["series_id"] == series_id].copy()
    df = df.dropna(subset=["kWh"])  # Remove rows with missing target
    df = df.sort_values("ds").reset_index(drop=True)

    encoder_len = _model_info["encoder_length"]
    pred_len = _model_info["prediction_length"]
    min_length = encoder_len + pred_len

    # Apply train/test split - only iterate through test set
    # Keep encoder_length rows of training data for context
    total_rows = len(df)
    test_size = int(total_rows * TEST_SIZE_RATIO)
    train_size = total_rows - test_size
    # Test forecast starts at train_size; encoder context starts earlier
    test_data_start = max(0, train_size - encoder_len)
    df = df.iloc[test_data_start:].reset_index(drop=True)
    # Track where test period begins within the sliced dataframe
    test_offset = train_size - test_data_start  # index in df where test starts

    # Find continuous segments (no time gaps)
    # Detect gaps > 1 hour and assign segment IDs
    df["time_diff"] = df["ds"].diff()
    df["is_gap"] = df["time_diff"] > pd.Timedelta(hours=1.5)
    df["segment"] = df["is_gap"].cumsum()

    # Find segments long enough for prediction
    segment_lengths = df.groupby("segment").size()
    valid_segments = segment_lengths[segment_lengths >= min_length].index.tolist()

    if not valid_segments:
        raise HTTPException(
            status_code=400,
            detail=f"No continuous data segments with {min_length}+ hours found for {series_id}"
        )

    # Build list of valid window positions across all valid segments
    # Only include windows where the prediction portion falls in the test set
    valid_windows = []
    for seg_id in valid_segments:
        seg_df = df[df["segment"] == seg_id]
        seg_length = len(seg_df)
        # Number of windows in this segment
        n_windows = (seg_length - min_length) // step_hours + 1
        for i in range(n_windows):
            offset = i * step_hours
            # Store the global index in df for this window start
            window_start_idx = seg_df.index[offset]
            # Ensure prediction portion (after encoder) falls in test set
            forecast_start_pos = df.index.get_loc(window_start_idx) + encoder_len
            if forecast_start_pos >= test_offset:
                valid_windows.append(window_start_idx)

    total_windows = len(valid_windows)
    if total_windows == 0:
        raise HTTPException(
            status_code=400,
            detail=f"No valid forecast windows found for {series_id}"
        )

    if window_index is not None:
        # Sequential mode: use window_index to select from valid windows
        window_index = max(0, min(window_index, total_windows - 1))
        start_idx = valid_windows[window_index]
    else:
        # Random mode (backward compatibility)
        import random
        window_index = random.randint(0, total_windows - 1)
        start_idx = valid_windows[window_index]

    # Get window data using iloc with position relative to start_idx
    # Need FULL window (encoder + prediction) for TimeSeriesDataSet
    start_pos = df.index.get_loc(start_idx)
    full_window_df = df.iloc[start_pos : start_pos + encoder_len + pred_len].copy()
    actuals_df = df.iloc[start_pos + encoder_len : start_pos + encoder_len + pred_len].copy()

    # Use data directly with prepare_production_data instead of going through API
    # This preserves column names and formats exactly as in training data
    start_time = time.time()

    # Make predictions using full window (encoder + prediction period)
    predictions = predict_with_quantiles(_model, full_window_df, series_id=series_id)

    latency_ms = (time.time() - start_time) * 1000

    # Build prediction dataframe
    if len(predictions) == 0:
        raise HTTPException(status_code=500, detail="No predictions generated")

    pred_df = pd.DataFrame([p.dict() for p in predictions])
    pred_df["ds"] = pd.to_datetime(pred_df["ds"])

    # Merge with actuals where available
    actuals_df_slim = actuals_df[["ds", "kWh"]].rename(columns={"kWh": "actual"})
    merged = pred_df.merge(actuals_df_slim, on="ds", how="left")

    # Detect anomalies (actual outside prediction interval)
    anomalies = []
    if "q10" in merged.columns and "q90" in merged.columns:
        for _, row in merged.iterrows():
            if pd.notna(row.get("actual")):
                if row["actual"] < row["q10"]:
                    anomalies.append({
                        "ds": row["ds"].isoformat(),
                        "actual": float(row["actual"]),
                        "predicted": float(row["prediction"]),
                        "type": "below_lower_bound",
                    })
                elif row["actual"] > row["q90"]:
                    anomalies.append({
                        "ds": row["ds"].isoformat(),
                        "actual": float(row["actual"]),
                        "predicted": float(row["prediction"]),
                        "type": "above_upper_bound",
                    })

    # Calculate metrics where actuals exist
    eval_subset = merged.dropna(subset=["actual"])
    metrics = {}
    if len(eval_subset) > 0:
        errors = eval_subset["actual"] - eval_subset["prediction"]
        metrics = {
            "mae": float(errors.abs().mean()),
            "rmse": float(np.sqrt((errors ** 2).mean())),
            "mape": float((errors.abs() / eval_subset["actual"].abs() * 100).mean()),
        }

    # Build result structure matching get_dashboard_forecast
    result = {
        "chart_data": {
            "timestamps": [ts.isoformat() for ts in merged["ds"]],
            "predictions": merged["prediction"].tolist(),
            "actuals": merged["actual"].tolist(),
            "q10": merged["q10"].tolist() if "q10" in merged.columns else None,
            "q90": merged["q90"].tolist() if "q90" in merged.columns else None,
        },
        "summary": {
            "series_id": series_id,
            "n_predictions": len(merged),
            "metrics": metrics,
        },
        "anomalies": {
            "count": len(anomalies),
            "items": anomalies[:20],
        },
        "model": {
            "run_id": _model_info["run_id"],
            "encoder_length": encoder_len,
            "prediction_length": pred_len,
        },
        "latency_ms": round(latency_ms, 2),
        "timestamp": datetime.now().isoformat(),
    }

    # Add actuals to response
    actuals_list = []
    for _, row in actuals_df.iterrows():
        actuals_list.append({
            "ds": row["ds"].isoformat(),
            "actual": float(row["kWh"]) if pd.notna(row["kWh"]) else None,
        })

    result["actuals_future"] = actuals_list
    # Extract encoder window info from full_window_df
    encoder_window = full_window_df.iloc[:encoder_len]
    result["simulation_info"] = {
        "history_start": encoder_window["ds"].min().isoformat(),
        "history_end": encoder_window["ds"].max().isoformat(),
        "forecast_start": actuals_df["ds"].min().isoformat() if len(actuals_df) > 0 else None,
        "forecast_end": actuals_df["ds"].max().isoformat() if len(actuals_df) > 0 else None,
    }

    # Add window navigation info for sequential stepping
    result["window_info"] = {
        "current_index": window_index,
        "total_windows": total_windows,
        "step_hours": step_hours,
        "has_previous": window_index > 0,
        "has_next": window_index < total_windows - 1,
    }

    return result

async def _live_loop():
    """
    Update cached forecasts every full hour (wall-clock).
    """
    global _live_cache

    # Initial warm-up immediately
    await _refresh_live_cache()

    while True:
        now = datetime.now(timezone.utc)
        # sleep until next full hour
        next_hour = (now.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1))
        sleep_s = (next_hour - now).total_seconds()
        await asyncio.sleep(max(1.0, sleep_s))

        await _refresh_live_cache()


async def _refresh_live_cache():
    global _live_cache
    async with _live_lock:
        # advance rolling index by 1 "hour step"
        # wrap-around will be handled by server-side window clamp
        next_index = int(_live_cache.get("window_index", 0)) + 1

        series_results = {}
        # generate for all series
        for sid in LIVE_SERIES:
            try:
                res = _run_simulation(series_id=sid, step_hours=_live_cache["step_hours"], window_index=next_index)
                series_results[sid] = res
            except Exception as e:
                series_results[sid] = {"error": f"live simulation failed: {e}"}

        _live_cache["window_index"] = next_index
        _live_cache["generated_at"] = datetime.now(timezone.utc).isoformat()
        _live_cache["series"] = series_results

@app.post("/dashboard/simulate")
async def simulate_forecast_step(
    series_id: str = "node1_with_weather",
    step_hours: int = 24,
    window_index: Optional[int] = None,
):
    """
    Simulate one forecast step using test data.

    Useful for dashboard demo without real-time data.
    Loads test data internally and returns forecast.

    Args:
        series_id: Node identifier (e.g., "node1_with_weather")
        step_hours: Hours between windows when stepping sequentially (default: 24)
        window_index: Optional window position (0 = first window in test set).
                      If None, uses random selection for backward compatibility.

    Returns:
        Dashboard-ready response with chart_data, actuals, and window navigation info.
    """
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        # Load test data
        data_path = PROJECT_ROOT / "dashboard" / "data" / "combined_all_nodes.csv"
        if not data_path.exists():
            raise HTTPException(status_code=404, detail="Test data not found")

        df = pd.read_csv(data_path)
        df["ds"] = pd.to_datetime(df["ds"])

        # Filter to series and only valid kWh rows (no gaps)
        df = df[df["series_id"] == series_id].copy()
        df = df.dropna(subset=["kWh"])  # Remove rows with missing target
        df = df.sort_values("ds").reset_index(drop=True)

        encoder_len = _model_info["encoder_length"]
        pred_len = _model_info["prediction_length"]
        min_length = encoder_len + pred_len

        # Apply train/test split - only iterate through test set
        # Keep encoder_length rows of training data for context
        total_rows = len(df)
        test_size = int(total_rows * TEST_SIZE_RATIO)
        train_size = total_rows - test_size
        # Test forecast starts at train_size; encoder context starts earlier
        test_data_start = max(0, train_size - encoder_len)
        df = df.iloc[test_data_start:].reset_index(drop=True)
        # Track where test period begins within the sliced dataframe
        test_offset = train_size - test_data_start  # index in df where test starts

        # Find continuous segments (no time gaps)
        # Detect gaps > 1 hour and assign segment IDs
        df["time_diff"] = df["ds"].diff()
        df["is_gap"] = df["time_diff"] > pd.Timedelta(hours=1.5)
        df["segment"] = df["is_gap"].cumsum()

        # Find segments long enough for prediction
        segment_lengths = df.groupby("segment").size()
        valid_segments = segment_lengths[segment_lengths >= min_length].index.tolist()

        if not valid_segments:
            raise HTTPException(
                status_code=400,
                detail=f"No continuous data segments with {min_length}+ hours found for {series_id}"
            )

        # Build list of valid window positions across all valid segments
        # Only include windows where the prediction portion falls in the test set
        valid_windows = []
        for seg_id in valid_segments:
            seg_df = df[df["segment"] == seg_id]
            seg_length = len(seg_df)
            # Number of windows in this segment
            n_windows = (seg_length - min_length) // step_hours + 1
            for i in range(n_windows):
                offset = i * step_hours
                # Store the global index in df for this window start
                window_start_idx = seg_df.index[offset]
                # Ensure prediction portion (after encoder) falls in test set
                forecast_start_pos = df.index.get_loc(window_start_idx) + encoder_len
                if forecast_start_pos >= test_offset:
                    valid_windows.append(window_start_idx)

        total_windows = len(valid_windows)
        if total_windows == 0:
            raise HTTPException(
                status_code=400,
                detail=f"No valid forecast windows found for {series_id}"
            )

        if window_index is not None:
            # Sequential mode: use window_index to select from valid windows
            window_index = max(0, min(window_index, total_windows - 1))
            start_idx = valid_windows[window_index]
        else:
            # Random mode (backward compatibility)
            import random
            window_index = random.randint(0, total_windows - 1)
            start_idx = valid_windows[window_index]

        # Get window data using iloc with position relative to start_idx
        # Need FULL window (encoder + prediction) for TimeSeriesDataSet
        start_pos = df.index.get_loc(start_idx)
        full_window_df = df.iloc[start_pos : start_pos + encoder_len + pred_len].copy()
        actuals_df = df.iloc[start_pos + encoder_len : start_pos + encoder_len + pred_len].copy()

        # Use data directly with prepare_production_data instead of going through API
        # This preserves column names and formats exactly as in training data
        start_time = time.time()

        # Make predictions using full window (encoder + prediction period)
        predictions = predict_with_quantiles(_model, full_window_df, series_id=series_id)

        latency_ms = (time.time() - start_time) * 1000

        # Build prediction dataframe
        if len(predictions) == 0:
            raise HTTPException(status_code=500, detail="No predictions generated")

        pred_df = pd.DataFrame([p.dict() for p in predictions])
        pred_df["ds"] = pd.to_datetime(pred_df["ds"])

        # Merge with actuals where available
        actuals_df_slim = actuals_df[["ds", "kWh"]].rename(columns={"kWh": "actual"})
        merged = pred_df.merge(actuals_df_slim, on="ds", how="left")

        # Detect anomalies (actual outside prediction interval)
        anomalies = []
        if "q10" in merged.columns and "q90" in merged.columns:
            for _, row in merged.iterrows():
                if pd.notna(row.get("actual")):
                    if row["actual"] < row["q10"]:
                        anomalies.append({
                            "ds": row["ds"].isoformat(),
                            "actual": float(row["actual"]),
                            "predicted": float(row["prediction"]),
                            "type": "below_lower_bound",
                        })
                    elif row["actual"] > row["q90"]:
                        anomalies.append({
                            "ds": row["ds"].isoformat(),
                            "actual": float(row["actual"]),
                            "predicted": float(row["prediction"]),
                            "type": "above_upper_bound",
                        })

        # Calculate metrics where actuals exist
        eval_subset = merged.dropna(subset=["actual"])
        metrics = {}
        if len(eval_subset) > 0:
            errors = eval_subset["actual"] - eval_subset["prediction"]
            metrics = {
                "mae": float(errors.abs().mean()),
                "rmse": float(np.sqrt((errors ** 2).mean())),
                "mape": float((errors.abs() / eval_subset["actual"].abs() * 100).mean()),
            }

        # Build result structure matching get_dashboard_forecast
        result = {
            "chart_data": {
                "timestamps": [ts.isoformat() for ts in merged["ds"]],
                "predictions": merged["prediction"].tolist(),
                "actuals": merged["actual"].tolist(),
                "q10": merged["q10"].tolist() if "q10" in merged.columns else None,
                "q90": merged["q90"].tolist() if "q90" in merged.columns else None,
            },
            "summary": {
                "series_id": series_id,
                "n_predictions": len(merged),
                "metrics": metrics,
            },
            "anomalies": {
                "count": len(anomalies),
                "items": anomalies[:20],
            },
            "model": {
                "run_id": _model_info["run_id"],
                "encoder_length": encoder_len,
                "prediction_length": pred_len,
            },
            "latency_ms": round(latency_ms, 2),
            "timestamp": datetime.now().isoformat(),
        }

        # Add actuals to response
        actuals_list = []
        for _, row in actuals_df.iterrows():
            actuals_list.append({
                "ds": row["ds"].isoformat(),
                "actual": float(row["kWh"]) if pd.notna(row["kWh"]) else None,
            })

        result["actuals_future"] = actuals_list
        # Extract encoder window info from full_window_df
        encoder_window = full_window_df.iloc[:encoder_len]
        result["simulation_info"] = {
            "history_start": encoder_window["ds"].min().isoformat(),
            "history_end": encoder_window["ds"].max().isoformat(),
            "forecast_start": actuals_df["ds"].min().isoformat() if len(actuals_df) > 0 else None,
            "forecast_end": actuals_df["ds"].max().isoformat() if len(actuals_df) > 0 else None,
        }

        # Add window navigation info for sequential stepping
        result["window_info"] = {
            "current_index": window_index,
            "total_windows": total_windows,
            "step_hours": step_hours,
            "has_previous": window_index > 0,
            "has_next": window_index < total_windows - 1,
        }

        return result

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Simulation failed: {str(e)}")

@app.get("/dashboard/live")
async def get_live_dashboard():
    """
    Returns cached live forecasts for all stations in one response.
    """
    async with _live_lock:
        return {
            "generated_at": _live_cache.get("generated_at"),
            "window_index": _live_cache.get("window_index"),
            "step_hours": _live_cache.get("step_hours"),
            "series": _live_cache.get("series", {}),
        }

# ============== Startup Event ==============

@app.on_event("startup")
async def startup_event():
    """Load model on server startup."""
    import os
    run_id = os.environ.get("TFT_RUN_ID")
    tracking_uri = os.environ.get("TFT_TRACKING_URI")

    if run_id and _model is None:
        print(f"[Startup] Loading model from MLflow run: {run_id}")
        load_model(run_id, tracking_uri)
        print(f"[Startup] Model loaded successfully!")

        global _live_task
        if _model is not None and _live_task is None:
            print("[Startup] Starting live simulation loop (hourly)...")
            _live_task = asyncio.create_task(_live_loop())
    elif _model is None:
        print("[Startup] WARNING: No TFT_RUN_ID environment variable set. Model not loaded.")


# ============== CLI Entrypoint ==============

def main():
    """CLI entrypoint for running the server."""
    import argparse
    import uvicorn
    import os

    parser = argparse.ArgumentParser(description="TFT Inference API Server")
    parser.add_argument("--run-id", required=True, help="MLflow run ID to load model from")
    parser.add_argument("--tracking-uri", default=None, help="MLflow tracking URI")
    parser.add_argument("--host", default="0.0.0.0", help="Server host")
    parser.add_argument("--port", type=int, default=8000, help="Server port")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload for development")

    args = parser.parse_args()

    # Resolve project root so relative artifact paths in mlflow.db work
    project_root = Path(__file__).resolve().parent.parent.parent.parent
    os.chdir(project_root)

    # Set environment variables for the worker process
    os.environ["TFT_RUN_ID"] = args.run_id
    tracking_uri = args.tracking_uri or f"sqlite:///{project_root / 'mlflow.db'}"
    os.environ["TFT_TRACKING_URI"] = tracking_uri

    # Start server - model will be loaded in startup event
    uvicorn.run(
        "timeseries_forecasting.api.inference_server:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )


if __name__ == "__main__":
    main()
