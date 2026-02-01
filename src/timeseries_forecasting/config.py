"""
Configuration for timeseries forecasting pipeline.

All hyperparameters can be overridden via environment variables.
This allows easy experimentation without code changes:

    TFT_HIDDEN_SIZE=64 python -m timeseries_forecasting train --model tft
    TFT_LEARNING_RATE=0.001 TFT_MAX_EPOCHS=100 docker-compose --profile training up training

Environment variable names match the config variable names (e.g., TFT_HIDDEN_SIZE).
"""
import os
from pathlib import Path
import pandas as pd


# =============================================================================
# Environment Variable Helpers
# =============================================================================

def _env_int(key: str, default: int) -> int:
    """Get integer from environment variable with fallback to default."""
    val = os.getenv(key)
    if val is not None:
        try:
            return int(val)
        except ValueError:
            print(f"Warning: Invalid integer for {key}={val}, using default {default}")
    return default


def _env_float(key: str, default: float) -> float:
    """Get float from environment variable with fallback to default."""
    val = os.getenv(key)
    if val is not None:
        try:
            return float(val)
        except ValueError:
            print(f"Warning: Invalid float for {key}={val}, using default {default}")
    return default


def _env_bool(key: str, default: bool) -> bool:
    """Get boolean from environment variable with fallback to default."""
    val = os.getenv(key)
    if val is not None:
        return val.lower() in ('true', '1', 'yes', 'on')
    return default


def _env_str(key: str, default: str) -> str:
    """Get string from environment variable with fallback to default."""
    return os.getenv(key, default)


# =============================================================================
# Path Configuration
# =============================================================================

PACKAGE_ROOT = Path(__file__).resolve().parent
SRC_ROOT = PACKAGE_ROOT.parent  # .../src
PROJECT_ROOT = SRC_ROOT.parent  # .../dsai-grp1

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"


def ensure_directories() -> None:
    """
    Create the data directories under the project root if they do not exist.
    """
    for d in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR]:
        d.mkdir(parents=True, exist_ok=True)


# =============================================================================
# General Settings
# =============================================================================

RANDOM_STATE = _env_int("RANDOM_STATE", 42)

# Global time_idx epoch - MUST remain constant for production consistency
# All datasets (training, validation, test, production) use this fixed origin
TIME_IDX_EPOCH = pd.Timestamp("2019-01-01 00:00:00")

# how much of the data to use for testing
TEST_SIZE_RATIO = _env_float("TEST_SIZE_RATIO", 0.2)  # last 20% of data as test

# forecasting horizon (how many steps ahead we want to forecast)
FORECAST_HORIZON = _env_int("FORECAST_HORIZON", 72)  # e.g. next 72 hours

# =============================================================================
# Baseline Model Settings (ARIMA, ETS)
# =============================================================================

# Gap handling for statistical models (ETS/SARIMA only)
# When True, gaps are filled via linear interpolation to enable seasonal components
BASELINE_INTERPOLATE_GAPS = _env_bool("BASELINE_INTERPOLATE_GAPS", True)

# SARIMA settings
ARIMA_ORDER = (2, 1, 2)
# With interpolation, use simple seasonal AR (1,0,0,24); without it, gaps break seasonality
# Note: (1,0,1,24) has convergence issues; (1,0,0,24) is simpler and works well
ARIMA_SEASONAL_ORDER = (1, 0, 0, 24) if BASELINE_INTERPOLATE_GAPS else (0, 0, 0, 0)

# ETS settings
ETS_TREND = "add"
ETS_SEASONAL = "add" if BASELINE_INTERPOLATE_GAPS else None
ETS_SEASONAL_PERIODS = 24 if BASELINE_INTERPOLATE_GAPS else None

# =============================================================================
# Random Forest Settings
# =============================================================================
# RF settings can be overridden via environment variables:
#   RF_N_ESTIMATORS=500 RF_FAIR_MODE=false python -m timeseries_forecasting train --model rf

RF_LAGS = [1, 2, 3, 24, 25, 26]  # previous hours and same hour previous day
RF_ROLLING_WINDOWS = [8, 24]  # short-term and daily rolling means
RF_N_ESTIMATORS = _env_int("RF_N_ESTIMATORS", 200)

# Random Forest fair comparison settings
# fair_mode=True: excludes lag features for architecture comparison with TFT
# fair_mode=False: uses lag features (standard practice, valid for rolling forecasts)
RF_FAIR_MODE = _env_bool("RF_FAIR_MODE", True)  # Architecture comparison mode
RF_USE_TEMPORAL_FEATURES = _env_bool("RF_USE_TEMPORAL_FEATURES", True)  # hour_of_day, day_of_year
RF_USE_CALENDAR_FEATURES = _env_bool("RF_USE_CALENDAR_FEATURES", True)  # day_of_week, day_type
RF_USE_WEATHER_FEATURES = _env_bool("RF_USE_WEATHER_FEATURES", True)  # temperature, cloud_cover, wind_speed, weather_code

# =============================================================================
# Temporal Fusion Transformer (TFT) Settings
# =============================================================================
# All TFT settings can be overridden via environment variables:
#   TFT_HIDDEN_SIZE=64 python -m timeseries_forecasting train --model tft

TFT_MAX_ENCODER_LENGTH = _env_int("TFT_MAX_ENCODER_LENGTH", 24 * 14)  # 14 days of hourly history
TFT_MAX_PREDICTION_LENGTH = _env_int("TFT_MAX_PREDICTION_LENGTH", FORECAST_HORIZON)  # Use same horizon as other models
TFT_HIDDEN_SIZE = _env_int("TFT_HIDDEN_SIZE", 32)
TFT_ATTENTION_HEAD_SIZE = _env_int("TFT_ATTENTION_HEAD_SIZE", 4)
TFT_DROPOUT = _env_float("TFT_DROPOUT", 0.1)
TFT_HIDDEN_CONTINUOUS_SIZE = _env_int("TFT_HIDDEN_CONTINUOUS_SIZE", 16)
TFT_LEARNING_RATE = _env_float("TFT_LEARNING_RATE", 0.01)
TFT_BATCH_SIZE = _env_int("TFT_BATCH_SIZE", 128)
TFT_MAX_EPOCHS = _env_int("TFT_MAX_EPOCHS", 50)
TFT_PATIENCE = _env_int("TFT_PATIENCE", 10)  # Early stopping patience
TFT_USE_LAG_FEATURES = _env_bool("TFT_USE_LAG_FEATURES", False)  # Lags go to encoder only
TFT_USE_FUTURE_WEATHER = _env_bool("TFT_USE_FUTURE_WEATHER", True)  # Weather forecasts in decoder

# Combined dataset path (output from data_combine.py)
COMBINED_DATA_PATH = PROJECT_ROOT / "dashboard" / "data" / "combined_all_nodes.csv"

# =============================================================================
# Evaluation Settings
# =============================================================================
# Rolling forecast evaluation step size (hours between forecast windows)
# - 24: Daily forecasts (202 windows, faster evaluation)
# - 1: Hourly forecasts (4800+ windows, more samples but slower)
EVALUATION_ROLLING_STEP = _env_int("EVALUATION_ROLLING_STEP", 24)
