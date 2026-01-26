from pathlib import Path
import pandas as pd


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


RANDOM_STATE = 42

# Global time_idx epoch - MUST remain constant for production consistency
# All datasets (training, validation, test, production) use this fixed origin
TIME_IDX_EPOCH = pd.Timestamp("2019-01-01 00:00:00")

# how much of the data to use for testing
TEST_SIZE_RATIO = 0.2  # last 20% of data as test

# forecasting horizon (how many steps ahead we want to forecast)
FORECAST_HORIZON = 72  # e.g. next 72 hours

# Gap handling for statistical models (ETS/SARIMA only)
# When True, gaps are filled via linear interpolation to enable seasonal components
BASELINE_INTERPOLATE_GAPS = True

# SARIMA settings
ARIMA_ORDER = (2, 1, 2)
# With interpolation, use simple seasonal AR (1,0,0,24); without it, gaps break seasonality
# Note: (1,0,1,24) has convergence issues; (1,0,0,24) is simpler and works well
ARIMA_SEASONAL_ORDER = (1, 0, 0, 24) if BASELINE_INTERPOLATE_GAPS else (0, 0, 0, 0)

# ETS settings
ETS_TREND = "add"
ETS_SEASONAL = "add" if BASELINE_INTERPOLATE_GAPS else None
ETS_SEASONAL_PERIODS = 24 if BASELINE_INTERPOLATE_GAPS else None

# Random Forest feature config
RF_LAGS = [1, 2, 3, 24, 25, 26]  # previous hours and same hour previous day
RF_ROLLING_WINDOWS = [8, 24]  # short-term and daily rolling means
RF_N_ESTIMATORS = 200

# Random Forest fair comparison settings
# fair_mode=True: excludes lag features for architecture comparison with TFT
# fair_mode=False: uses lag features (standard practice, valid for rolling forecasts)
RF_FAIR_MODE = True  # Architecture comparison mode (set False for production performance)
RF_USE_TEMPORAL_FEATURES = True  # hour_of_day, day_of_year
RF_USE_CALENDAR_FEATURES = True  # day_of_week, day_type
RF_USE_WEATHER_FEATURES = True  # temperature, cloud_cover, wind_speed, weather_code

# Temporal Fusion Transformer (TFT) settings
TFT_MAX_ENCODER_LENGTH = 24 * 14  # 14 days of hourly history
TFT_MAX_PREDICTION_LENGTH = FORECAST_HORIZON  # Use same horizon as other models
TFT_HIDDEN_SIZE = 32
TFT_ATTENTION_HEAD_SIZE = 4
TFT_DROPOUT = 0.1
TFT_HIDDEN_CONTINUOUS_SIZE = 16
TFT_LEARNING_RATE = 0.01
TFT_BATCH_SIZE = 128
TFT_MAX_EPOCHS = 50
TFT_PATIENCE = 10  # Early stopping patience
TFT_USE_LAG_FEATURES = False  # Lags go to encoder only (decoder can't use future values)
TFT_USE_FUTURE_WEATHER = (
    True  # Use weather forecasts in decoder (realistic for production)
)

# Combined dataset path (output from data_combine.py)
COMBINED_DATA_PATH = PROJECT_ROOT / "dashboard" / "data" / "combined_all_nodes.csv"
