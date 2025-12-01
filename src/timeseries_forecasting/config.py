from pathlib import Path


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


# how much of the data to use for testing
TEST_SIZE_RATIO = 0.2  # last 20% of data as test

# forecasting horizon (how many steps ahead we want to forecast)
FORECAST_HORIZON = 24  # e.g. next 24 hours

# SARIMA settings (tweak as needed)
ARIMA_ORDER = (2, 1, 2)
ARIMA_SEASONAL_ORDER = (1, 0, 1, 24)  # daily seasonality for hourly data

# ETS settings
ETS_TREND = "add"
ETS_SEASONAL = None
ETS_SEASONAL_PERIODS = None

# Random Forest feature config
RF_LAGS = [1, 2, 3, 24, 25, 26]  # previous hours and same hour previous day
RF_ROLLING_WINDOWS = [3, 24]  # short-term and daily rolling means
RF_N_ESTIMATORS = 200
RF_RANDOM_STATE = 42
