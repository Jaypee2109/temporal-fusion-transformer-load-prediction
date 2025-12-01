from timeseries_forecasting.analysis.eda import run_eda_pipeline

from timeseries_forecasting.config import (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
)


if __name__ == "__main__":

    csv_path = RAW_DATA_DIR / "kWh_per_hour_node1.csv"

    run_eda_pipeline(csv_path, timestamp_col="Date_Time", value_col="kWh")
