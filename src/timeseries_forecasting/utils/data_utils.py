from pathlib import Path
from typing import Tuple, Union
from typing import Iterable, Optional, Tuple
import pandas as pd


def load_csv_to_df(
    path: str | Path,
    parse_dates: Optional[Iterable[str]] = None,
    index_col: Optional[str] = None,
    **read_csv_kwargs,
) -> pd.DataFrame:

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if path.suffix.lower() != ".csv":
        raise ValueError(f"Expected a .csv file, got: {path.suffix} ({path})")

    df = pd.read_csv(path, parse_dates=parse_dates, **read_csv_kwargs)

    if index_col is not None:
        if index_col not in df.columns:
            raise KeyError(
                f"Index column '{index_col}' not found in columns: {df.columns.tolist()}"
            )
        df = df.set_index(index_col)

    return df


def load_time_series(
    path: Union[str, Path],
    time_col: Optional[str] = None,
    value_col: Optional[str] = None,
    freq: str = "h",
    outlier_threshold: Optional[float] = 500.0,
) -> pd.Series:
    """
    Load a time series from CSV file.

    Args:
        path: Path to CSV file
        time_col: Name of the datetime column (auto-detected if None)
        value_col: Name of the value column (auto-detected if None)
        freq: Frequency for reindexing (default: hourly)
        outlier_threshold: Values above this threshold are replaced with NaN.
            Set to None to disable outlier filtering. Default: 500.0
            (consistent with data_combine.py preprocessing)

    Returns:
        pd.Series with datetime index
    """
    path = Path(path)
    df = pd.read_csv(path)

    # --- Infer time column if not provided ---
    if time_col is None:
        # prefer columns with 'date' or 'time' in the name
        candidates = [
            c for c in df.columns if "date" in c.lower() or "time" in c.lower()
        ]
        if len(candidates) == 0:
            # fallback: just take the first column
            time_col = df.columns[0]
        else:
            time_col = candidates[0]

    # --- Infer value column if not provided ---
    if value_col is None:
        # prefer the first numeric column that is not the time column
        for c in df.columns:
            if c == time_col:
                continue
            if pd.api.types.is_numeric_dtype(df[c]):
                value_col = c
                break
        # fallback: second column
        if value_col is None and len(df.columns) > 1:
            value_col = df.columns[1]

    if value_col is None:
        raise ValueError(
            "Could not infer value column from CSV; please specify value_col."
        )

    # --- Parse datetime explicitly ---
    df[time_col] = pd.to_datetime(
        df[time_col],
        errors="coerce",  # invalid strings -> NaT
    )
    df = df.dropna(subset=[time_col])  # drop any rows where datetime parsing failed

    # sort and set index
    df = df.sort_values(time_col)
    df.set_index(time_col, inplace=True)

    # ensure numeric type
    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
    df = df.dropna(subset=[value_col])

    # Filter outliers (consistent with data_combine.py preprocessing)
    if outlier_threshold is not None:
        outlier_mask = df[value_col] > outlier_threshold
        n_outliers = outlier_mask.sum()
        if n_outliers > 0:
            df.loc[outlier_mask, value_col] = float("nan")
            print(f"Replaced {n_outliers} outliers (>{outlier_threshold}) with NaN")

    # return as series with fixed frequency (hourly)
    series = df[value_col].asfreq(freq)
    return series


def train_test_split_series(
    series: pd.Series, test_size: Union[int, float], dropna: bool = True
) -> Tuple[pd.Series, pd.Series]:
    """
    Time-based train/test split.

    Args:
        series: Time series to split
        test_size: If float, ratio (0 < test_size < 1). If int, number of observations.
        dropna: If True, drop NaN values from both train and test sets.
            This is required for models like ETS that can't handle missing values.
            Default: True.

    Returns:
        Tuple of (train, test) series
    """
    n = len(series)
    if isinstance(test_size, float):
        test_len = int(n * test_size)
    else:
        test_len = int(test_size)

    train = series.iloc[:-test_len]
    test = series.iloc[-test_len:]

    if dropna:
        train = train.dropna()
        test = test.dropna()

    return train, test


def get_file_hash(file_path: Path) -> str:
    """
    Compute md5 hash of a file for data versioning.
    """
    import hashlib

    md5 = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            md5.update(chunk)
    return md5.hexdigest()


def load_combined_dataset(path: Union[str, Path]) -> pd.DataFrame:
    """
    Load the combined multi-series dataset for TFT training.

    Args:
        path: Path to combined_all_nodes.csv

    Returns:
        DataFrame with columns: series_id, ds, time_idx, segment_id, kWh, covariates
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Combined dataset not found: {path}")

    df = pd.read_csv(path)

    # Parse datetime
    df["ds"] = pd.to_datetime(df["ds"], errors="coerce")

    # Ensure required columns exist
    required_cols = ["series_id", "ds", "time_idx", "kWh"]
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    return df


def extract_series_from_combined(
    df: pd.DataFrame,
    series_id: str,
    test_size_ratio: float = 0.2,
) -> dict:
    """
    Extract a single series from the combined dataset for baseline models.

    This ensures baseline models (ARIMA, ETS, RF) use the same preprocessed data
    as TFT: same outlier handling, same segment filtering, same train/test splits.

    Args:
        df: Combined dataset from load_combined_dataset()
        series_id: Which series to extract (e.g., "node3_with_weather")
        test_size_ratio: Fraction of data for test set (default: 0.2)

    Returns:
        Dict with:
            - train: pd.Series of training data (kWh with datetime index)
            - test: pd.Series of test data
            - train_size, test_size: int counts
            - features_used: list of feature names
            - val_cutoff_idx, test_cutoff_idx: time_idx boundaries
            - series_df: Full DataFrame for this series (for RF features)
    """
    # Filter for this series
    series_df = df[df["series_id"] == series_id].copy()

    if len(series_df) == 0:
        raise ValueError(f"No data found for series_id: {series_id}")

    # Drop rows with NaN kWh (gaps/outliers already handled by data_combine.py)
    series_df = series_df.dropna(subset=["kWh"])

    # Sort by time
    series_df = series_df.sort_values("ds").reset_index(drop=True)

    # Calculate split indices using time_idx (consistent with TFT)
    n = len(series_df)
    test_len = int(n * test_size_ratio)
    val_len = int(n * test_size_ratio)  # Same size as test

    # Get cutoff indices
    test_cutoff_idx = series_df.iloc[-test_len]["time_idx"]
    val_cutoff_idx = series_df.iloc[-(test_len + val_len)]["time_idx"]

    # Split data
    train_df = series_df[series_df["time_idx"] < val_cutoff_idx]
    test_df = series_df[series_df["time_idx"] >= test_cutoff_idx]

    # Extract kWh series with datetime index
    train_series = train_df.set_index("ds")["kWh"]
    test_series = test_df.set_index("ds")["kWh"]

    # Get feature columns (for RF)
    feature_cols = [
        c for c in series_df.columns
        if c not in ["series_id", "ds", "time_idx", "segment_id", "kWh"]
    ]

    return {
        "train": train_series,
        "test": test_series,
        "train_size": len(train_series),
        "test_size": len(test_series),
        "features_used": feature_cols,
        "val_cutoff_idx": val_cutoff_idx,
        "test_cutoff_idx": test_cutoff_idx,
        "series_df": series_df,
    }


def interpolate_series_gaps(series: pd.Series, freq: str = "h") -> pd.Series:
    """
    Fill gaps in time series via linear interpolation.

    Used by statistical models (ETS/SARIMA) to enable seasonal components.
    Creates continuous hourly index and interpolates missing values.

    Args:
        series: Time series with DatetimeIndex (may have gaps)
        freq: Frequency for reindexing (default 'h' for hourly)

    Returns:
        Series with continuous index and interpolated values
    """
    if series.empty:
        return series

    # Create continuous index
    continuous_idx = pd.date_range(
        start=series.index.min(),
        end=series.index.max(),
        freq=freq,
    )

    # Reindex and interpolate
    interpolated = series.reindex(continuous_idx).interpolate(method="time")

    # Set frequency on index for statsmodels
    interpolated.index.freq = freq

    return interpolated


def prepare_production_data(
    df_prod: pd.DataFrame,
    series_id_col: str = "series_id",
    timestamp_col: str = "ds",
    target_col: str = "kWh",
) -> pd.DataFrame:
    """
    Prepare production data for TFT inference with consistent time_idx calculation.

    This function ensures production data uses the same preprocessing as training data:
    - Converts timestamps to time_idx using the global TIME_IDX_EPOCH
    - Creates segment_id for continuous observed spans
    - Creates group_id for TFT windowing

    Args:
        df_prod: Raw production DataFrame with at minimum: series_id, ds (timestamp), kWh
        series_id_col: Name of the series identifier column
        timestamp_col: Name of the timestamp column
        target_col: Name of the target variable column

    Returns:
        Processed DataFrame ready for TFT.predict() with columns:
        series_id, ds, time_idx, segment_id, group_id, kWh, [covariates]

    Example:
        >>> # Load production data from API/database
        >>> df_live = pd.DataFrame({
        ...     'series_id': ['node1_with_weather', 'node1_with_weather'],
        ...     'ds': ['2026-01-14 10:00:00', '2026-01-14 11:00:00'],
        ...     'kWh': [120.5, 125.3],
        ...     'temperature_2m (°C)': [15.2, 16.1],
        ... })
        >>> df_prepared = prepare_production_data(df_live)
        >>> # df_prepared now has time_idx, segment_id, group_id for TFT
    """
    import numpy as np
    from timeseries_forecasting.config import TIME_IDX_EPOCH

    df = df_prod.copy()

    # Rename columns to standard names if different
    if series_id_col != "series_id":
        df = df.rename(columns={series_id_col: "series_id"})
    if timestamp_col != "ds":
        df = df.rename(columns={timestamp_col: "ds"})
    if target_col != "kWh":
        df = df.rename(columns={target_col: "kWh"})

    # Parse datetime
    df["ds"] = pd.to_datetime(df["ds"], errors="coerce")

    # Drop rows with invalid timestamps
    if df["ds"].isna().any():
        n_invalid = df["ds"].isna().sum()
        print(f"Warning: Dropping {n_invalid} rows with invalid timestamps")
        df = df.dropna(subset=["ds"])

    # Drop rows with missing kWh (gap periods in the dataset)
    # This matches training preprocessing behavior
    if df["kWh"].isna().any():
        n_nan_kwh = df["kWh"].isna().sum()
        print(f"Dropping {n_nan_kwh} rows with NaN kWh (gap periods)")
        df = df.dropna(subset=["kWh"]).copy()

    # Create time_idx using the SAME epoch as training data
    df["time_idx"] = ((df["ds"] - TIME_IDX_EPOCH) / pd.Timedelta(hours=1)).astype(int)

    # Add temporal features (matching data_combine.py)
    df["hour_of_day"] = df["ds"].dt.hour           # [0-23]
    df["day_of_year"] = df["ds"].dt.dayofyear      # [1-366]

    # Sort by series and time
    df = df.sort_values(["series_id", "ds"]).reset_index(drop=True)

    # Detect gaps and assign segment_id per series (matching tft_model.py)
    def assign_segments(group_df: pd.DataFrame) -> pd.DataFrame:
        group_df = group_df.sort_values("ds").copy()
        time_diff = group_df["ds"].diff()
        # New segment when gap > 1 hour (tolerance for slight irregularities)
        is_gap = time_diff > pd.Timedelta(hours=1.5)
        group_df["segment_id"] = is_gap.cumsum()
        return group_df

    df = df.groupby("series_id", group_keys=False).apply(assign_segments)

    # Create group_id (series_id + segment_id)
    # This is required by TFT to prevent windows from crossing gaps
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
            df[col] = df[col].astype(int).astype(str)

    # Sort by group_id and time_idx
    df = df.sort_values(["group_id", "time_idx"]).reset_index(drop=True)

    return df
