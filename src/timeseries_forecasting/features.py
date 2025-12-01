from typing import List, Tuple
import pandas as pd
import numpy as np


def make_supervised_features(
    series: pd.Series, lags: List[int], rolling_windows: List[int]
) -> pd.DataFrame:
    """
    Create a feature DataFrame from a univariate series with:
      - lag features
      - rolling mean features
    Target (y) is the original series (aligned).

    Result columns:
        y, lag_1, ..., rollmean_3, ...
    """
    df = pd.DataFrame({"y": series})

    # lag features
    for lag in lags:
        df[f"lag_{lag}"] = series.shift(lag)

    # rolling mean features
    for window in rolling_windows:
        df[f"rollmean_{window}"] = series.shift(1).rolling(window=window).mean()

    df = df.dropna()
    return df


def build_rf_train_test(
    series: pd.Series,
    lags: List[int],
    rolling_windows: List[int],
    test_size_ratio: float,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Build feature matrices and split them into train and test sets
    based on the time order of the original series.
    """
    df_features = make_supervised_features(series, lags, rolling_windows)

    n = len(df_features)
    test_len = int(n * test_size_ratio)

    train_df = df_features.iloc[:-test_len]
    test_df = df_features.iloc[-test_len:]

    X_train = train_df.drop(columns=["y"])
    y_train = train_df["y"]

    X_test = test_df.drop(columns=["y"])
    y_test = test_df["y"]

    return X_train, X_test, y_train, y_test
