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
) -> pd.Series:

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

    # return as series with fixed frequency (hourly)
    series = df[value_col].asfreq(freq)
    return series


def train_test_split_series(
    series: pd.Series, test_size: Union[int, float]
) -> Tuple[pd.Series, pd.Series]:
    """
    Time-based train/test split.

    test_size:
        - if float, treated as ratio (0 < test_size < 1)
        - if int, treated as number of observations in the test set
    """
    n = len(series)
    if isinstance(test_size, float):
        test_len = int(n * test_size)
    else:
        test_len = int(test_size)

    train = series.iloc[:-test_len]
    test = series.iloc[-test_len:]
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
