#!/usr/bin/env python3
import os
import sys
import json
import pandas as pd
import numpy as np
from pathlib import Path

# Add src to path to import config
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from timeseries_forecasting.config import TIME_IDX_EPOCH

EXPECTED_COLS = [
    "Date_Time",
    "kWh",
    "lag_1h",
    "lag_24h",
    "lag_168h",
    "roll_mean_3h",
    "roll_mean_6h",
    "roll_mean_24h",
    "roll_mean_168h",
    "Wochentag",
    "Tag_Typ",
    "temperature_2m (°C)",
    "cloud_cover (%)",
    "wind_speed_100m (km/h)",
    "Wetter",
]

# Rename German columns to English
COLUMN_RENAME = {
    "Wochentag": "day_of_week",
    "Tag_Typ": "day_type",
    "Wetter": "weather_code",
}

ENGINEERED_COLS = [
    "lag_1h",
    "lag_24h",
    "lag_168h",
    "roll_mean_3h",
    "roll_mean_6h",
    "roll_mean_24h",
    "roll_mean_168h",
]

# Temporal features extracted from timestamp
# Fourier encoding preserves cyclicity (hour 23 ≈ hour 0, day 365 ≈ day 1)
# Raw hour_of_day, day_of_year, month dropped - Fourier is sufficient
# is_weekend dropped (redundant with day_type categorical)
TEMPORAL_COLS = [
    "hour_sin",  # Fourier encoding for daily cycle
    "hour_cos",  # Fourier encoding for daily cycle
    "day_sin",  # Fourier encoding for annual cycle
    "day_cos",  # Fourier encoding for annual cycle
]


WEATHER_COLS = [
    "temperature_2m (°C)",
    "cloud_cover (%)",
    "wind_speed_100m (km/h)",
    "weather_code",  # Renamed from "Wetter"
]


def safe_to_records(df: pd.DataFrame, n: int = 10):
    """Convert a small DF to JSON-serializable records."""
    if df is None or df.empty:
        return []
    out = df.head(n).copy()
    for c in out.columns:
        if np.issubdtype(out[c].dtype, np.datetime64):
            out[c] = out[c].astype(str)
    return out.to_dict(orient="records")


def missing_blocks(df: pd.DataFrame, ts_col: str = "ds", value_col: str = "kWh"):
    """
    Return contiguous blocks where value_col is NaN.
    Assumes hourly, regular index after reindexing.
    """
    g = df.sort_values(ts_col).reset_index(drop=True)
    is_missing = g[value_col].isna()

    blocks = []
    if not is_missing.any():
        return pd.DataFrame(blocks)

    # identify transitions
    start_idx = np.where(is_missing & ~is_missing.shift(1, fill_value=False))[0]
    end_idx = np.where(is_missing & ~is_missing.shift(-1, fill_value=False))[0]

    for s, e in zip(start_idx, end_idx):
        start_ts = g.loc[s, ts_col]
        end_ts = g.loc[e, ts_col]
        hours = int((end_ts - start_ts) / pd.Timedelta(hours=1)) + 1
        blocks.append(
            {
                "start": start_ts,
                "end": end_ts,
                "hours": hours,
            }
        )
    return pd.DataFrame(blocks)


def recompute_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Recompute lags/rolling means from kWh AFTER reindexing.
    This prevents features from "jumping" across gaps.
    """
    df = df.sort_values("ds").copy()

    # Lags
    df["lag_1h"] = df["kWh"].shift(1)
    df["lag_24h"] = df["kWh"].shift(24)
    df["lag_168h"] = df["kWh"].shift(168)

    # Rolling means (require full window; otherwise NaN)
    df["roll_mean_3h"] = df["kWh"].rolling(window=3, min_periods=3).mean()
    df["roll_mean_6h"] = df["kWh"].rolling(window=6, min_periods=6).mean()
    df["roll_mean_24h"] = df["kWh"].rolling(window=24, min_periods=24).mean()
    df["roll_mean_168h"] = df["kWh"].rolling(window=168, min_periods=168).mean()

    return df


def add_observed_segments(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add segment_id for continuous spans of *observed* kWh (non-NaN).
    segment_id is NaN on missing rows.
    """
    df = df.sort_values("ds").copy()
    observed = df["kWh"].notna()

    starts = observed & ~observed.shift(1, fill_value=False)
    seg_num = starts.cumsum()

    df["segment_id"] = np.where(observed, seg_num.astype(int), np.nan)
    return df


def segment_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Compute lengths of observed segments."""
    if "segment_id" not in df.columns:
        return pd.DataFrame([])
    g = df.dropna(subset=["segment_id"]).copy()
    if g.empty:
        return pd.DataFrame([])
    g["segment_id"] = g["segment_id"].astype(int)

    stats = (
        g.groupby("segment_id")
        .agg(start=("ds", "min"), end=("ds", "max"), hours=("ds", "count"))
        .reset_index()
        .sort_values("segment_id")
    )
    return stats


def filter_small_segments(
    df: pd.DataFrame, min_hours: int
) -> tuple[pd.DataFrame, dict]:
    """
    Filter out segments shorter than min_hours.
    This ensures all models (TFT, RF, ARIMA) see the same cleaned data.

    Args:
        df: DataFrame with segment_id column
        min_hours: Minimum segment length in hours

    Returns:
        Filtered DataFrame and stats dict
    """
    if "segment_id" not in df.columns or min_hours <= 0:
        return df, {"filtered": False}

    # Get segment lengths (only for observed rows)
    observed = df.dropna(subset=["segment_id"]).copy()
    if observed.empty:
        return df, {"filtered": False}

    observed["segment_id"] = observed["segment_id"].astype(int)
    seg_lengths = observed.groupby("segment_id")["ds"].count()

    # Identify segments to keep
    valid_segments = seg_lengths[seg_lengths >= min_hours].index.tolist()
    removed_segments = seg_lengths[seg_lengths < min_hours]

    # Filter: keep rows where segment_id is valid OR segment_id is NaN (missing kWh rows)
    # Actually, for fair comparison we should drop entire small segments including their gaps
    df_filtered = df[
        df["segment_id"].isna()  # Keep gap rows (will be handled by models)
        | df["segment_id"].astype(float).isin(valid_segments)
    ].copy()

    stats = {
        "filtered": True,
        "min_hours": min_hours,
        "segments_before": len(seg_lengths),
        "segments_after": len(valid_segments),
        "segments_removed": len(removed_segments),
        "removed_segment_hours": (
            removed_segments.to_dict() if len(removed_segments) > 0 else {}
        ),
        "rows_before": len(df),
        "rows_after": len(df_filtered),
    }

    return df_filtered, stats


def read_and_prepare_one(
    path: str,
    outlier_threshold: float,
    engineered_mode: str,
    fill_weather: str,
) -> tuple[pd.DataFrame, dict]:
    """
    Load one CSV, reindex to full hourly timeline, replace outliers with NaN,
    and recompute or drop engineered features.
    """
    name = os.path.splitext(os.path.basename(path))[0]  # e.g. node1_with_weather
    df = pd.read_csv(path)

    # Basic schema validation
    cols = list(df.columns)
    if cols != EXPECTED_COLS:
        missing = [c for c in EXPECTED_COLS if c not in cols]
        extra = [c for c in cols if c not in EXPECTED_COLS]
        raise ValueError(
            f"{path}: columns differ from expected.\n"
            f"Missing: {missing}\nExtra: {extra}\nGot: {cols}"
        )

    # Parse datetime
    df["ds"] = pd.to_datetime(df["Date_Time"], errors="coerce")
    bad = int(df["ds"].isna().sum())
    if bad:
        raise ValueError(f"{path}: {bad} rows have invalid Date_Time parsing.")

    # Drop raw time col
    df = df.drop(columns=["Date_Time"])

    # Rename German columns to English
    df = df.rename(columns=COLUMN_RENAME)

    # Add series_id
    df["series_id"] = name

    # Sort and de-dup (defensive)
    df = (
        df.sort_values("ds")
        .drop_duplicates(subset=["ds"], keep="first")
        .reset_index(drop=True)
    )

    # Replace outliers with NaN in kWh
    outliers = df["kWh"] > outlier_threshold
    outlier_count = int(outliers.sum())
    if outlier_count:
        df.loc[outliers, "kWh"] = np.nan

    # Reindex to complete hourly timeline
    start = df["ds"].min()
    end = df["ds"].max()
    full_idx = pd.date_range(start=start, end=end, freq="h")

    df = df.set_index("ds").reindex(full_idx)
    df.index.name = "ds"
    df = df.reset_index()

    # Restore constant series_id on new rows
    df["series_id"] = name

    # Optional: fill weather covariates (NOT kWh)
    # Default is "none" to keep missingness explicit.
    if fill_weather != "none":
        if fill_weather == "ffill":
            df[WEATHER_COLS] = df[WEATHER_COLS].ffill()
        elif fill_weather == "interpolate":
            # numeric cols interpolate; categorical (weather_code) will remain NaN unless ffilled
            numeric_weather = [c for c in WEATHER_COLS if c != "weather_code"]
            df[numeric_weather] = df[numeric_weather].interpolate(
                limit_direction="both"
            )
            df["weather_code"] = df["weather_code"].ffill()
        else:
            raise ValueError(f"Unknown fill_weather={fill_weather}")

    # Recompute or drop engineered features
    if engineered_mode == "drop":
        df = df.drop(
            columns=[c for c in ENGINEERED_COLS if c in df.columns], errors="ignore"
        )
    elif engineered_mode == "recompute":
        # Remove existing engineered cols first to avoid accidental retention
        df = df.drop(
            columns=[c for c in ENGINEERED_COLS if c in df.columns], errors="ignore"
        )
        df = recompute_engineered_features(df)
    elif engineered_mode == "keep_original":
        # Keep as-is (not recommended if you have gaps), but still reindexed; values in engineered columns
        # are NaN on newly inserted rows; original values remain where present.
        pass
    else:
        raise ValueError(f"Unknown engineered_mode={engineered_mode}")

    # Create time_idx as hours since fixed epoch (production-safe)
    # Using a global origin ensures time_idx is consistent across training and production
    df = df.sort_values("ds").reset_index(drop=True)
    df["time_idx"] = ((df["ds"] - TIME_IDX_EPOCH) / pd.Timedelta(hours=1)).astype(int)

    # Temporal features: raw integers for RF, Fourier for TFT
    # RF uses hour_of_day/day_of_year directly (tree splits handle discontinuity)
    # TFT uses Fourier encoding (preserves cyclicity: hour 23 ≈ hour 0)
    df["hour_of_day"] = df["ds"].dt.hour  # [0-23] for RF
    df["day_of_year"] = df["ds"].dt.dayofyear  # [1-366] for RF
    df["hour_sin"] = np.sin(2 * np.pi * df["hour_of_day"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour_of_day"] / 24)
    df["day_sin"] = np.sin(2 * np.pi * df["day_of_year"] / 365)
    df["day_cos"] = np.cos(2 * np.pi * df["day_of_year"] / 365)

    # Add segment_id for continuous observed kWh spans
    df = add_observed_segments(df)
    seg = segment_stats(df)

    # Missing blocks of kWh (gaps + outlier-induced NaNs)
    miss_blocks = missing_blocks(df, ts_col="ds", value_col="kWh")

    # Build per-file report
    rep = {
        "rows_after_reindex": int(len(df)),
        "ds_min": str(df["ds"].min()),
        "ds_max": str(df["ds"].max()),
        "missing_kWh_rows": int(df["kWh"].isna().sum()),
        "missing_blocks_count": int(len(miss_blocks)),
        "missing_blocks_examples": safe_to_records(miss_blocks, n=10),
        "outlier_threshold": float(outlier_threshold),
        "outliers_replaced_count": int(outlier_count),
        "engineered_mode": engineered_mode,
        "fill_weather": fill_weather,
        "segment_count": int(seg["segment_id"].nunique()) if not seg.empty else 0,
        "segment_examples": safe_to_records(seg, n=10),
    }

    return df, rep


def main(
    inputs,
    out_csv,
    out_report_json,
    outlier_threshold,
    engineered_mode,
    fill_weather,
    min_segment_hours: int = 0,
):
    """
    Args:
        min_segment_hours: Minimum segment length in hours. Segments shorter than this
            are removed to ensure all models see clean data. Set to 0 to disable.
            Recommended: 168 (1 week) or 612 (≈25 days for TFT encoder+decoder).
    """
    report = {"files": {}, "global": {}}
    frames = []

    for path in inputs:
        df, rep = read_and_prepare_one(
            path=path,
            outlier_threshold=outlier_threshold,
            engineered_mode=engineered_mode,
            fill_weather=fill_weather,
        )
        name = os.path.splitext(os.path.basename(path))[0]

        # Filter small segments per series (before combining)
        if min_segment_hours > 0:
            df, filter_stats = filter_small_segments(df, min_segment_hours)
            rep["segment_filter"] = filter_stats
            print(
                f"  [{name}] Filtered segments: {filter_stats['segments_before']} -> {filter_stats['segments_after']}"
            )

        report["files"][name] = rep
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)

    # Reorder columns - put identifiers and temporal features first
    first = [
        "series_id",
        "ds",
        "time_idx",
        "segment_id",
        "kWh",
        "hour_of_day",
        "day_of_year",
    ]
    rest = [c for c in combined.columns if c not in first]
    combined = (
        combined[first + rest].sort_values(["series_id", "ds"]).reset_index(drop=True)
    )

    report["global"] = {
        "total_rows": int(len(combined)),
        "series_ids": sorted(combined["series_id"].unique().tolist()),
        "columns": combined.columns.tolist(),
        "total_missing_kWh_rows": int(combined["kWh"].isna().sum()),
        "engineered_mode": engineered_mode,
        "fill_weather": fill_weather,
        "outlier_threshold": float(outlier_threshold),
        "min_segment_hours": min_segment_hours,
    }

    combined.to_csv(out_csv, index=False)
    with open(out_report_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"[OK] Wrote combined CSV: {out_csv}")
    print(f"[OK] Wrote QA report:   {out_report_json}")


if __name__ == "__main__":
    # Configuration
    inputs = [
        str(SCRIPT_DIR / "data" / "node1_with_weather.csv"),
        str(SCRIPT_DIR / "data" / "node2_with_weather.csv"),
        str(SCRIPT_DIR / "data" / "node3_with_weather.csv"),
    ]
    out_csv = str(SCRIPT_DIR / "data" / "combined_all_nodes.csv")
    out_report = str(SCRIPT_DIR / "data" / "qa_report.json")

    outlier_threshold = 500.0
    engineered_mode = "recompute"  # Options: "recompute", "drop", "keep_original"
    fill_weather = "none"  # Options: "none", "ffill", "interpolate"

    # Minimum segment length in hours. Set to 0 to disable filtering.
    # 168 = 1 week (conservative), 612 = ~25 days (aggressive, matches TFT encoder+decoder)
    min_segment_hours = 168  # Filter out segments shorter than 1 week

    # Run
    main(
        inputs=inputs,
        out_csv=out_csv,
        out_report_json=out_report,
        outlier_threshold=outlier_threshold,
        engineered_mode=engineered_mode,
        fill_weather=fill_weather,
        min_segment_hours=min_segment_hours,
    )
