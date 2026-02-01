#!/usr/bin/env python3
"""
Data Preparation CLI for Energy Load Forecasting.

This script prepares raw energy consumption data for model training by:
- Validating input schema
- Handling missing values and outliers
- Reindexing to complete hourly timeline
- Computing temporal features (Fourier encoding)
- Optionally recomputing lag/rolling features
- Filtering short data segments
- Combining multiple series into a single dataset

Usage:
    # Prepare a single file
    python -m timeseries_forecasting.prepare_data input.csv -o prepared.csv

    # Prepare multiple files (combined into one dataset)
    python -m timeseries_forecasting.prepare_data node1.csv node2.csv -o combined.csv

    # With custom settings
    python -m timeseries_forecasting.prepare_data input.csv -o prepared.csv \
        --outlier-threshold 500 \
        --min-segment-hours 168 \
        --fill-weather interpolate

Docker:
    docker-compose run --rm training python -m timeseries_forecasting.prepare_data \
        /app/data/raw/my_data.csv -o /app/dashboard/data/prepared.csv
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from timeseries_forecasting.config import TIME_IDX_EPOCH, PROJECT_ROOT


# Expected columns in input CSV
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

# Minimal required columns (for flexible input)
MINIMAL_REQUIRED_COLS = ["Date_Time", "kWh"]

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

WEATHER_COLS = [
    "temperature_2m (°C)",
    "cloud_cover (%)",
    "wind_speed_100m (km/h)",
    "weather_code",
]


def safe_to_records(df: pd.DataFrame, n: int = 10) -> list:
    """Convert a small DF to JSON-serializable records."""
    if df is None or df.empty:
        return []
    out = df.head(n).copy()
    for c in out.columns:
        if np.issubdtype(out[c].dtype, np.datetime64):
            out[c] = out[c].astype(str)
    return out.to_dict(orient="records")


def missing_blocks(df: pd.DataFrame, ts_col: str = "ds", value_col: str = "kWh"):
    """Return contiguous blocks where value_col is NaN."""
    g = df.sort_values(ts_col).reset_index(drop=True)
    is_missing = g[value_col].isna()

    blocks = []
    if not is_missing.any():
        return pd.DataFrame(blocks)

    start_idx = np.where(is_missing & ~is_missing.shift(1, fill_value=False))[0]
    end_idx = np.where(is_missing & ~is_missing.shift(-1, fill_value=False))[0]

    for s, e in zip(start_idx, end_idx):
        start_ts = g.loc[s, ts_col]
        end_ts = g.loc[e, ts_col]
        hours = int((end_ts - start_ts) / pd.Timedelta(hours=1)) + 1
        blocks.append({"start": start_ts, "end": end_ts, "hours": hours})
    return pd.DataFrame(blocks)


def recompute_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Recompute lags/rolling means from kWh AFTER reindexing."""
    df = df.sort_values("ds").copy()
    df["lag_1h"] = df["kWh"].shift(1)
    df["lag_24h"] = df["kWh"].shift(24)
    df["lag_168h"] = df["kWh"].shift(168)
    df["roll_mean_3h"] = df["kWh"].rolling(window=3, min_periods=3).mean()
    df["roll_mean_6h"] = df["kWh"].rolling(window=6, min_periods=6).mean()
    df["roll_mean_24h"] = df["kWh"].rolling(window=24, min_periods=24).mean()
    df["roll_mean_168h"] = df["kWh"].rolling(window=168, min_periods=168).mean()
    return df


def add_observed_segments(df: pd.DataFrame) -> pd.DataFrame:
    """Add segment_id for continuous spans of observed kWh (non-NaN)."""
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


def filter_small_segments(df: pd.DataFrame, min_hours: int) -> tuple:
    """Filter out segments shorter than min_hours."""
    if "segment_id" not in df.columns or min_hours <= 0:
        return df, {"filtered": False}

    observed = df.dropna(subset=["segment_id"]).copy()
    if observed.empty:
        return df, {"filtered": False}

    observed["segment_id"] = observed["segment_id"].astype(int)
    seg_lengths = observed.groupby("segment_id")["ds"].count()

    valid_segments = seg_lengths[seg_lengths >= min_hours].index.tolist()
    removed_segments = seg_lengths[seg_lengths < min_hours]

    df_filtered = df[
        df["segment_id"].isna() | df["segment_id"].astype(float).isin(valid_segments)
    ].copy()

    stats = {
        "filtered": True,
        "min_hours": min_hours,
        "segments_before": len(seg_lengths),
        "segments_after": len(valid_segments),
        "segments_removed": len(removed_segments),
        "rows_before": len(df),
        "rows_after": len(df_filtered),
    }
    return df_filtered, stats


def read_and_prepare_one(
    path: str,
    outlier_threshold: float,
    engineered_mode: str,
    fill_weather: str,
    strict_schema: bool = True,
) -> tuple:
    """Load one CSV, reindex to full hourly timeline, and prepare features."""
    name = os.path.splitext(os.path.basename(path))[0]
    df = pd.read_csv(path)
    cols = list(df.columns)

    # Schema validation
    if strict_schema:
        if cols != EXPECTED_COLS:
            missing = [c for c in EXPECTED_COLS if c not in cols]
            extra = [c for c in cols if c not in EXPECTED_COLS]
            raise ValueError(
                f"{path}: columns differ from expected.\n"
                f"Missing: {missing}\nExtra: {extra}\nGot: {cols}"
            )
    else:
        # Minimal validation
        missing_required = [c for c in MINIMAL_REQUIRED_COLS if c not in cols]
        if missing_required:
            raise ValueError(
                f"{path}: missing required columns: {missing_required}\n"
                f"Got: {cols}"
            )

    # Parse datetime
    df["ds"] = pd.to_datetime(df["Date_Time"], errors="coerce")
    bad = int(df["ds"].isna().sum())
    if bad:
        raise ValueError(f"{path}: {bad} rows have invalid Date_Time parsing.")

    df = df.drop(columns=["Date_Time"])
    df = df.rename(columns=COLUMN_RENAME)
    df["series_id"] = name

    # Sort and de-dup
    df = (
        df.sort_values("ds")
        .drop_duplicates(subset=["ds"], keep="first")
        .reset_index(drop=True)
    )

    # Replace outliers with NaN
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
    df["series_id"] = name

    # Fill weather covariates
    weather_cols_present = [c for c in WEATHER_COLS if c in df.columns]
    if fill_weather != "none" and weather_cols_present:
        if fill_weather == "ffill":
            df[weather_cols_present] = df[weather_cols_present].ffill()
        elif fill_weather == "interpolate":
            numeric_weather = [
                c for c in weather_cols_present if c != "weather_code"
            ]
            if numeric_weather:
                df[numeric_weather] = df[numeric_weather].interpolate(
                    limit_direction="both"
                )
            if "weather_code" in df.columns:
                df["weather_code"] = df["weather_code"].ffill()

    # Handle engineered features
    eng_cols_present = [c for c in ENGINEERED_COLS if c in df.columns]
    if engineered_mode == "drop":
        df = df.drop(columns=eng_cols_present, errors="ignore")
    elif engineered_mode == "recompute":
        df = df.drop(columns=eng_cols_present, errors="ignore")
        df = recompute_engineered_features(df)

    # Create time_idx
    df = df.sort_values("ds").reset_index(drop=True)
    df["time_idx"] = ((df["ds"] - TIME_IDX_EPOCH) / pd.Timedelta(hours=1)).astype(int)

    # Temporal features
    df["hour_of_day"] = df["ds"].dt.hour
    df["day_of_year"] = df["ds"].dt.dayofyear
    df["hour_sin"] = np.sin(2 * np.pi * df["hour_of_day"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour_of_day"] / 24)
    df["day_sin"] = np.sin(2 * np.pi * df["day_of_year"] / 365)
    df["day_cos"] = np.cos(2 * np.pi * df["day_of_year"] / 365)

    # Add segment_id
    df = add_observed_segments(df)
    seg = segment_stats(df)
    miss_blocks = missing_blocks(df, ts_col="ds", value_col="kWh")

    rep = {
        "rows_after_reindex": int(len(df)),
        "ds_min": str(df["ds"].min()),
        "ds_max": str(df["ds"].max()),
        "missing_kWh_rows": int(df["kWh"].isna().sum()),
        "missing_blocks_count": int(len(miss_blocks)),
        "outliers_replaced_count": int(outlier_count),
        "segment_count": int(seg["segment_id"].nunique()) if not seg.empty else 0,
    }
    return df, rep


def prepare_dataset(
    inputs: list,
    output_csv: str,
    output_report: Optional[str] = None,
    outlier_threshold: float = 500.0,
    engineered_mode: str = "recompute",
    fill_weather: str = "none",
    min_segment_hours: int = 168,
    strict_schema: bool = True,
) -> dict:
    """
    Main data preparation function.

    Args:
        inputs: List of input CSV file paths
        output_csv: Path for combined output CSV
        output_report: Path for QA report JSON (optional)
        outlier_threshold: Values above this are replaced with NaN
        engineered_mode: "recompute", "drop", or "keep_original"
        fill_weather: "none", "ffill", or "interpolate"
        min_segment_hours: Minimum segment length (0 to disable)
        strict_schema: If True, require exact column schema

    Returns:
        Report dictionary with processing statistics
    """
    report = {"files": {}, "global": {}}
    frames = []

    for path in inputs:
        print(f"Processing: {path}")
        df, rep = read_and_prepare_one(
            path=path,
            outlier_threshold=outlier_threshold,
            engineered_mode=engineered_mode,
            fill_weather=fill_weather,
            strict_schema=strict_schema,
        )
        name = os.path.splitext(os.path.basename(path))[0]

        if min_segment_hours > 0:
            df, filter_stats = filter_small_segments(df, min_segment_hours)
            rep["segment_filter"] = filter_stats
            print(
                f"  Filtered segments: {filter_stats['segments_before']} -> "
                f"{filter_stats['segments_after']}"
            )

        report["files"][name] = rep
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)

    # Reorder columns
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
        "settings": {
            "outlier_threshold": outlier_threshold,
            "engineered_mode": engineered_mode,
            "fill_weather": fill_weather,
            "min_segment_hours": min_segment_hours,
        },
    }

    # Save outputs
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output_csv, index=False)
    print(f"[OK] Wrote combined CSV: {output_csv}")

    if output_report:
        Path(output_report).parent.mkdir(parents=True, exist_ok=True)
        with open(output_report, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"[OK] Wrote QA report: {output_report}")

    return report


def main():
    parser = argparse.ArgumentParser(
        description="Prepare energy consumption data for model training.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Prepare a single file
  python -m timeseries_forecasting.prepare_data input.csv -o prepared.csv

  # Prepare multiple files (combined)
  python -m timeseries_forecasting.prepare_data node1.csv node2.csv -o combined.csv

  # With custom settings
  python -m timeseries_forecasting.prepare_data input.csv -o prepared.csv \\
      --outlier-threshold 500 --min-segment-hours 168

Expected Input Format:
  CSV with columns: Date_Time, kWh, and optionally weather/temporal features.
  Use --relaxed for flexible schema (only Date_Time and kWh required).
        """,
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="Input CSV file(s) to process",
    )
    parser.add_argument(
        "-o",
        "--output",
        required=True,
        help="Output CSV file path",
    )
    parser.add_argument(
        "--report",
        help="Output QA report JSON path (optional)",
    )
    parser.add_argument(
        "--outlier-threshold",
        type=float,
        default=500.0,
        help="Values above this are replaced with NaN (default: 500)",
    )
    parser.add_argument(
        "--engineered-mode",
        choices=["recompute", "drop", "keep_original"],
        default="recompute",
        help="How to handle lag/rolling features (default: recompute)",
    )
    parser.add_argument(
        "--fill-weather",
        choices=["none", "ffill", "interpolate"],
        default="none",
        help="How to fill missing weather values (default: none)",
    )
    parser.add_argument(
        "--min-segment-hours",
        type=int,
        default=168,
        help="Remove segments shorter than this (0 to disable, default: 168)",
    )
    parser.add_argument(
        "--relaxed",
        action="store_true",
        help="Use relaxed schema (only Date_Time and kWh required)",
    )

    args = parser.parse_args()

    # Validate inputs exist
    for path in args.inputs:
        if not os.path.exists(path):
            print(f"Error: Input file not found: {path}", file=sys.stderr)
            sys.exit(1)

    try:
        report = prepare_dataset(
            inputs=args.inputs,
            output_csv=args.output,
            output_report=args.report,
            outlier_threshold=args.outlier_threshold,
            engineered_mode=args.engineered_mode,
            fill_weather=args.fill_weather,
            min_segment_hours=args.min_segment_hours,
            strict_schema=not args.relaxed,
        )

        # Print summary
        print("\n" + "=" * 60)
        print("Data Preparation Summary")
        print("=" * 60)
        print(f"Total rows: {report['global']['total_rows']}")
        print(f"Series: {report['global']['series_ids']}")
        print(f"Missing kWh rows: {report['global']['total_missing_kWh_rows']}")
        print(f"Columns: {len(report['global']['columns'])}")
        print("=" * 60)

    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
