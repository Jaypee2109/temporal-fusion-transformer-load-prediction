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
    "Wetter",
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
            # numeric cols interpolate; categorical (Wetter) will remain NaN unless ffilled
            numeric_weather = [c for c in WEATHER_COLS if c != "Wetter"]
            df[numeric_weather] = df[numeric_weather].interpolate(
                limit_direction="both"
            )
            df["Wetter"] = df["Wetter"].ffill()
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
    inputs, out_csv, out_report_json, outlier_threshold, engineered_mode, fill_weather
):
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
        report["files"][name] = rep
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)

    # Reorder columns
    first = ["series_id", "ds", "time_idx", "segment_id", "kWh"]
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

    # Run
    main(
        inputs=inputs,
        out_csv=out_csv,
        out_report_json=out_report,
        outlier_threshold=outlier_threshold,
        engineered_mode=engineered_mode,
        fill_weather=fill_weather,
    )
