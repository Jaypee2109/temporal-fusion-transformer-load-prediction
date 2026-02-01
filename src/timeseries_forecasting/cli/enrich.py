"""
Enrich command - adds weather data and features to raw energy data.

This command merges raw energy consumption data with weather data and
computes derived features (lags, rolling means, calendar features).

Usage:
    python -m timeseries_forecasting enrich --energy data/raw/node1.csv --weather data/weather.csv -o enriched.csv
    python -m timeseries_forecasting enrich --energy "data/raw/*.csv" --weather data/weather.csv -o data/enriched/

Note: On Windows, glob patterns must be quoted.
"""
import glob
import sys
from pathlib import Path
from typing import List, Optional

import pandas as pd
import numpy as np


def expand_glob_patterns(patterns: list) -> list:
    """Expand glob patterns in input paths (needed for Windows)."""
    expanded = []
    for pattern in patterns:
        if '*' in pattern or '?' in pattern:
            matches = glob.glob(pattern)
            if matches:
                expanded.extend(sorted(matches))
            else:
                expanded.append(pattern)
        else:
            expanded.append(pattern)
    return expanded


def register(subparsers):
    """Register the enrich subcommand."""
    parser = subparsers.add_parser(
        "enrich",
        help="Add weather data and features to raw energy data",
        description="""
Enrich raw energy consumption data with weather and derived features.

This command:
- Merges energy data with weather data on timestamp
- Adds lag features (1h, 24h, 168h)
- Adds rolling mean features (3h, 6h, 24h, 168h)
- Adds calendar features (day-of-week, day-type with holidays)
- Adds weather labels (dry/rain/snow)

The output format matches what the 'preprocess' command expects.
        """,
    )

    # Input arguments
    parser.add_argument(
        "--energy",
        required=True,
        nargs="+",
        help="Input energy CSV file(s) with Date_Time and kWh columns",
    )
    parser.add_argument(
        "--weather",
        required=True,
        help="Weather data CSV file (with date_time column)",
    )
    parser.add_argument(
        "-o",
        "--output",
        required=True,
        help="Output path (file if single input, directory if multiple inputs)",
    )

    # Feature options
    parser.add_argument(
        "--no-lags",
        action="store_true",
        help="Skip lag feature computation",
    )
    parser.add_argument(
        "--no-rolling",
        action="store_true",
        help="Skip rolling mean computation",
    )
    parser.add_argument(
        "--country",
        default="DE",
        help="Country code for holidays (default: DE for Germany)",
    )
    parser.add_argument(
        "--subdivision",
        default="BY",
        help="Subdivision code for holidays (default: BY for Bavaria)",
    )
    parser.add_argument(
        "--drop-na",
        action="store_true",
        help="Drop rows with NaN lag/rolling values (loses first 168 hours). Default: keep all rows.",
    )


def run(args):
    """Execute the enrich command."""
    # Expand glob patterns
    energy_files = expand_glob_patterns(args.energy)

    if not energy_files:
        print("Error: No energy files specified", file=sys.stderr)
        sys.exit(1)

    # Validate inputs exist
    for path in energy_files:
        if not Path(path).exists():
            print(f"Error: Energy file not found: {path}", file=sys.stderr)
            sys.exit(1)

    weather_path = Path(args.weather)
    if not weather_path.exists():
        print(f"Error: Weather file not found: {args.weather}", file=sys.stderr)
        sys.exit(1)

    # Load weather data once
    print(f"Loading weather data from: {args.weather}")
    df_weather = pd.read_csv(weather_path)

    # Normalize weather datetime column
    weather_dt_col = None
    for col in ["date_time", "datetime", "Date_Time", "timestamp"]:
        if col in df_weather.columns:
            weather_dt_col = col
            break

    if weather_dt_col is None:
        print("Error: Weather file must have a datetime column (date_time, datetime, Date_Time, or timestamp)", file=sys.stderr)
        sys.exit(1)

    df_weather[weather_dt_col] = pd.to_datetime(df_weather[weather_dt_col])
    df_weather = df_weather.sort_values(weather_dt_col)

    # Determine output mode
    output_path = Path(args.output)
    multiple_files = len(energy_files) > 1

    if multiple_files:
        # Output must be a directory
        output_path.mkdir(parents=True, exist_ok=True)
        print(f"Output directory: {output_path}")
    else:
        # Output is a single file
        output_path.parent.mkdir(parents=True, exist_ok=True)

    # Process each energy file
    for energy_file in energy_files:
        print(f"\nProcessing: {energy_file}")

        # Determine output filename
        if multiple_files:
            stem = Path(energy_file).stem
            # Add _with_weather suffix if not present
            if not stem.endswith("_with_weather"):
                out_name = f"{stem}_with_weather.csv"
            else:
                out_name = f"{stem}.csv"
            out_file = output_path / out_name
        else:
            out_file = output_path

        # Enrich the file
        try:
            enrich_energy_file(
                energy_path=energy_file,
                weather_df=df_weather,
                weather_dt_col=weather_dt_col,
                output_path=out_file,
                add_lags=not args.no_lags,
                add_rolling=not args.no_rolling,
                country=args.country,
                subdivision=args.subdivision,
                drop_na=args.drop_na,
            )
            print(f"  Saved: {out_file}")
        except Exception as e:
            print(f"  Error: {e}", file=sys.stderr)
            sys.exit(1)

    print("\nDone!")


def enrich_energy_file(
    energy_path: str,
    weather_df: pd.DataFrame,
    weather_dt_col: str,
    output_path: Path,
    add_lags: bool = True,
    add_rolling: bool = True,
    country: str = "DE",
    subdivision: str = "BY",
    drop_na: bool = False,
):
    """Enrich a single energy file with weather and features."""
    # Load energy data
    df_energy = pd.read_csv(energy_path)

    # Normalize datetime column
    energy_dt_col = None
    for col in ["Date_Time", "datetime", "date_time", "timestamp", "ds"]:
        if col in df_energy.columns:
            energy_dt_col = col
            break

    if energy_dt_col is None:
        raise ValueError("Energy file must have a datetime column (Date_Time, datetime, date_time, timestamp, or ds)")

    df_energy[energy_dt_col] = pd.to_datetime(df_energy[energy_dt_col])
    df_energy = df_energy.sort_values(energy_dt_col)

    # Normalize to Date_Time for output
    if energy_dt_col != "Date_Time":
        df_energy = df_energy.rename(columns={energy_dt_col: "Date_Time"})

    # Check for kWh column
    if "kWh" not in df_energy.columns:
        raise ValueError("Energy file must have a 'kWh' column")

    # Merge with weather
    df = df_energy.merge(
        weather_df,
        left_on="Date_Time",
        right_on=weather_dt_col,
        how="inner",
    )

    if len(df) == 0:
        raise ValueError("No matching timestamps between energy and weather data")

    print(f"  Merged: {len(df_energy)} energy rows -> {len(df)} matched rows")

    # Add lag features
    if add_lags:
        df["lag_1h"] = df["kWh"].shift(1)
        df["lag_24h"] = df["kWh"].shift(24)
        df["lag_168h"] = df["kWh"].shift(168)

    # Add rolling mean features
    if add_rolling:
        df["roll_mean_3h"] = df["kWh"].rolling(window=3).mean().round(3)
        df["roll_mean_6h"] = df["kWh"].rolling(window=6).mean().round(3)
        df["roll_mean_24h"] = df["kWh"].rolling(window=24).mean().round(3)
        df["roll_mean_168h"] = df["kWh"].rolling(window=168).mean().round(3)

    # Add day of week (Monday=1, Sunday=7)
    df["Wochentag"] = df["Date_Time"].dt.weekday + 1

    # Add day type with holidays
    df = add_day_type(df, country=country, subdivision=subdivision)

    # Add weather label
    df = add_weather_label(df)

    # Select and order output columns
    output_cols = [
        "Date_Time",
        "kWh",
    ]

    if add_lags:
        output_cols.extend(["lag_1h", "lag_24h", "lag_168h"])

    if add_rolling:
        output_cols.extend(["roll_mean_3h", "roll_mean_6h", "roll_mean_24h", "roll_mean_168h"])

    output_cols.extend([
        "Wochentag",
        "Tag_Typ",
    ])

    # Add weather columns (try different naming conventions)
    weather_cols_map = {
        "temperature_2m (°C)": ["temperature_2m (°C)", "temperature_2m", "temp", "temperature"],
        "cloud_cover (%)": ["cloud_cover (%)", "cloud_cover", "cloudcover"],
        "wind_speed_100m (km/h)": ["wind_speed_100m (km/h)", "wind_speed_100m", "windspeed", "wind_speed"],
    }

    for out_col, candidates in weather_cols_map.items():
        for cand in candidates:
            if cand in df.columns:
                if cand != out_col:
                    df[out_col] = df[cand]
                output_cols.append(out_col)
                break

    output_cols.append("Wetter")

    # Filter to only existing columns
    output_cols = [c for c in output_cols if c in df.columns]

    df_final = df[output_cols]

    # Optionally drop rows with NaN (matches data_prep.py behavior)
    if drop_na:
        rows_before = len(df_final)
        df_final = df_final.dropna()
        rows_dropped = rows_before - len(df_final)
        if rows_dropped > 0:
            print(f"  Dropped {rows_dropped} rows with NaN values (--drop-na)")

    # Report NaN counts if keeping them
    if not drop_na and (add_lags or add_rolling):
        nan_counts = df_final.isna().sum()
        lag_nans = nan_counts.get("lag_168h", 0)
        if lag_nans > 0:
            print(f"  Kept {lag_nans} rows with NaN lag/rolling features (use --drop-na to remove)")

    # Save
    df_final.to_csv(output_path, index=False)
    print(f"  Output rows: {len(df_final)}")

    return df_final


def add_day_type(df: pd.DataFrame, country: str = "DE", subdivision: str = "BY") -> pd.DataFrame:
    """
    Add Tag_Typ column:
    0 = workday
    1 = weekend
    2 = pre-holiday
    3 = holiday
    """
    try:
        import holidays as holidays_lib
    except ImportError:
        print("Warning: 'holidays' package not installed. Using basic weekend detection only.")
        df["Tag_Typ"] = df["Date_Time"].dt.weekday.apply(lambda x: 1 if x >= 5 else 0)
        return df

    # Get years in data
    min_year = df["Date_Time"].dt.year.min()
    max_year = df["Date_Time"].dt.year.max()
    years = list(range(min_year, max_year + 1))

    # Get holidays
    try:
        country_holidays = holidays_lib.country_holidays(country, subdiv=subdivision, years=years)
    except Exception:
        # Fall back to country-only
        try:
            country_holidays = holidays_lib.country_holidays(country, years=years)
        except Exception:
            print(f"Warning: Could not load holidays for {country}/{subdivision}. Using weekend detection only.")
            df["Tag_Typ"] = df["Date_Time"].dt.weekday.apply(lambda x: 1 if x >= 5 else 0)
            return df

    holiday_dates = set(country_holidays.keys())
    import datetime as dt
    preholiday_dates = {d - dt.timedelta(days=1) for d in holiday_dates}

    # Create date column for comparison
    df["_date"] = df["Date_Time"].dt.date

    def get_day_type(row):
        date = row["_date"]
        if date in holiday_dates:
            return 3
        if date in preholiday_dates:
            return 2
        if row["Date_Time"].weekday() >= 5:
            return 1
        return 0

    df["Tag_Typ"] = df.apply(get_day_type, axis=1)
    df = df.drop(columns=["_date"])

    return df


def add_weather_label(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add Wetter column:
    0 = dry
    1 = rain
    2 = snow
    """
    # Try to find snowfall and rain columns
    snowfall_col = None
    rain_col = None

    for col in ["snowfall (cm)", "snowfall", "snow"]:
        if col in df.columns:
            snowfall_col = col
            break

    for col in ["rain (mm)", "rain", "precipitation"]:
        if col in df.columns:
            rain_col = col
            break

    if snowfall_col is None and rain_col is None:
        # No precipitation data, default to dry
        df["Wetter"] = 0
        return df

    def get_weather_label(row):
        if snowfall_col and row.get(snowfall_col, 0) > 0:
            return 2
        if rain_col and row.get(rain_col, 0) > 0:
            return 1
        return 0

    df["Wetter"] = df.apply(get_weather_label, axis=1)

    return df
