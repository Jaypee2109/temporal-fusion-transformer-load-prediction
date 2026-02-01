"""
Preprocessing command - prepares raw data for model training.

This command wraps the prepare_data module to provide a CLI interface
for data preprocessing operations.

Usage:
    python -m timeseries_forecasting preprocess <inputs> -o <output>
    python -m timeseries_forecasting preprocess node1.csv node2.csv -o combined.csv
    python -m timeseries_forecasting preprocess "data/raw/*.csv" -o data/combined.csv --fill-weather ffill

Note: On Windows, glob patterns (*.csv) must be quoted and will be expanded by Python.
"""
import glob
import sys
from pathlib import Path


def expand_glob_patterns(patterns: list) -> list:
    """Expand glob patterns in input paths (needed for Windows)."""
    expanded = []
    for pattern in patterns:
        if '*' in pattern or '?' in pattern:
            # Expand glob pattern
            matches = glob.glob(pattern)
            if matches:
                expanded.extend(sorted(matches))
            else:
                # No matches - keep original to show error later
                expanded.append(pattern)
        else:
            expanded.append(pattern)
    return expanded


def register(subparsers):
    """Register the preprocess subcommand."""
    parser = subparsers.add_parser(
        "preprocess",
        help="Prepare raw data for training",
        description="""
Prepare raw energy consumption data for model training.

This command:
- Validates input schema
- Handles missing values and outliers
- Reindexes to complete hourly timeline
- Computes temporal features (Fourier encoding)
- Filters short data segments
- Combines multiple series into a single dataset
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
        help="Values above this threshold are replaced with NaN (default: 500)",
    )
    parser.add_argument(
        "--min-segment-hours",
        type=int,
        default=168,
        help="Remove segments shorter than this (0 to disable, default: 168 = 1 week)",
    )
    parser.add_argument(
        "--fill-weather",
        choices=["none", "ffill", "interpolate"],
        default="none",
        help="How to fill missing weather values (default: none)",
    )
    parser.add_argument(
        "--engineered-mode",
        choices=["recompute", "drop", "keep_original"],
        default="recompute",
        help="How to handle lag/rolling features (default: recompute)",
    )
    parser.add_argument(
        "--relaxed",
        action="store_true",
        help="Use relaxed schema validation (only Date_Time and kWh required)",
    )


def run(args):
    """Execute the preprocess command."""
    from timeseries_forecasting.prepare_data import prepare_dataset

    # Expand glob patterns (needed for Windows)
    inputs = expand_glob_patterns(args.inputs)

    if not inputs:
        print("Error: No input files specified", file=sys.stderr)
        sys.exit(1)

    # Validate input files exist
    for path in inputs:
        if not Path(path).exists():
            print(f"Error: Input file not found: {path}", file=sys.stderr)
            sys.exit(1)

    print(f"Processing {len(inputs)} file(s): {inputs}")

    try:
        report = prepare_dataset(
            inputs=inputs,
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
