"""
Evaluation command - evaluate trained models.

Re-evaluates a saved TFT model using the full evaluation pipeline,
including per-horizon, temporal, and quantile metrics.

Usage:
    python -m timeseries_forecasting evaluate --run-id <mlflow_run_id>
    python -m timeseries_forecasting evaluate --run-id abc123 --format json -o report.json
    python -m timeseries_forecasting evaluate --run-id abc123 --format report -o analysis/
    python -m timeseries_forecasting evaluate --run-id abc123 --calibrate-intervals
"""
import json
import sys
from pathlib import Path
from datetime import datetime


def register(subparsers):
    """Register the evaluate subcommand."""
    parser = subparsers.add_parser(
        "evaluate",
        help="Evaluate a trained model",
        description="""
Re-evaluate a saved TFT model using the full evaluation pipeline.

This command:
- Loads a trained model from MLflow
- Evaluates on train/val/test splits
- Computes comprehensive metrics (point, quantile, per-horizon, per-series)
- Optionally applies conformal prediction for calibrated intervals
- Outputs results in various formats (summary, JSON, CSV)
        """,
    )

    # Required arguments
    parser.add_argument(
        "--run-id",
        required=True,
        help="MLflow run ID of the saved model",
    )

    # Data arguments
    parser.add_argument(
        "--data",
        help="Path to dataset (default: uses config.COMBINED_DATA_PATH)",
    )
    parser.add_argument(
        "--series",
        nargs="+",
        help="Series IDs to evaluate (default: all)",
    )

    # Output arguments
    parser.add_argument(
        "-o",
        "--output",
        help="Output file path (optional)",
    )
    parser.add_argument(
        "-f",
        "--format",
        choices=["summary", "json", "csv", "report"],
        default="summary",
        help="Output format: summary (console), json, csv, or report (comprehensive analysis directory)",
    )

    # MLflow arguments
    parser.add_argument(
        "--tracking-uri",
        help="MLflow tracking URI (optional)",
    )
    parser.add_argument(
        "--log-to-mlflow",
        action="store_true",
        help="Log evaluation results back to the MLflow run",
    )

    # Calibration arguments
    parser.add_argument(
        "--calibrate-intervals",
        action="store_true",
        help="Apply conformal prediction to calibrate prediction intervals",
    )
    parser.add_argument(
        "--target-coverage",
        type=float,
        default=0.80,
        help="Target coverage rate for interval calibration (default: 0.80)",
    )

    # Rolling forecast evaluation arguments
    parser.add_argument(
        "--rolling-step",
        type=int,
        help="Hours between forecast windows for rolling evaluation (default: 24, use 1 for hourly)",
    )
    parser.add_argument(
        "--deduplicate",
        action="store_true",
        help="Deduplicate predictions by timestamp for overall metrics (keeps h+1 prediction). "
             "This gives fairer MAPE by not overweighting timestamps from multiple windows.",
    )


def run(args):
    """Execute the evaluate command."""
    # Validate run ID before attempting to load
    try:
        from timeseries_forecasting.utils.startup_checks import check_mlflow_run_exists
        exists, msg, run_info = check_mlflow_run_exists(args.run_id, args.tracking_uri)
        if not exists:
            print(f"Error: {msg}")
            sys.exit(1)
        print(f"Found MLflow run: {run_info['model_type']} (node: {run_info['node']})")
    except ImportError:
        pass  # Skip validation if utils not available
    except Exception as e:
        print(f"Warning: Could not validate run ID: {e}")

    from timeseries_forecasting.evaluate import (
        evaluate_model_with_predictions,
        format_summary,
        export_csv,
        export_comprehensive_report,
    )

    # Parse data path
    data_path = Path(args.data) if args.data else None

    # Validate data path if provided
    if data_path:
        try:
            from timeseries_forecasting.utils.startup_checks import check_data_file
            check_data_file(data_path, "evaluation dataset")
        except ImportError:
            if not data_path.exists():
                print(f"Error: Dataset not found at {data_path}")
                sys.exit(1)
        except FileNotFoundError as e:
            print(str(e))
            sys.exit(1)

    # Run evaluation (with predictions if report format requested)
    include_predictions = args.format == "report"

    try:
        result, predictions = evaluate_model_with_predictions(
            run_id=args.run_id,
            data_path=data_path,
            series_ids=args.series,
            tracking_uri=args.tracking_uri,
            log_to_mlflow=args.log_to_mlflow,
            calibrate_intervals=args.calibrate_intervals,
            target_coverage=args.target_coverage,
            rolling_step_size=args.rolling_step,
            deduplicate_for_overall=args.deduplicate,
        )
    except FileNotFoundError as e:
        print(f"\nError: {e}")
        print("\nCommon causes:")
        print("  - Model artifacts missing from MLflow")
        print("  - Baseline model trained without --comprehensive-eval flag")
        print("  - Dataset file not found")
        sys.exit(1)
    except Exception as e:
        print(f"\nError during evaluation: {e}")
        print("\nTroubleshooting:")
        print("  - Verify run ID is correct: python -m timeseries_forecasting mlflow")
        print("  - Check MLflow artifacts exist in mlruns/ directory")
        print("  - For TFT: ensure checkpoint file exists")
        print("  - For baselines: ensure trained with --comprehensive-eval")
        sys.exit(1)

    # Use run ID in default output paths for better organization
    run_id_short = args.run_id[:8]  # Short version for filenames

    # Output based on format
    if args.format == "json":
        output = json.dumps(result, indent=2, default=str)
        if args.output:
            with open(args.output, "w") as f:
                f.write(output)
            print(f"\nExported to {args.output}")
        else:
            print(output)

    elif args.format == "csv":
        output_path = args.output or f"evaluation_{run_id_short}.csv"
        export_csv(result, output_path)

    elif args.format == "report":
        # Use reports/evaluations/{run_id}/ structure for comprehensive reports
        if args.output:
            output_dir = Path(args.output)
        else:
            output_dir = Path("reports") / "evaluations" / run_id_short
        output_dir.mkdir(parents=True, exist_ok=True)
        export_comprehensive_report(result, predictions, output_dir, args.run_id)
        print(f"\nComprehensive report exported to: {output_dir}/")

    else:  # summary
        summary = format_summary(result)
        if args.output:
            with open(args.output, "w") as f:
                f.write(summary)
            print(f"\nExported to {args.output}")
        else:
            print("\n" + summary)
