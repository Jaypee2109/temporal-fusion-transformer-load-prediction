"""
Training command - train forecasting models.

Supports training TFT (Temporal Fusion Transformer), ARIMA, ETS, and Random Forest models.

Usage:
    python -m timeseries_forecasting train --model tft
    python -m timeseries_forecasting train --model tft --hidden-size 64 --learning-rate 0.001
    python -m timeseries_forecasting train --model rf --series node1_with_weather
    python -m timeseries_forecasting train --model all
"""


def register(subparsers):
    """Register the train subcommand."""
    parser = subparsers.add_parser(
        "train",
        help="Train a forecasting model",
        description="""
Train forecasting models for energy load prediction.

Supported models:
- tft: Temporal Fusion Transformer (multi-series, multi-horizon)
- arima: SARIMA model (single-series)
- ets: ETS/Holt-Winters model (single-series)
- rf: Random Forest model (single-series)
- all: Train all models

TFT trains globally across all series. Baseline models (ARIMA, ETS, RF) train
on a single series specified by --series.
        """,
    )

    # Required arguments
    parser.add_argument(
        "--model",
        required=True,
        choices=["tft", "arima", "ets", "rf", "all"],
        help="Model type to train",
    )

    # Data arguments
    parser.add_argument(
        "--data",
        help="Path to combined dataset (default: uses config.COMBINED_DATA_PATH)",
    )
    parser.add_argument(
        "--series",
        default="node2_with_weather",
        help="Series ID for baseline models. Auto-resolves partial matches (e.g., 'node2_with_weather' matches 'kWh_per_hour_node2_with_weather')",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        help="Test size ratio (default: uses config.TEST_SIZE_RATIO)",
    )

    # TFT hyperparameters
    tft_group = parser.add_argument_group("TFT hyperparameters")
    tft_group.add_argument(
        "--hidden-size",
        type=int,
        help="TFT hidden size (default: from config or env var TFT_HIDDEN_SIZE)",
    )
    tft_group.add_argument(
        "--learning-rate",
        type=float,
        help="Learning rate (default: from config or env var TFT_LEARNING_RATE)",
    )
    tft_group.add_argument(
        "--max-epochs",
        type=int,
        help="Maximum training epochs (default: from config or env var TFT_MAX_EPOCHS)",
    )
    tft_group.add_argument(
        "--batch-size",
        type=int,
        help="Batch size (default: from config or env var TFT_BATCH_SIZE)",
    )
    tft_group.add_argument(
        "--patience",
        type=int,
        help="Early stopping patience (default: from config or env var TFT_PATIENCE)",
    )
    tft_group.add_argument(
        "--attention-heads",
        type=int,
        help="Number of attention heads (default: from config)",
    )
    tft_group.add_argument(
        "--dropout",
        type=float,
        help="Dropout rate (default: from config)",
    )
    tft_group.add_argument(
        "--use-lag-features",
        action="store_true",
        help="Enable lag features in TFT encoder (default: False)",
    )
    tft_group.add_argument(
        "--no-future-weather",
        action="store_true",
        help="Disable future weather in TFT decoder",
    )

    # RF hyperparameters
    rf_group = parser.add_argument_group("Random Forest hyperparameters")
    rf_group.add_argument(
        "--n-estimators",
        type=int,
        help="Number of trees (default: from config)",
    )
    rf_group.add_argument(
        "--fair-mode",
        action="store_true",
        help="Use fair mode (no lag features) for RF",
    )
    rf_group.add_argument(
        "--no-fair-mode",
        action="store_true",
        help="Disable fair mode (use lag features) for RF",
    )

    # Evaluation options
    eval_group = parser.add_argument_group("Evaluation options")
    eval_group.add_argument(
        "--comprehensive-eval",
        action="store_true",
        help="Run comprehensive evaluation after training and log artifacts to MLflow (predictions, error analysis, metrics)",
    )
    eval_group.add_argument(
        "--calibrate-intervals",
        action="store_true",
        help="Apply conformal calibration during comprehensive evaluation (requires --comprehensive-eval)",
    )
    eval_group.add_argument(
        "--target-coverage",
        type=float,
        default=0.90,
        help="Target coverage for conformal calibration (default: 0.90)",
    )


def run(args):
    """Execute the train command."""
    from timeseries_forecasting.cli._train_impl import run_training

    run_training(args)
