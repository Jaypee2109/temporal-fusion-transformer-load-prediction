"""
Evaluation module for time series forecasting.

This module provides a modular, configurable evaluation pipeline for
computing metrics on model predictions across train/val/test splits,
per-horizon analysis, and per-series breakdowns.

Key Components:
- Evaluator: Core evaluation engine
- EvaluationConfig: Configuration for what to evaluate
- PredictionResult: Container for model predictions
- EvaluationResult: Complete evaluation results
- MetricRegistry: Registry for available metrics
- MLflowEvaluationLogger: MLflow integration
- Model Adapters: Extract predictions from different model types

Usage:
    from timeseries_forecasting.evaluation import (
        Evaluator,
        EvaluationConfig,
        PredictionResult,
        MLflowEvaluationLogger,
        get_adapter,
    )

    # Configure evaluation
    config = EvaluationConfig(
        splits=["train", "val", "test"],
        point_metrics=["mae", "rmse", "mape"],
        quantile_metrics=["coverage", "calibration"],
    )

    # Create evaluator
    evaluator = Evaluator(config)
    adapter = get_adapter("TFT")

    # Get predictions for each split
    for split in config.splits:
        pred_result = adapter.get_predictions(model, data, split)
        evaluator.add_predictions(split, pred_result)

    # Run evaluation
    result = evaluator.evaluate(model_name="TFT", model_params=model.get_params())

    # Log to MLflow
    logger = MLflowEvaluationLogger()
    logger.log(result)
"""

# Configuration
from .config import EvaluationConfig, HorizonConfig, QuantileConfig, TemporalConfig

# Data containers
from .containers import (
    PredictionResult,
    EvaluationResult,
    MetricValue,
    SplitMetrics,
    HorizonMetrics,
    SeriesMetrics,
    TemporalMetrics,
)

# Core evaluator
from .evaluator import Evaluator, evaluate_predictions

# MLflow integration
from .mlflow_logger import MLflowEvaluationLogger, log_evaluation_to_mlflow

# Model adapters
from .adapters import (
    ModelAdapter,
    TFTAdapter,
    ARIMAAdapter,
    ETSAdapter,
    RandomForestAdapter,
    get_adapter,
    register_adapter,
)

# Metrics (available via MetricRegistry)
from .metrics import MetricRegistry

# Conformal prediction / interval calibration
from .conformal import (
    CalibrationResult,
    calibrate_from_validation,
    apply_calibration,
    compute_conformity_scores,
)

# Legacy compatibility - keep the old function working
from .evaluation import evaluate_forecast, mape

__all__ = [
    # Configuration
    "EvaluationConfig",
    "HorizonConfig",
    "QuantileConfig",
    "TemporalConfig",
    # Containers
    "PredictionResult",
    "EvaluationResult",
    "MetricValue",
    "SplitMetrics",
    "HorizonMetrics",
    "SeriesMetrics",
    "TemporalMetrics",
    # Evaluator
    "Evaluator",
    "evaluate_predictions",
    # MLflow
    "MLflowEvaluationLogger",
    "log_evaluation_to_mlflow",
    # Adapters
    "ModelAdapter",
    "TFTAdapter",
    "ARIMAAdapter",
    "ETSAdapter",
    "RandomForestAdapter",
    "get_adapter",
    "register_adapter",
    # Metrics
    "MetricRegistry",
    # Conformal prediction
    "CalibrationResult",
    "calibrate_from_validation",
    "apply_calibration",
    "compute_conformity_scores",
    # Legacy
    "evaluate_forecast",
    "mape",
]
