"""TFT Inference API module."""

from timeseries_forecasting.api.inference_server import app, load_model

__all__ = ["app", "load_model"]
