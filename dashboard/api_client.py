"""
API client for TFT inference backend.

This module provides a simple HTTP client to communicate with the FastAPI
inference server for real-time TFT model predictions.

Usage:
    from api_client import get_client

    client = get_client()
    if client.is_available():
        result = client.simulate_forecast("node1_with_weather")
        # result contains: chart_data, summary, anomalies, model info
"""
import os
import requests
from typing import Optional, Dict, Any, List


class ForecastClient:
    """HTTP client for TFT inference API."""

    def __init__(self, base_url: str = None, timeout: int = 30):
        """
        Initialize the forecast client.

        Args:
            base_url: API server URL (default from FORECAST_API_URL env var)
            timeout: Request timeout in seconds
        """
        self.base_url = (base_url or os.getenv("FORECAST_API_URL", "http://localhost:8000")).rstrip("/")
        self.timeout = timeout
        self._last_error: Optional[str] = None

    @property
    def last_error(self) -> Optional[str]:
        """Get the last error message."""
        return self._last_error

    def is_available(self) -> bool:
        """
        Check if API server is running and model is loaded.

        Returns:
            True if server is healthy and model is loaded
        """
        try:
            resp = requests.get(f"{self.base_url}/health", timeout=5)
            if resp.status_code == 200:
                data = resp.json()
                return data.get("model_loaded", False)
            return False
        except requests.exceptions.RequestException as e:
            self._last_error = str(e)
            return False

    def get_health(self) -> Optional[Dict]:
        """
        Get health status from API.

        Returns:
            Health response dict or None on error
        """
        try:
            resp = requests.get(f"{self.base_url}/health", timeout=self.timeout)
            if resp.status_code == 200:
                return resp.json()
            self._last_error = f"HTTP {resp.status_code}"
            return None
        except requests.exceptions.RequestException as e:
            self._last_error = str(e)
            return None

    def get_model_info(self) -> Optional[Dict]:
        """
        Get model configuration and metadata.

        Returns:
            Model info dict or None on error
        """
        try:
            resp = requests.get(f"{self.base_url}/model/info", timeout=self.timeout)
            if resp.status_code == 200:
                return resp.json()
            self._last_error = f"HTTP {resp.status_code}"
            return None
        except requests.exceptions.RequestException as e:
            self._last_error = str(e)
            return None

    def get_available_series(self) -> List[str]:
        """
        Get list of available series from trained model.

        Returns:
            List of series IDs (e.g., ["node1_with_weather", ...])
        """
        try:
            resp = requests.get(f"{self.base_url}/dashboard/series", timeout=self.timeout)
            if resp.status_code == 200:
                return resp.json().get("series", [])
            self._last_error = f"HTTP {resp.status_code}"
            return []
        except requests.exceptions.RequestException as e:
            self._last_error = str(e)
            return []

    def simulate_forecast(
        self,
        series_id: str,
        step_hours: int = 24,
        window_index: Optional[int] = None
    ) -> Optional[Dict]:
        """
        Get simulated forecast using test data from the server.

        This endpoint returns TFT predictions for a window from the test set.
        Use window_index for sequential iteration through test data.

        Args:
            series_id: Node identifier (e.g., "node1_with_weather")
            step_hours: Hours between windows when stepping sequentially
            window_index: Optional window position (0 = first window).
                          If None, picks a random window.

        Returns:
            Dashboard-ready response with chart_data, summary, anomalies,
            and window_info for navigation. Returns dict with 'error' key on failure.
        """
        try:
            params = {"series_id": series_id, "step_hours": step_hours}
            if window_index is not None:
                params["window_index"] = window_index

            resp = requests.post(
                f"{self.base_url}/dashboard/simulate",
                params=params,
                timeout=self.timeout
            )
            if resp.status_code == 200:
                return resp.json()
            self._last_error = f"HTTP {resp.status_code}: {resp.text[:200]}"
            return {"error": self._last_error}
        except requests.exceptions.RequestException as e:
            self._last_error = str(e)
            return {"error": str(e)}

    def forecast_from_data(self, data: List[Dict], series_id: str = None) -> Optional[Dict]:
        """
        Get forecast from provided historical data.

        Args:
            data: List of data points (min 336 hours for encoder)
            series_id: Optional filter for specific series

        Returns:
            Dashboard-ready response or dict with 'error' key
        """
        try:
            resp = requests.post(
                f"{self.base_url}/dashboard/forecast",
                json={"data": data, "series_id": series_id},
                timeout=self.timeout
            )
            if resp.status_code == 200:
                return resp.json()
            self._last_error = f"HTTP {resp.status_code}: {resp.text[:200]}"
            return {"error": self._last_error}
        except requests.exceptions.RequestException as e:
            self._last_error = str(e)
            return {"error": str(e)}

    def get_metrics_history(self) -> Optional[Dict]:
        """
        Get historical prediction performance metrics.

        Returns:
            Metrics history dict or None on error
        """
        try:
            resp = requests.get(f"{self.base_url}/dashboard/metrics/history", timeout=self.timeout)
            if resp.status_code == 200:
                return resp.json()
            self._last_error = f"HTTP {resp.status_code}"
            return None
        except requests.exceptions.RequestException as e:
            self._last_error = str(e)
            return None
    
    def get_live_forecasts(self) -> Optional[Dict]:
        """
        Get cached live 72h forecast windows for all stations.
        """
        try:
            resp = requests.get(f"{self.base_url}/dashboard/live", timeout=self.timeout)
            if resp.status_code == 200:
                return resp.json()
            self._last_error = f"HTTP {resp.status_code}: {resp.text[:200]}"
            return {"error": self._last_error}
        except requests.exceptions.RequestException as e:
            self._last_error = str(e)
            return {"error": str(e)}


# Global client instance (lazy initialization)
_client: Optional[ForecastClient] = None


def get_client(base_url: str = None) -> ForecastClient:
    """
    Get or create a global ForecastClient instance.

    Args:
        base_url: Optional API URL (uses FORECAST_API_URL env var if not provided)

    Returns:
        ForecastClient instance
    """
    global _client
    if _client is None:
        _client = ForecastClient(base_url)
    return _client


def reset_client():
    """Reset the global client (useful for testing or reconfiguration)."""
    global _client
    _client = None
