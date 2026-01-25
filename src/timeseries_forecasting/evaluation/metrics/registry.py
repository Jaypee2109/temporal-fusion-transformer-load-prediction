"""
Metric Registry for dynamic metric management.

This module provides a registry pattern for metrics, similar to
PyTorch's loss function registration. Metrics are registered via
decorators and can be retrieved by name.

Usage:
    # Register a metric
    @MetricRegistry.register("mae", aliases=["mean_absolute_error"])
    class MAEMetric(PointMetric):
        ...

    # Get a metric instance
    mae = MetricRegistry.get("mae")

    # Get multiple metrics
    metrics = MetricRegistry.get_multiple(["mae", "rmse", "mape"])

    # List available metrics
    print(MetricRegistry.list_available())
"""

from typing import Dict, Type, List, Optional, Callable, Any
from .base import BaseMetric


class MetricRegistry:
    """
    Registry for metric classes following the factory pattern.

    This allows metrics to be registered at module load time and
    retrieved by name, making it easy to add new metrics without
    modifying the core evaluation code.
    """

    _registry: Dict[str, Type[BaseMetric]] = {}
    _aliases: Dict[str, str] = {}

    @classmethod
    def register(
        cls, name: str, aliases: Optional[List[str]] = None
    ) -> Callable[[Type[BaseMetric]], Type[BaseMetric]]:
        """
        Decorator to register a metric class.

        Args:
            name: Primary name for the metric (e.g., "mae")
            aliases: Optional list of alternative names (e.g., ["mean_absolute_error"])

        Returns:
            Decorator function

        Example:
            @MetricRegistry.register("mae", aliases=["mean_absolute_error"])
            class MAEMetric(PointMetric):
                ...
        """

        def decorator(metric_cls: Type[BaseMetric]) -> Type[BaseMetric]:
            cls._registry[name.lower()] = metric_cls
            if aliases:
                for alias in aliases:
                    cls._aliases[alias.lower()] = name.lower()
            return metric_cls

        return decorator

    @classmethod
    def get(cls, name: str, **kwargs: Any) -> BaseMetric:
        """
        Get a metric instance by name.

        Args:
            name: Metric name or alias
            **kwargs: Arguments passed to metric constructor

        Returns:
            Metric instance

        Raises:
            ValueError: If metric name is not found
        """
        name_lower = name.lower()

        # Check aliases first
        if name_lower in cls._aliases:
            name_lower = cls._aliases[name_lower]

        if name_lower not in cls._registry:
            available = list(cls._registry.keys())
            raise ValueError(f"Unknown metric: {name}. Available: {available}")

        return cls._registry[name_lower](**kwargs)

    @classmethod
    def get_multiple(cls, names: List[str], **kwargs: Any) -> List[BaseMetric]:
        """
        Get multiple metric instances.

        Args:
            names: List of metric names
            **kwargs: Arguments passed to all metric constructors

        Returns:
            List of metric instances
        """
        return [cls.get(name, **kwargs) for name in names]

    @classmethod
    def list_available(cls) -> Dict[str, Dict[str, Any]]:
        """
        List all available metrics with their properties.

        Returns:
            Dict mapping metric names to their properties:
            {
                "mae": {
                    "requires_quantiles": False,
                    "higher_is_better": False,
                    "class": "MAEMetric",
                    "aliases": ["mean_absolute_error"]
                },
                ...
            }
        """
        result = {}
        for name, metric_cls in cls._registry.items():
            # Instantiate temporarily to get properties
            instance = metric_cls()
            # Find aliases for this metric
            metric_aliases = [
                alias for alias, target in cls._aliases.items() if target == name
            ]
            result[name] = {
                "requires_quantiles": instance.requires_quantiles,
                "higher_is_better": instance.higher_is_better,
                "class": metric_cls.__name__,
                "aliases": metric_aliases,
            }
        return result

    @classmethod
    def get_point_metrics(cls) -> List[str]:
        """Get names of all point metrics (no quantiles required)."""
        return [
            name
            for name, metric_cls in cls._registry.items()
            if not metric_cls().requires_quantiles
        ]

    @classmethod
    def get_quantile_metrics(cls) -> List[str]:
        """Get names of all quantile metrics."""
        return [
            name
            for name, metric_cls in cls._registry.items()
            if metric_cls().requires_quantiles
        ]

    @classmethod
    def is_registered(cls, name: str) -> bool:
        """Check if a metric is registered."""
        name_lower = name.lower()
        return name_lower in cls._registry or name_lower in cls._aliases

    @classmethod
    def clear(cls) -> None:
        """Clear all registered metrics (useful for testing)."""
        cls._registry.clear()
        cls._aliases.clear()
