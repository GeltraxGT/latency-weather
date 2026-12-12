"""Latency Weather: synthetic internet weather, forecast and routed around.

Link latency is modelled as fronts and storms moving over a network map; a
forecaster predicts congestion from noisy samples only, routing uses the
forecast, and accuracy is scored honestly against persistence.  Synthetic
weather, labelled synthetic — a research toy, not a production network tool.
"""

from .forecast import Forecaster, persistence, score, skill
from .routing import dijkstra, route_cost
from .sim import run_benchmark
from .weather import LatencyField, Link, Scenario, WeatherSystem, make_scenario

__version__ = "0.1.0"

__all__ = [
    "Link",
    "WeatherSystem",
    "LatencyField",
    "Scenario",
    "make_scenario",
    "Forecaster",
    "persistence",
    "score",
    "skill",
    "dijkstra",
    "route_cost",
    "run_benchmark",
    "__version__",
]
