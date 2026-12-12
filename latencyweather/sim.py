"""Benchmark: does forecasting the weather beat reacting to it?

Every ``step`` seconds the forecaster observes the (synthetic) field through
noisy samples.  For every ordered pair of distinct nodes, three routing
strategies pick a route and pay its true sequential cost:

- ``reactive``: route on the last observed latencies;
- ``forecast``: route on the forecast for departure + 60s;
- ``oracle``: route on the true latencies at departure + 60s.

Note the timing honestly: the route is paid for at departure, so weights
describing departure + 60s (forecast or oracle) are not automatically better
than reacting to the present — the oracle is clairvoyant about the future,
not optimal for leaving now.  The benchmark reports whichever way it falls.

Forecast accuracy is scored per horizon against the persistence baseline
("tomorrow = today"): skill is reported as-is, including when negative.
Everything is deterministic for a given seed.
"""

from __future__ import annotations

import math
import random

from .forecast import Forecaster, persistence, skill
from .routing import dijkstra, route_cost
from .weather import make_scenario

__all__ = ["run_benchmark"]

_ROUTING_HORIZON = 60.0


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def _p95(values: list[float]) -> float:
    """95th percentile, nearest-rank method."""
    ordered = sorted(values)
    rank = max(1, math.ceil(0.95 * len(ordered)))
    return ordered[rank - 1]


def _horizon_key(horizon: float) -> str:
    return str(int(horizon)) if float(horizon).is_integer() else str(horizon)


def run_benchmark(
    seed: int = 42,
    duration: float = 600.0,
    step: float = 10.0,
    horizons: tuple[float, ...] = (30, 60, 120, 300),
) -> dict:
    """Run the deterministic benchmark and return a JSON-serialisable dict.

    Shape::

        {"seed": ..., "duration": ...,
         "routing": {"reactive": {"mean_ms": ..., "p95_ms": ...},
                     "forecast": {...}, "oracle": {...}},
         "forecast_skill": {"30": {"mae": ..., "mae_persistence": ...,
                                    "skill": ...}, ...},
         "n_routes": ...}

    ``n_routes`` counts the (time, src, dst) route comparisons made; each
    strategy routes that many times.  Forecast scoring for a horizon only
    includes issue times whose valid time lies within the scenario.
    """
    if duration <= 0:
        raise ValueError("duration must be positive")
    if step <= 0:
        raise ValueError("step must be positive")
    if any(h < 0 for h in horizons):
        raise ValueError("horizons must be non-negative")

    scenario = make_scenario(seed=seed, duration=duration)
    field = scenario.field
    forecaster = Forecaster(field)
    # Observation noise gets its own seeded stream, independent of scenario
    # generation, so results are reproducible run over run.
    rng = random.Random(seed * 1_000_003 + 17)

    node_ids = sorted(scenario.nodes)
    pairs = [(src, dst) for src in node_ids for dst in node_ids if src != dst]

    costs: dict[str, list[float]] = {"reactive": [], "forecast": [], "oracle": []}
    abs_errors: dict[float, list[float]] = {h: [] for h in horizons}
    abs_errors_persistence: dict[float, list[float]] = {h: [] for h in horizons}
    n_routes = 0

    t = 0.0
    while t < duration:
        observed = forecaster.observe(t, rng)

        # --- forecast scoring vs persistence, per horizon -------------------
        baseline = persistence(observed)
        for horizon in horizons:
            if t + horizon > duration:
                continue
            forecast = forecaster.predict_all(t, horizon)
            actual = field.latencies(t + horizon)
            for link_id, actual_ms in actual.items():
                abs_errors[horizon].append(abs(forecast[link_id] - actual_ms))
                abs_errors_persistence[horizon].append(
                    abs(baseline[link_id] - actual_ms)
                )

        # --- routing strategies ---------------------------------------------
        weights = {
            "reactive": observed,
            "forecast": forecaster.predict_all(t, _ROUTING_HORIZON),
            "oracle": field.latencies(t + _ROUTING_HORIZON),
        }
        for src, dst in pairs:
            for strategy, strategy_weights in weights.items():
                _, path_links, _ = dijkstra(
                    scenario.nodes, scenario.links, strategy_weights, src, dst
                )
                costs[strategy].append(route_cost(field, path_links, t))
            n_routes += 1

        t += step

    forecast_skill: dict[str, dict] = {}
    for horizon in horizons:
        errors = abs_errors[horizon]
        errors_persistence = abs_errors_persistence[horizon]
        if errors:
            mae = _mean(errors)
            mae_persistence = _mean(errors_persistence)
            skill_value = skill(mae, mae_persistence)
            if not math.isfinite(skill_value):
                # Only possible if persistence were perfect while the model
                # was not; keep the result JSON-serialisable and honest.
                skill_value = -1.0 if mae > 0 else 0.0
        else:
            mae = mae_persistence = skill_value = 0.0
        forecast_skill[_horizon_key(horizon)] = {
            "mae": mae,
            "mae_persistence": mae_persistence,
            "skill": skill_value,
        }

    return {
        "seed": seed,
        "duration": duration,
        "routing": {
            strategy: {"mean_ms": _mean(values), "p95_ms": _p95(values)}
            for strategy, values in costs.items()
        },
        "forecast_skill": forecast_skill,
        "n_routes": n_routes,
    }
