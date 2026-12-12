"""Latency forecasting from noisy observations only.

The :class:`Forecaster` never reads the true weather systems.  It sees the
field exclusively through noisy samples taken in :meth:`Forecaster.observe`
(the link ids are known topology, nothing more), and extrapolates from that
history.

Method (stated honestly, it is deliberately simple): damped trend
extrapolation.  A least-squares slope is fitted over the most recent K
samples of a link, shrunk toward zero to allow for observation noise, and
projected forward over an *effective* horizon ``tau * (1 - exp(-h/tau))``
that saturates instead of growing linearly with the requested horizon.  The
result is blended toward the link's long-run observed mean, with the blend
weight growing with horizon, and clamped to at least 1.0 ms (the true base
latency is unknown to the forecaster).  Whether this beats persistence is an
empirical question answered by :func:`skill` — including when the answer is
no.
"""

from __future__ import annotations

import math
import random

from .weather import LatencyField

__all__ = ["Forecaster", "persistence", "score", "skill"]

_RECENT_K = 8          # samples used for the trend fit
_SLOPE_SHRINKAGE = 0.7  # discount the fitted slope for observation noise
_TAU = 120.0           # seconds; trend projection saturates beyond this
_BLEND_SCALE = 240.0   # seconds; horizon scale for blending to the mean
_MAX_BLEND = 0.5       # never blend more than half-way to the long-run mean
_MIN_FORECAST_MS = 1.0


class Forecaster:
    """Forecasts link latencies from noisy samples of a :class:`LatencyField`."""

    def __init__(self, field: LatencyField, noise: float = 0.08) -> None:
        self.field = field
        self.noise = noise
        # (t, {link_id: observed_ms}) in observation order.
        self.history: list[tuple[float, dict[str, float]]] = []

    def observe(self, t: float, rng: random.Random) -> dict[str, float]:
        """Sample every link at time ``t`` and append the result to history.

        Returns a copy of the observed latencies.
        """
        observed = {
            link.id: self.field.sample(link.id, t, rng, noise=self.noise)
            for link in self.field.links
        }
        self.history.append((t, observed))
        return dict(observed)

    def last_observed(self) -> dict[str, float]:
        """Most recent observed latencies (raises if nothing observed yet)."""
        if not self.history:
            raise ValueError("no observations yet; call observe() first")
        return dict(self.history[-1][1])

    def predict(self, link_id: str, t_now: float, horizon: float) -> float:
        """Forecast latency (ms) of ``link_id`` at ``t_now + horizon``.

        Uses only samples observed at or before ``t_now``.  Raises
        ``ValueError`` if the link has never been observed or ``horizon``
        is negative.
        """
        if horizon < 0:
            raise ValueError("horizon must be non-negative")
        series = [
            (t, obs[link_id])
            for t, obs in self.history
            if t <= t_now and link_id in obs
        ]
        if not series:
            raise ValueError(
                f"no observations for link {link_id!r} at or before t={t_now}"
            )

        values = [v for _, v in series]
        long_run_mean = sum(values) / len(values)
        last_t, last_value = series[-1]

        # Least-squares slope over the most recent K samples.
        recent = series[-_RECENT_K:]
        slope = 0.0
        fitted_at_last = last_value
        if len(recent) >= 2:
            n = len(recent)
            mean_t = sum(t for t, _ in recent) / n
            mean_v = sum(v for _, v in recent) / n
            denom = sum((t - mean_t) ** 2 for t, _ in recent)
            if denom > 0:
                slope = (
                    sum((t - mean_t) * (v - mean_v) for t, v in recent) / denom
                )
                fitted_at_last = mean_v + slope * (last_t - mean_t)

        # Damped projection: effective horizon saturates at _TAU seconds.
        effective_horizon = _TAU * (1.0 - math.exp(-horizon / _TAU))
        # Age of the last sample also counts toward the projection distance.
        age = max(0.0, t_now - last_t)
        trend = fitted_at_last + _SLOPE_SHRINKAGE * slope * (
            effective_horizon + age
        )

        blend = _MAX_BLEND * horizon / (horizon + _BLEND_SCALE)
        forecast = (1.0 - blend) * trend + blend * long_run_mean

        # Keep the forecast finite and sane: at least 1 ms (base is unknown
        # to the forecaster), at most twice the worst thing ever observed
        # plus headroom, so a noisy slope cannot extrapolate to absurdity.
        cap = 2.0 * max(values) + 50.0
        return min(max(forecast, _MIN_FORECAST_MS), cap)

    def predict_all(self, t_now: float, horizon: float) -> dict[str, float]:
        """Forecast every link at ``t_now + horizon``, keyed by link id."""
        return {
            link.id: self.predict(link.id, t_now, horizon)
            for link in self.field.links
        }


def persistence(history_last: dict[str, float]) -> dict[str, float]:
    """Persistence baseline forecast: the future equals the last observation."""
    return dict(history_last)


def score(forecast: dict[str, float], actual: dict[str, float]) -> dict:
    """Score a forecast against actuals over their common link ids.

    Returns ``{"mae": ..., "rmse": ..., "n": ...}`` (ms).  Raises
    ``ValueError`` if there is nothing in common to score.
    """
    common = [link_id for link_id in forecast if link_id in actual]
    if not common:
        raise ValueError("forecast and actual share no link ids")
    errors = [forecast[link_id] - actual[link_id] for link_id in common]
    mae = sum(abs(e) for e in errors) / len(errors)
    rmse = math.sqrt(sum(e * e for e in errors) / len(errors))
    return {"mae": mae, "rmse": rmse, "n": len(errors)}


def skill(mae_model: float, mae_persistence: float) -> float:
    """Forecast skill vs persistence: ``1 - mae_model / mae_persistence``.

    0 means no better than persistence, positive means better, and negative
    values (worse than persistence) are reported as-is.  If persistence is
    perfect (MAE 0), skill is 0 when the model is also perfect and ``-inf``
    otherwise.
    """
    if mae_model < 0 or mae_persistence < 0:
        raise ValueError("MAE values must be non-negative")
    if mae_persistence == 0.0:
        return 0.0 if mae_model == 0.0 else float("-inf")
    return 1.0 - mae_model / mae_persistence
