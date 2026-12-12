"""Synthetic latency-weather model.

Link latency is modelled as weather systems (fronts and storms) moving over a
network map.  This is synthetic weather, labelled as such: a research toy
about forecasting and routing, not a model of any real network.

Map coordinates are on a 0..100 x 0..100 plane.  Times are in seconds and
latencies in milliseconds throughout the package.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field as _dc_field

__all__ = ["Link", "WeatherSystem", "LatencyField", "Scenario", "make_scenario"]


@dataclass(frozen=True)
class Link:
    """An undirected network link.

    ``x``/``y`` are the link midpoint on the 0..100 x 0..100 map and
    ``base_ms`` is its latency with no weather overhead.
    """

    id: str
    a: str
    b: str
    base_ms: float
    x: float
    y: float


@dataclass
class WeatherSystem:
    """A moving front or storm.

    The centre is at ``(x, y)`` at time ``born`` and moves linearly with
    velocity ``(vx, vy)`` (map units per second).  Intensity follows an
    envelope over the system's life: it ramps up over the first 20% of
    ``life``, is at full strength in the middle, and decays over the last
    30%.  Outside ``[born, born + life]`` the contribution is zero.

    Fronts conventionally have a large ``radius`` and moderate
    ``intensity_ms``; storms a small radius and high intensity.  The
    contribution at distance ``d`` from the centre is::

        intensity_ms * envelope(t) * exp(-(d / radius) ** 2)
    """

    kind: str
    x: float
    y: float
    vx: float
    vy: float
    radius: float
    intensity_ms: float
    born: float
    life: float

    def __post_init__(self) -> None:
        if self.kind not in ("front", "storm"):
            raise ValueError(f"unknown weather system kind: {self.kind!r}")
        if self.radius <= 0:
            raise ValueError("radius must be positive")
        if self.life <= 0:
            raise ValueError("life must be positive")
        if self.intensity_ms < 0:
            raise ValueError("intensity_ms must be non-negative")

    def envelope(self, t: float) -> float:
        """Intensity envelope in [0, 1] at time ``t``.

        Linear ramp up over the first 20% of life, flat in the middle,
        linear decay over the last 30%.
        """
        age = t - self.born
        if age < 0.0 or age > self.life:
            return 0.0
        frac = age / self.life
        if frac < 0.2:
            return frac / 0.2
        if frac > 0.7:
            return (1.0 - frac) / 0.3
        return 1.0

    def centre(self, t: float) -> tuple[float, float]:
        """Centre position at time ``t`` (``(x, y)`` at ``born``, moving linearly)."""
        age = t - self.born
        return (self.x + self.vx * age, self.y + self.vy * age)

    def contribution(self, x: float, y: float, t: float) -> float:
        """Latency overhead (ms) contributed at map point ``(x, y)``, time ``t``."""
        env = self.envelope(t)
        if env == 0.0 or self.intensity_ms == 0.0:
            return 0.0
        cx, cy = self.centre(t)
        d = math.hypot(x - cx, y - cy)
        return self.intensity_ms * env * math.exp(-((d / self.radius) ** 2))


class LatencyField:
    """True latency of every link as a function of time.

    ``latency(link_id, t)`` is the link's base latency plus the sum of all
    weather-system contributions at the link midpoint, so it is always
    ``>= base_ms``.
    """

    def __init__(self, links: list[Link], systems: list[WeatherSystem]) -> None:
        self.links: list[Link] = list(links)
        self.systems: list[WeatherSystem] = list(systems)
        self._by_id: dict[str, Link] = {}
        for link in self.links:
            if link.id in self._by_id:
                raise ValueError(f"duplicate link id: {link.id!r}")
            self._by_id[link.id] = link

    def link(self, link_id: str) -> Link:
        """Return the :class:`Link` with ``link_id`` (raises ``KeyError``)."""
        return self._by_id[link_id]

    def latency(self, link_id: str, t: float) -> float:
        """True latency (ms) of ``link_id`` at time ``t``; always >= base."""
        link = self._by_id[link_id]
        overhead = sum(s.contribution(link.x, link.y, t) for s in self.systems)
        return link.base_ms + overhead

    def latencies(self, t: float) -> dict[str, float]:
        """True latency (ms) of every link at time ``t``, keyed by link id."""
        return {link.id: self.latency(link.id, t) for link in self.links}

    def sample(
        self, link_id: str, t: float, rng: random.Random, noise: float = 0.08
    ) -> float:
        """Noisy observation of ``link_id`` at time ``t``.

        Multiplicative lognormal-ish noise: ``true * exp(gauss(0, noise))``,
        clamped to stay strictly positive.  With ``noise=0`` this is the true
        latency.
        """
        true = self.latency(link_id, t)
        if noise == 0.0:
            return true
        observed = true * math.exp(rng.gauss(0.0, noise))
        return max(observed, 1e-6)


@dataclass
class Scenario:
    """A generated network plus its weather, over ``duration`` seconds."""

    nodes: dict[str, tuple[float, float]]
    links: list[Link]
    systems: list[WeatherSystem]
    duration: float
    field: LatencyField = _dc_field(repr=False)


def _connected_components(
    node_ids: list[str], pairs: set[tuple[int, int]]
) -> list[set[int]]:
    adjacency: dict[int, set[int]] = {i: set() for i in range(len(node_ids))}
    for i, j in pairs:
        adjacency[i].add(j)
        adjacency[j].add(i)
    seen: set[int] = set()
    components: list[set[int]] = []
    for start in range(len(node_ids)):
        if start in seen:
            continue
        stack = [start]
        component: set[int] = set()
        while stack:
            node = stack.pop()
            if node in component:
                continue
            component.add(node)
            stack.extend(adjacency[node] - component)
        seen |= component
        components.append(component)
    return components


def make_scenario(
    seed: int = 42,
    n_nodes: int = 12,
    n_systems: int = 6,
    duration: float = 600.0,
) -> Scenario:
    """Build a deterministic synthetic scenario from ``seed``.

    Nodes sit on a jittered grid over the 0..100 map.  Links connect each
    node's k nearest neighbours (k=3, undirected, deduplicated); if that
    leaves the graph disconnected, the shortest cross-component links are
    added until it is connected.  ``base_ms`` grows with link distance.
    Weather systems alternate fronts and storms with seeded parameters, some
    already active at ``t=0``.
    """
    if n_nodes < 2:
        raise ValueError("n_nodes must be at least 2")
    if n_systems < 0:
        raise ValueError("n_systems must be non-negative")
    if duration <= 0:
        raise ValueError("duration must be positive")

    rng = random.Random(seed)

    # --- nodes on a jittered grid -------------------------------------------
    cols = math.ceil(math.sqrt(n_nodes))
    rows = math.ceil(n_nodes / cols)
    positions: list[tuple[float, float]] = []
    for i in range(n_nodes):
        col, row = i % cols, i // cols
        # Cell centres spread over 10..90 so jitter stays on the map.
        cx = 10.0 + (80.0 * col / (cols - 1) if cols > 1 else 40.0)
        cy = 10.0 + (80.0 * row / (rows - 1) if rows > 1 else 40.0)
        cell = 80.0 / max(cols, rows)
        x = min(100.0, max(0.0, cx + rng.uniform(-0.28, 0.28) * cell))
        y = min(100.0, max(0.0, cy + rng.uniform(-0.28, 0.28) * cell))
        positions.append((x, y))
    node_ids = [f"n{i}" for i in range(n_nodes)]
    nodes = {node_ids[i]: positions[i] for i in range(n_nodes)}

    def distance(i: int, j: int) -> float:
        return math.hypot(
            positions[i][0] - positions[j][0], positions[i][1] - positions[j][1]
        )

    # --- links: k nearest neighbours, then bridge components ----------------
    k = min(3, n_nodes - 1)
    pairs: set[tuple[int, int]] = set()
    for i in range(n_nodes):
        nearest = sorted(
            (distance(i, j), j) for j in range(n_nodes) if j != i
        )[:k]
        for _, j in nearest:
            pairs.add((min(i, j), max(i, j)))

    while True:
        components = _connected_components(node_ids, pairs)
        if len(components) <= 1:
            break
        # Add the single shortest link between different components.
        owner = {}
        for idx, component in enumerate(components):
            for node in component:
                owner[node] = idx
        best: tuple[float, int, int] | None = None
        for i in range(n_nodes):
            for j in range(i + 1, n_nodes):
                if owner[i] != owner[j]:
                    candidate = (distance(i, j), i, j)
                    if best is None or candidate < best:
                        best = candidate
        assert best is not None  # >1 component implies a cross pair exists
        pairs.add((best[1], best[2]))

    links: list[Link] = []
    for idx, (i, j) in enumerate(sorted(pairs)):
        d = distance(i, j)
        links.append(
            Link(
                id=f"l{idx}",
                a=node_ids[i],
                b=node_ids[j],
                base_ms=2.0 + 0.35 * d,
                x=(positions[i][0] + positions[j][0]) / 2.0,
                y=(positions[i][1] + positions[j][1]) / 2.0,
            )
        )

    # --- weather systems ------------------------------------------------------
    systems: list[WeatherSystem] = []
    for i in range(n_systems):
        kind = "storm" if i % 2 else "front"
        angle = rng.uniform(0.0, 2.0 * math.pi)
        if kind == "front":
            radius = rng.uniform(25.0, 40.0)
            intensity = rng.uniform(15.0, 35.0)
            speed = rng.uniform(0.03, 0.08)
        else:
            radius = rng.uniform(8.0, 16.0)
            intensity = rng.uniform(50.0, 110.0)
            speed = rng.uniform(0.05, 0.12)
        systems.append(
            WeatherSystem(
                kind=kind,
                x=rng.uniform(5.0, 95.0),
                y=rng.uniform(5.0, 95.0),
                vx=speed * math.cos(angle),
                vy=speed * math.sin(angle),
                radius=radius,
                intensity_ms=intensity,
                # Some systems are already active at t=0; later ones form
                # during the scenario.
                born=rng.uniform(-0.25 * duration, 0.65 * duration),
                life=rng.uniform(0.35 * duration, 0.8 * duration),
            )
        )

    field = LatencyField(links, systems)
    return Scenario(
        nodes=nodes, links=links, systems=systems, duration=duration, field=field
    )
