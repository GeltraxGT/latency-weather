# Latency Weather — CONTRACT

Binding interface for parallel slices. Python 3.10+ stdlib only. No credentials, no backdating.

## Idea
Internet weather forecast: link latency is modelled as weather systems (fronts,
storms) moving over a network map. A forecaster predicts congestion; routing and
departure scheduling use the forecast. Forecast accuracy is scored honestly
against a persistence baseline ("tomorrow = today").

## Package `latencyweather/`

### `weather.py`
- `@dataclass(frozen=True) Link(id: str, a: str, b: str, base_ms: float, x: float, y: float)`
  `x,y` = link midpoint on a 0..100 x 0..100 map.
- `@dataclass WeatherSystem(kind: str, x: float, y: float, vx: float, vy: float, radius: float, intensity_ms: float, born: float, life: float)`
  kind in {"front", "storm"}; centre moves linearly; intensity envelope:
  ramp up first 20% of life, decay last 30%; contribution at distance d:
  `intensity_ms * envelope * exp(-(d/radius)**2)` (fronts: radius large, intensity
  moderate; storms: radius small, intensity high).
- `class LatencyField(links, systems)`:
  - `latency(link_id, t) -> float` = base + sum of system contributions (>= base).
  - `latencies(t) -> dict[str, float]`
  - `sample(link_id, t, rng, noise=0.08) -> float` noisy observation
    (multiplicative lognormal-ish via rng.gauss, clamped > 0).
- `make_scenario(seed=42, n_nodes=12, n_systems=6, duration=600.0) -> Scenario`
  deterministic. `Scenario` dataclass: `nodes: dict[str, tuple[float,float]]`,
  `links: list[Link]`, `systems: list[WeatherSystem]`, `duration: float`,
  `field: LatencyField`. Nodes on jittered grid; links connect k-nearest
  neighbours (undirected, deduped, graph connected); base_ms from distance.

### `forecast.py`
- `class Forecaster(field, noise=0.08)` — observes the field only through
  noisy samples (never reads true systems directly in `predict`):
  - `observe(t, rng)` samples every link at time t, appends to history.
  - `predict(link_id, t_now, horizon) -> float` forecast latency at
    `t_now + horizon`. Method: damped trend extrapolation from recent samples
    (least-squares slope over last K samples, damping factor by horizon) blended
    toward the link's long-run mean; never below base_ms... base unknown to
    forecaster: clamp at 1.0 ms. Document method honestly in SPEC.
  - `predict_all(t_now, horizon) -> dict[str, float]`
- `persistence(history_last: dict[str,float]) -> dict[str,float]` baseline.
- `score(forecast: dict, actual: dict) -> dict` with `mae`, `rmse`, `n`.
- `skill(mae_model, mae_persistence) -> float` = 1 - mae_model/mae_persistence
  (0 = no better than persistence; can be negative — report as-is).

### `routing.py`
- `dijkstra(nodes, links, weights: dict[str,float], src, dst) -> (path_nodes, path_links, cost)`
  weights keyed by link id; raises ValueError if unreachable.
- `route_cost(field, path_links, t_depart) -> float` true cost: traverse links
  sequentially, each link's latency evaluated at arrival time at that link
  (time in seconds, latency ms converted: arrival += latency/1000 — but weather
  moves slowly; still implement honestly).

### `sim.py`
- `run_benchmark(seed=42, duration=600.0, step=10.0, horizons=(30,60,120,300)) -> dict`
  Deterministic. Every `step` seconds: forecaster observes; for a set of
  src/dst pairs compare strategies:
  - `reactive`: route on last observed latencies.
  - `forecast`: route on forecast at horizon 60.
  - `persistence`: route on last observed (same weights as reactive — instead
    persistence is the forecast-scoring baseline; routing strategies are
    reactive / forecast / oracle).
  - `oracle`: route on true future latencies at departure+60.
  True cost via `route_cost`. Also forecast scoring per horizon vs persistence.
  Returns JSON-serialisable dict:
  `{"seed":…, "duration":…, "routing": {"reactive": {"mean_ms":…, "p95_ms":…},
  "forecast": {...}, "oracle": {...}}, "forecast_skill": {"30": {"mae":…,
  "mae_persistence":…, "skill":…}, ...}, "n_routes": …}`

## CLI `bin/weather` (executable, exit 0/2/1)
`demo` (short printed forecast + route comparison), `bench` (writes
`bench/results.json`, prints table), `forecast` (prints current map forecast).
Stdlib only. NOTE: API push may drop exec bit — integration fixes mode.

## SPEC.md (Slice B)
RFC-style, explicitly not an IETF document: weather model, forecast format
(link, issued_at, valid_at, predicted_ms, method), scoring (MAE/RMSE/skill vs
persistence), routing use, security/robustness (forecast manipulation, herd
behaviour — everyone routing around a storm creates a new storm), honest limits.

## Web demo `web/` + root `index.html` redirect (Slice C)
Self-contained, zero external resources, labelled simulation. Canvas weather map:
nodes/links coloured by latency, storm/front blobs moving, forecast-vs-actual
panel, route drawn for reactive vs forecast, play/pause/step, loading state,
reduced-motion + keyboard support, status in words not colour alone.
`index.html` at root redirects to `web/`.

## Tests `tests/` (unittest, discoverable)
Each slice adds its own `tests/test_<slice>.py`. All must pass on 3.10 + 3.12.
Deterministic seeds. No network.

## Honesty rules
Synthetic weather labelled synthetic everywhere. Forecast skill reported even if
negative. No fabricated numbers: bench/results.json generated by running the
real core at integration.
