# Latency Weather

Internet weather forecast: link latency modelled as weather systems — fronts and
storms drifting over a network map. A forecaster predicts congestion from noisy
samples; routing can react to the last observation or plan around the forecast.
Forecast accuracy is scored honestly against persistence ("tomorrow = today").

> **Synthetic weather, labelled synthetic.** A research toy about forecasting
> and routing, not a production network tool. No real network is measured.

**Live demo:** https://geltraxgt.github.io/latency-weather/
**Spec:** [SPEC.md](SPEC.md) · **Contract:** [CONTRACT.md](CONTRACT.md)

![Weather map demo](docs/screenshots/demo.png)
![Storms drifting over the map](docs/screenshots/weather.gif)

## How it works

- **Weather** (`latencyweather/weather.py`): each link has a base latency.
  Fronts (wide, moderate) and storms (narrow, intense) move linearly across the
  map; a system's contribution is `intensity × envelope × exp(−(d/radius)²)`,
  ramping up over the first 20% of its life and decaying over the last 30%.
- **Forecaster** (`forecast.py`): sees only noisy samples, never the true
  systems. Least-squares trend over recent samples, shrunk and damped, blended
  toward the link's long-run mean as the horizon grows.
- **Routing** (`routing.py`): Dijkstra over reactive (last observed), forecast
  (+60 s) or oracle weights; true cost is paid link by link at arrival times.
- **Scoring**: MAE/RMSE per horizon and skill = 1 − MAE/MAE_persistence.
  Negative skill is reported as-is.

## Benchmark (real run, seed 42, synthetic weather)

Reproduce: `./bin/weather bench` (writes `bench/results.json`).

Routing true cost over 7,920 route comparisons:

| strategy | mean ms | p95 ms |
|---|---:|---:|
| reactive | 41.55 | 75.06 |
| forecast (+60 s) | 41.98 | 76.69 |
| oracle (+60 s) | 42.75 | 80.90 |

Forecast skill vs persistence:

| horizon | MAE | MAE persistence | skill |
|---:|---:|---:|---:|
| 30 s | 2.81 | 2.94 | +0.043 |
| 60 s | 4.81 | 4.95 | +0.028 |
| 120 s | 8.86 | 8.86 | −0.000 |
| 300 s | 16.26 | 15.99 | −0.017 |

**Honest reading.** The forecast has small real skill at 30–60 s and none at
120 s+, going negative at 300 s — persistence is hard to beat when weather is
smooth. And forecast-guided routing *loses* to reactive here, as does the
oracle: routes are paid at departure, so weights describing departure+60 s are
clairvoyant about the wrong moment. A forecast helps when the decision horizon
matches the forecast horizon (departure scheduling, long transfers) — routing
immediately on a +60 s forecast is a category error this benchmark makes
visible. Other seeds can show negative skill at every horizon; no
tuning-to-seed was done.

## Quickstart

```sh
git clone https://github.com/GeltraxGT/latency-weather.git
cd latency-weather
./bin/weather demo
./bin/weather forecast
./bin/weather bench
python3 -m unittest discover -s tests -v
```

Python 3.10+ standard library only.

## Honest limits

Synthetic weather with smooth Gaussian systems — real congestion is burstier
and load-driven, and routing around a storm can create a new one (herd
behaviour, discussed in SPEC.md; the model has no load feedback, so that risk
is understated). Forecast skill is small and horizon-bounded. Single
implementation, no real telemetry ingestion, no auth. The web demo is a
labelled in-browser simulation mirroring the model in miniature.

## Future work

Departure scheduling by forecast (wait out the storm), horizon-matched routing
weights, ensemble forecasts with uncertainty, load feedback + herd damping,
real measurement ingestion, second implementation against SPEC.md.

MIT licensed.
