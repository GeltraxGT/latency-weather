"""Core tests for Latency Weather (Slice A). Deterministic, no network."""

import json
import math
import random
import unittest
from collections import deque

from latencyweather import (
    Forecaster,
    LatencyField,
    Link,
    WeatherSystem,
    dijkstra,
    make_scenario,
    persistence,
    route_cost,
    run_benchmark,
    score,
    skill,
)


def storm(**overrides):
    params = dict(
        kind="storm",
        x=50.0,
        y=50.0,
        vx=0.0,
        vy=0.0,
        radius=10.0,
        intensity_ms=80.0,
        born=0.0,
        life=100.0,
    )
    params.update(overrides)
    return WeatherSystem(**params)


class TestWeatherField(unittest.TestCase):
    def test_latency_never_below_base(self):
        scenario = make_scenario(seed=42)
        for t in (0.0, 60.0, 200.0, 420.0, 600.0):
            latencies = scenario.field.latencies(t)
            self.assertEqual(set(latencies), {link.id for link in scenario.links})
            for link in scenario.links:
                self.assertGreaterEqual(latencies[link.id], link.base_ms)

    def test_storm_raises_latency_near_centre(self):
        near = Link(id="near", a="n0", b="n1", base_ms=10.0, x=50.0, y=50.0)
        far = Link(id="far", a="n1", b="n2", base_ms=10.0, x=0.0, y=0.0)
        field = LatencyField([near, far], [storm()])
        # Mid-life (envelope 1) at the centre: base + full intensity.
        self.assertAlmostEqual(field.latency("near", 50.0), 90.0)
        # Far from the centre the storm barely registers.
        self.assertLess(field.latency("far", 50.0), 10.01)
        self.assertGreater(
            field.latency("near", 50.0), field.latency("far", 50.0)
        )
        # Before it is born / after it dies there is no overhead.
        self.assertEqual(field.latency("near", -10.0), 10.0)
        self.assertEqual(field.latency("near", 200.0), 10.0)

    def test_envelope_ramps_and_decays(self):
        system = storm(born=0.0, life=100.0)
        self.assertEqual(system.envelope(-1.0), 0.0)
        self.assertEqual(system.envelope(0.0), 0.0)
        self.assertAlmostEqual(system.envelope(10.0), 0.5)   # ramp: first 20%
        self.assertAlmostEqual(system.envelope(20.0), 1.0)
        self.assertAlmostEqual(system.envelope(50.0), 1.0)   # full strength
        self.assertAlmostEqual(system.envelope(70.0), 1.0)
        self.assertAlmostEqual(system.envelope(85.0), 0.5)   # decay: last 30%
        self.assertAlmostEqual(system.envelope(100.0), 0.0)
        self.assertEqual(system.envelope(101.0), 0.0)
        ramp = [system.envelope(t) for t in range(0, 21, 2)]
        self.assertEqual(ramp, sorted(ramp))
        decay = [system.envelope(t) for t in range(70, 101, 3)]
        self.assertEqual(decay, sorted(decay, reverse=True))

    def test_centre_moves_linearly_from_birth_position(self):
        system = storm(x=10.0, y=20.0, vx=0.1, vy=-0.05, born=100.0, life=500.0)
        self.assertEqual(system.centre(100.0), (10.0, 20.0))
        cx, cy = system.centre(200.0)
        self.assertAlmostEqual(cx, 20.0)
        self.assertAlmostEqual(cy, 15.0)

    def test_sample_positive_and_noise_free_is_true(self):
        scenario = make_scenario(seed=3)
        rng = random.Random(0)
        for link in scenario.links:
            self.assertEqual(
                scenario.field.sample(link.id, 100.0, rng, noise=0.0),
                scenario.field.latency(link.id, 100.0),
            )
            for _ in range(20):
                self.assertGreater(scenario.field.sample(link.id, 100.0, rng), 0.0)


class TestScenario(unittest.TestCase):
    def test_deterministic_for_same_seed(self):
        first = make_scenario(seed=42)
        second = make_scenario(seed=42)
        self.assertEqual(first.nodes, second.nodes)
        self.assertEqual(first.links, second.links)
        self.assertEqual(first.systems, second.systems)
        self.assertEqual(first.duration, second.duration)
        self.assertNotEqual(first.nodes, make_scenario(seed=43).nodes)

    def test_graph_connected_and_links_well_formed(self):
        for seed in (0, 1, 42, 2026):
            scenario = make_scenario(seed=seed)
            adjacency = {node: set() for node in scenario.nodes}
            seen_pairs = set()
            for link in scenario.links:
                self.assertIn(link.a, scenario.nodes)
                self.assertIn(link.b, scenario.nodes)
                self.assertNotEqual(link.a, link.b)
                pair = frozenset((link.a, link.b))
                self.assertNotIn(pair, seen_pairs)
                seen_pairs.add(pair)
                adjacency[link.a].add(link.b)
                adjacency[link.b].add(link.a)
                self.assertGreater(link.base_ms, 0.0)
                self.assertTrue(0.0 <= link.x <= 100.0)
                self.assertTrue(0.0 <= link.y <= 100.0)
            start = next(iter(scenario.nodes))
            reached = {start}
            queue = deque([start])
            while queue:
                node = queue.popleft()
                for neighbour in adjacency[node]:
                    if neighbour not in reached:
                        reached.add(neighbour)
                        queue.append(neighbour)
            self.assertEqual(reached, set(scenario.nodes))

    def test_system_kinds_and_shapes(self):
        scenario = make_scenario(seed=42, n_systems=6)
        kinds = [s.kind for s in scenario.systems]
        self.assertEqual(kinds.count("front"), 3)
        self.assertEqual(kinds.count("storm"), 3)
        for system in scenario.systems:
            if system.kind == "front":
                self.assertGreaterEqual(system.radius, 25.0)
            else:
                self.assertLessEqual(system.radius, 16.0)


class TestForecaster(unittest.TestCase):
    def _observed_forecaster(self):
        scenario = make_scenario(seed=42)
        forecaster = Forecaster(scenario.field)
        rng = random.Random(7)
        for t in range(0, 120, 10):
            forecaster.observe(float(t), rng)
        return scenario, forecaster

    def test_predict_finite_and_positive(self):
        scenario, forecaster = self._observed_forecaster()
        for horizon in (0, 30, 60, 120, 300, 3600):
            predictions = forecaster.predict_all(110.0, horizon)
            self.assertEqual(
                set(predictions), {link.id for link in scenario.links}
            )
            for value in predictions.values():
                self.assertTrue(math.isfinite(value))
                self.assertGreaterEqual(value, 1.0)

    def test_predict_requires_observations(self):
        scenario = make_scenario(seed=42)
        forecaster = Forecaster(scenario.field)
        with self.assertRaises(ValueError):
            forecaster.predict(scenario.links[0].id, 0.0, 60.0)
        forecaster.observe(0.0, random.Random(1))
        with self.assertRaises(ValueError):
            forecaster.predict(scenario.links[0].id, 0.0, -1.0)

    def test_observe_appends_history_and_returns_copy(self):
        scenario = make_scenario(seed=42)
        forecaster = Forecaster(scenario.field, noise=0.0)
        observed = forecaster.observe(0.0, random.Random(1))
        self.assertEqual(observed, scenario.field.latencies(0.0))
        observed.clear()
        self.assertEqual(len(forecaster.history), 1)
        self.assertEqual(forecaster.last_observed(), scenario.field.latencies(0.0))

    def test_persistence_is_a_copy_of_last(self):
        last = {"l0": 12.0, "l1": 30.0}
        forecast = persistence(last)
        self.assertEqual(forecast, last)
        forecast["l0"] = 0.0
        self.assertEqual(last["l0"], 12.0)

    def test_score_mae_rmse_n(self):
        result = score({"a": 10.0, "b": 20.0}, {"a": 12.0, "b": 16.0})
        self.assertEqual(result["n"], 2)
        self.assertAlmostEqual(result["mae"], 3.0)
        self.assertAlmostEqual(result["rmse"], math.sqrt(10.0))
        with self.assertRaises(ValueError):
            score({"a": 1.0}, {"b": 1.0})

    def test_skill_formula_including_negative(self):
        self.assertAlmostEqual(skill(2.0, 4.0), 0.5)
        self.assertAlmostEqual(skill(4.0, 4.0), 0.0)
        self.assertAlmostEqual(skill(6.0, 4.0), -0.5)  # worse than persistence
        self.assertAlmostEqual(skill(0.0, 4.0), 1.0)
        self.assertEqual(skill(0.0, 0.0), 0.0)


class TestRouting(unittest.TestCase):
    def _graph(self):
        nodes = {"a": (0.0, 0.0), "b": (50.0, 0.0), "c": (100.0, 0.0),
                 "isolated": (0.0, 100.0)}
        links = [
            Link(id="ab", a="a", b="b", base_ms=5.0, x=25.0, y=0.0),
            Link(id="bc", a="b", b="c", base_ms=5.0, x=75.0, y=0.0),
            Link(id="ac", a="a", b="c", base_ms=50.0, x=50.0, y=0.0),
        ]
        return nodes, links

    def test_dijkstra_picks_cheap_path(self):
        nodes, links = self._graph()
        weights = {"ab": 5.0, "bc": 5.0, "ac": 50.0}
        path_nodes, path_links, cost = dijkstra(nodes, links, weights, "a", "c")
        self.assertEqual(path_nodes, ["a", "b", "c"])
        self.assertEqual(path_links, ["ab", "bc"])
        self.assertAlmostEqual(cost, 10.0)
        # Undirected: the reverse route is the same links reversed.
        path_nodes, path_links, cost = dijkstra(nodes, links, weights, "c", "a")
        self.assertEqual(path_nodes, ["c", "b", "a"])
        self.assertEqual(path_links, ["bc", "ab"])
        self.assertAlmostEqual(cost, 10.0)
        # When the direct link is cheap, it wins.
        weights["ac"] = 1.0
        _, path_links, cost = dijkstra(nodes, links, weights, "a", "c")
        self.assertEqual(path_links, ["ac"])
        self.assertAlmostEqual(cost, 1.0)

    def test_dijkstra_unreachable_raises(self):
        nodes, links = self._graph()
        weights = {"ab": 5.0, "bc": 5.0, "ac": 50.0}
        with self.assertRaises(ValueError):
            dijkstra(nodes, links, weights, "a", "isolated")
        with self.assertRaises(ValueError):
            dijkstra(nodes, links, weights, "a", "nowhere")

    def test_dijkstra_same_node_is_empty_route(self):
        nodes, links = self._graph()
        self.assertEqual(
            dijkstra(nodes, links, {"ab": 1.0, "bc": 1.0, "ac": 1.0}, "a", "a"),
            (["a"], [], 0.0),
        )

    def test_route_cost_traverses_sequentially(self):
        calls = []

        class StubField:
            def latency(self, link_id, t):
                calls.append((link_id, t))
                return {"first": 2000.0, "second": 500.0}[link_id]

        total = route_cost(StubField(), ["first", "second"], 10.0)
        self.assertEqual(total, 2500.0)
        # Second link is evaluated at arrival: 10s + 2000ms/1000 = 12s.
        self.assertEqual(calls, [("first", 10.0), ("second", 12.0)])
        self.assertEqual(route_cost(StubField(), [], 10.0), 0.0)

    def test_route_cost_on_real_field(self):
        scenario = make_scenario(seed=42)
        node_ids = sorted(scenario.nodes)
        _, path_links, _ = dijkstra(
            scenario.nodes,
            scenario.links,
            scenario.field.latencies(0.0),
            node_ids[0],
            node_ids[-1],
        )
        cost = route_cost(scenario.field, path_links, 0.0)
        self.assertTrue(math.isfinite(cost))
        self.assertGreater(cost, 0.0)


class TestBenchmark(unittest.TestCase):
    def test_run_benchmark_shape(self):
        result = run_benchmark()
        self.assertEqual(result["seed"], 42)
        self.assertEqual(result["duration"], 600.0)
        self.assertEqual(
            set(result["routing"]), {"reactive", "forecast", "oracle"}
        )
        for strategy in result["routing"].values():
            self.assertEqual(set(strategy), {"mean_ms", "p95_ms"})
            self.assertTrue(math.isfinite(strategy["mean_ms"]))
            self.assertGreater(strategy["mean_ms"], 0.0)
            self.assertGreaterEqual(strategy["p95_ms"], strategy["mean_ms"] * 0.5)
        self.assertEqual(
            set(result["forecast_skill"]), {"30", "60", "120", "300"}
        )
        self.assertGreater(result["n_routes"], 0)
        json.dumps(result)  # must be JSON-serialisable

    def test_forecast_skill_computed_vs_persistence(self):
        result = run_benchmark(seed=42, duration=300.0, step=10.0)
        for entry in result["forecast_skill"].values():
            self.assertEqual(
                set(entry), {"mae", "mae_persistence", "skill"}
            )
            self.assertGreater(entry["mae"], 0.0)
            self.assertGreater(entry["mae_persistence"], 0.0)
            # Skill is 1 - mae/mae_persistence, whatever its sign.
            self.assertAlmostEqual(
                entry["skill"],
                1.0 - entry["mae"] / entry["mae_persistence"],
            )

    def test_run_benchmark_deterministic(self):
        first = run_benchmark(seed=99, duration=180.0, step=10.0)
        second = run_benchmark(seed=99, duration=180.0, step=10.0)
        self.assertEqual(first, second)
        other = run_benchmark(seed=100, duration=180.0, step=10.0)
        self.assertNotEqual(first["routing"], other["routing"])


if __name__ == "__main__":
    unittest.main()
