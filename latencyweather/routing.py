"""Routing over the network map, and the true cost of a route.

``dijkstra`` routes on a supplied weight per link (observed, forecast, or
oracle latencies — it does not care which).  ``route_cost`` then prices a
chosen route against the true field, traversing links sequentially: each
link's latency is evaluated at the arrival time at that link, with latency
in ms converted to seconds of travel time.  Weather moves slowly compared
with a single traversal, but the sequential evaluation is implemented
honestly regardless.
"""

from __future__ import annotations

import heapq
from collections.abc import Iterable, Mapping

from .weather import LatencyField, Link

__all__ = ["dijkstra", "route_cost"]


def dijkstra(
    nodes: Mapping[str, object] | Iterable[str],
    links: list[Link],
    weights: dict[str, float],
    src: str,
    dst: str,
) -> tuple[list[str], list[str], float]:
    """Shortest path from ``src`` to ``dst`` under per-link ``weights``.

    ``nodes`` may be a mapping keyed by node id (as in ``Scenario.nodes``)
    or any iterable of node ids.  Links are undirected.  Returns
    ``(path_nodes, path_links, cost)`` where ``cost`` is the sum of the
    traversed link weights.  Raises ``ValueError`` if ``src``/``dst`` is
    unknown, a weight is negative, or ``dst`` is unreachable.
    """
    node_ids = set(nodes.keys()) if isinstance(nodes, Mapping) else set(nodes)
    if src not in node_ids:
        raise ValueError(f"unknown source node: {src!r}")
    if dst not in node_ids:
        raise ValueError(f"unknown destination node: {dst!r}")
    if src == dst:
        return ([src], [], 0.0)

    adjacency: dict[str, list[tuple[str, str, float]]] = {n: [] for n in node_ids}
    for link in links:
        if link.id not in weights:
            raise ValueError(f"missing weight for link {link.id!r}")
        weight = weights[link.id]
        if weight < 0:
            raise ValueError(f"negative weight for link {link.id!r}: {weight}")
        if link.a not in adjacency or link.b not in adjacency:
            raise ValueError(f"link {link.id!r} references an unknown node")
        adjacency[link.a].append((link.b, link.id, weight))
        adjacency[link.b].append((link.a, link.id, weight))

    dist: dict[str, float] = {src: 0.0}
    prev: dict[str, tuple[str, str]] = {}  # node -> (previous node, link id)
    # Heap entries (cost, node) — node ids break ties deterministically.
    heap: list[tuple[float, str]] = [(0.0, src)]
    settled: set[str] = set()
    while heap:
        cost, node = heapq.heappop(heap)
        if node in settled:
            continue
        settled.add(node)
        if node == dst:
            break
        for neighbour, link_id, weight in adjacency[node]:
            new_cost = cost + weight
            if neighbour not in dist or new_cost < dist[neighbour]:
                dist[neighbour] = new_cost
                prev[neighbour] = (node, link_id)
                heapq.heappush(heap, (new_cost, neighbour))

    if dst not in dist:
        raise ValueError(f"node {dst!r} is unreachable from {src!r}")

    path_nodes = [dst]
    path_links: list[str] = []
    node = dst
    while node != src:
        previous, link_id = prev[node]
        path_links.append(link_id)
        path_nodes.append(previous)
        node = previous
    path_nodes.reverse()
    path_links.reverse()
    return (path_nodes, path_links, dist[dst])


def route_cost(field: LatencyField, path_links: list[str], t_depart: float) -> float:
    """True cost (ms) of traversing ``path_links`` departing at ``t_depart``.

    Links are traversed sequentially: each link's true latency is evaluated
    at the arrival time at that link, and arrival advances by
    ``latency_ms / 1000`` seconds per link.  An empty path costs 0.
    """
    total_ms = 0.0
    t = t_depart
    for link_id in path_links:
        latency_ms = field.latency(link_id, t)
        total_ms += latency_ms
        t += latency_ms / 1000.0
    return total_ms
