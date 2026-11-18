"""Parallel-aware bridge edges, bridge segments, and cumulative bridge exposure.

In an undirected multigraph ``G = (V, E)``, a physical strand ``e = (u, v, k)``
is a *bridge* if and only if removing that single keyed edge increases the
number of connected components. Equivalently:
1. ``(u, v)`` is a bridge of the underlying simple graph, AND
2. exactly one physical strand connects ``u`` and ``v`` in ``G``.

Adjacent bridge edges are chained through degree-2 vertices of the bridge-only
subgraph to form maximal *bridge segments*, whose contour length is the sum of
their constituent covalent-bond strand lengths (``strand_length_bonds``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple

import networkx as nx
import numpy as np

from nepoly.graph import canonical_bond


@dataclass(slots=True)
class BridgeAnalysis:
    """Summary of parallel-aware bridge edges and maximal bridge segments."""

    bridge_edges: List[Tuple[int, int, object, dict]]
    projected_simple_bridge_pairs: set[Tuple[int, int]]
    parallel_invalidated_pairs: set[Tuple[int, int]]
    segment_lengths_bonds: List[int]
    edge_lengths_bonds: List[int]
    total_strand_edges: int

    @property
    def n_bridge_edges(self) -> int:
        return len(self.bridge_edges)

    @property
    def bridge_fraction(self) -> float:
        return self.n_bridge_edges / self.total_strand_edges if self.total_strand_edges else 0.0

    @property
    def n_bridge_segments(self) -> int:
        return len(self.segment_lengths_bonds)

    @property
    def mean_segment_length(self) -> float:
        return float(np.mean(self.segment_lengths_bonds)) if self.segment_lengths_bonds else 0.0

    @property
    def median_segment_length(self) -> float:
        return float(np.median(self.segment_lengths_bonds)) if self.segment_lengths_bonds else 0.0

    @property
    def max_segment_length(self) -> int:
        return max(self.segment_lengths_bonds) if self.segment_lengths_bonds else 0

    @property
    def mean_edge_length(self) -> float:
        return float(np.mean(self.edge_lengths_bonds)) if self.edge_lengths_bonds else 0.0

    def to_dict(self) -> dict[str, float | int]:
        return {
            "physical_strand_edges": self.total_strand_edges,
            "projected_simple_bridge_pairs": len(self.projected_simple_bridge_pairs),
            "parallel_invalidated_bridge_pairs": len(self.parallel_invalidated_pairs),
            "parallel_aware_bridge_edges": self.n_bridge_edges,
            "parallel_aware_bridge_fraction": self.bridge_fraction,
            "parallel_aware_bridge_segments": self.n_bridge_segments,
            "mean_bridge_segment_length_bonds": self.mean_segment_length,
            "median_bridge_segment_length_bonds": self.median_segment_length,
            "max_bridge_segment_length_bonds": self.max_segment_length,
            "mean_bridge_edge_length_bonds": self.mean_edge_length,
        }


def find_parallel_aware_bridges(
    multigraph: nx.MultiGraph,
) -> Tuple[List[Tuple[int, int, object, dict]], set[Tuple[int, int]], set[Tuple[int, int]]]:
    """Identify true bridge edges in an undirected NePoly multigraph."""

    simple = nx.Graph()
    simple.add_nodes_from(multigraph.nodes(data=True))
    simple.add_edges_from((u, v) for u, v in multigraph.edges())

    projected_pairs = {canonical_bond(int(u), int(v)) for u, v in nx.bridges(simple)}
    invalidated_pairs = {
        pair for pair in projected_pairs if multigraph.number_of_edges(*pair) > 1
    }

    bridge_edges: List[Tuple[int, int, object, dict]] = []
    for u, v, key, attrs in multigraph.edges(keys=True, data=True):
        pair = canonical_bond(int(u), int(v))
        if pair in projected_pairs and multigraph.number_of_edges(*pair) == 1:
            bridge_edges.append((int(u), int(v), key, dict(attrs)))
    return bridge_edges, projected_pairs, invalidated_pairs


def maximal_bridge_segment_lengths(
    bridge_edges: Iterable[Tuple[int, int, object, dict]],
) -> List[int]:
    """Join adjacent bridge edges through degree-2 vertices of the bridge subgraph."""

    bridge_graph = nx.Graph()
    for u, v, _, attrs in bridge_edges:
        bridge_graph.add_edge(
            int(u),
            int(v),
            strand_length_bonds=int(attrs.get("strand_length_bonds", 1)),
        )
    if bridge_graph.number_of_edges() == 0:
        return []

    degrees = dict(bridge_graph.degree())
    endpoints = sorted(node for node, deg in degrees.items() if deg != 2)
    visited: set[Tuple[int, int]] = set()
    lengths: List[int] = []

    for start in endpoints:
        for neighbor in sorted(bridge_graph.neighbors(start)):
            edge = canonical_bond(start, neighbor)
            if edge in visited:
                continue
            visited.add(edge)
            length = int(bridge_graph[start][neighbor]["strand_length_bonds"])
            previous, current = start, neighbor
            while degrees[current] == 2:
                next_nodes = [n for n in bridge_graph.neighbors(current) if n != previous]
                if not next_nodes:
                    break
                nxt = next_nodes[0]
                next_edge = canonical_bond(current, nxt)
                if next_edge in visited:
                    break
                visited.add(next_edge)
                length += int(bridge_graph[current][nxt]["strand_length_bonds"])
                previous, current = current, nxt
            lengths.append(length)

    if not lengths:
        lengths = [
            int(attrs.get("strand_length_bonds", 1))
            for _, _, attrs in bridge_graph.edges(data=True)
        ]
    return lengths


def analyze_bridges(multigraph: nx.MultiGraph) -> BridgeAnalysis:
    """Compute parallel-aware bridge edges and maximal bridge-segment statistics."""

    bridge_edges, projected_pairs, invalidated_pairs = find_parallel_aware_bridges(multigraph)
    segment_lengths = maximal_bridge_segment_lengths(bridge_edges)
    edge_lengths = [int(attrs.get("strand_length_bonds", 1)) for _, _, _, attrs in bridge_edges]
    return BridgeAnalysis(
        bridge_edges=bridge_edges,
        projected_simple_bridge_pairs=projected_pairs,
        parallel_invalidated_pairs=invalidated_pairs,
        segment_lengths_bonds=segment_lengths,
        edge_lengths_bonds=edge_lengths,
        total_strand_edges=multigraph.number_of_edges(),
    )


def cumulative_bridge_exposure(
    cure_values: Sequence[float],
    mean_segment_lengths: Sequence[float],
    *,
    upper_cure: float | None = None,
) -> float:
    """Integrate mean bridge-segment contour length over cure via the trapezoidal rule.

    Parameters
    ----------
    cure_values:
        Cure fractions or percentages along a trajectory (sorted ascending).
    mean_segment_lengths:
        Mean bridge-segment contour length (in covalent bonds) at each cure point.
    upper_cure:
        Optional upper integration limit (e.g. ``chi_C`` or a matched checkpoint).
        If ``upper_cure`` lies between two sampled points, the integrand is
        linearly interpolated at ``upper_cure``.
    """

    if len(cure_values) != len(mean_segment_lengths):
        raise ValueError("cure_values and mean_segment_lengths must have equal length.")
    if len(cure_values) < 2:
        return 0.0

    order = np.argsort(np.asarray(cure_values, dtype=float))
    xs = np.asarray(cure_values, dtype=float)[order]
    ys = np.asarray(mean_segment_lengths, dtype=float)[order]

    if upper_cure is not None:
        if upper_cure <= xs[0]:
            return 0.0
        if upper_cure < xs[-1]:
            mask = xs < upper_cure
            y_end = float(np.interp(upper_cure, xs, ys))
            xs = np.append(xs[mask], float(upper_cure))
            ys = np.append(ys[mask], y_end)

    trapz = getattr(np, "trapezoid", None) or np.trapz
    return float(trapz(ys, xs))
