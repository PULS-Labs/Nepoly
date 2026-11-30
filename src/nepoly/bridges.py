"""Parallel-aware bridge super edges, bridge strands, and cumulative bridge exposure.

In an undirected multigraph ``G = (V, E)``, a super edge ``e = (u, v, k)`` is a
*bridge* if and only if removing that single keyed edge increases the number of
connected components. Equivalently:
1. ``(u, v)`` is a bridge of the underlying simple graph, AND
2. exactly one super edge connects ``u`` and ``v`` in ``G``.

Adjacent bridge super edges are chained through degree-2 super nodes of the
bridge-only subgraph to form maximal *bridge strands*, whose contour length is
the sum of their constituent backbone-bond segment lengths (``strand_length_bonds``).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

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

    @property
    def n_junctions_on_bridges(self) -> int:
        nodes: set[int] = set()
        for u, v, _, _ in self.bridge_edges:
            nodes.add(int(u))
            nodes.add(int(v))
        return len(nodes)

    def to_dict(self) -> dict[str, float | int]:
        return {
            "physical_strand_edges": self.total_strand_edges,
            "projected_simple_bridge_pairs": len(self.projected_simple_bridge_pairs),
            "parallel_invalidated_bridge_pairs": len(self.parallel_invalidated_pairs),
            "parallel_aware_bridge_edges": self.n_bridge_edges,
            "parallel_aware_bridge_fraction": self.bridge_fraction,
            "parallel_aware_bridge_segments": self.n_bridge_segments,
            "n_junctions_on_bridges": self.n_junctions_on_bridges,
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

    bridge_graph = nx.MultiGraph()
    for idx, (u, v, key, attrs) in enumerate(bridge_edges):
        edge_key = key if key is not None else f"_idx_{idx}"
        bridge_graph.add_edge(
            int(u),
            int(v),
            key=edge_key,
            strand_length_bonds=int(attrs.get("strand_length_bonds", 1)),
        )
    if bridge_graph.number_of_edges() == 0:
        return []

    degrees = dict(bridge_graph.degree())
    endpoints = sorted(node for node, deg in degrees.items() if deg != 2)
    visited: set[Tuple[int, int, object]] = set()
    lengths: List[int] = []

    for start in endpoints:
        for _, neighbor, key, attrs in sorted(
            bridge_graph.edges(start, keys=True, data=True),
            key=lambda item: (int(item[1]), str(item[2])),
        ):
            lo, hi = canonical_bond(start, int(neighbor))
            edge_id = (lo, hi, key)
            if edge_id in visited:
                continue
            visited.add(edge_id)
            length = int(attrs.get("strand_length_bonds", 1))
            previous_edge_id = edge_id
            current = int(neighbor)
            while degrees[current] == 2:
                next_step = None
                for _, nxt, nkey, nattrs in sorted(
                    bridge_graph.edges(current, keys=True, data=True),
                    key=lambda item: (int(item[1]), str(item[2])),
                ):
                    nlo, nhi = canonical_bond(current, int(nxt))
                    cand_id = (nlo, nhi, nkey)
                    if cand_id != previous_edge_id:
                        next_step = (int(nxt), cand_id, nattrs)
                        break
                if next_step is None:
                    break
                nxt, next_edge_id, nattrs = next_step
                if next_edge_id in visited:
                    break
                visited.add(next_edge_id)
                length += int(nattrs.get("strand_length_bonds", 1))
                previous_edge_id = next_edge_id
                current = nxt
            lengths.append(length)

    if not lengths:
        lengths = [
            int(attrs.get("strand_length_bonds", 1))
            for _, _, _, attrs in bridge_graph.edges(keys=True, data=True)
        ]
    return lengths


def _hermite_normal_form_z3(vectors: Iterable[Tuple[int, int, int]]) -> List[List[int]]:
    """Compute an upper-triangular integer Hermite Normal Form basis for Z^3."""

    rows = [list(map(int, r)) for r in vectors if any(r)]
    out: List[List[int]] = []
    for col in range(3):
        while True:
            nz = [i for i, r in enumerate(rows) if r[col] != 0]
            if not nz:
                break
            piv_i = min(nz, key=lambda i: abs(rows[i][col]))
            piv = rows[piv_i]
            if piv[col] < 0:
                piv = [-v for v in piv]
                rows[piv_i] = piv
            for i in nz:
                if i == piv_i:
                    continue
                q = rows[i][col] // piv[col]
                rows[i] = [rows[i][k] - q * piv[k] for k in range(3)]
            if len(nz) == 1:
                out.append(rows.pop(piv_i))
                break
    return out


def _in_lattice(basis: Sequence[Sequence[int]], vec: Tuple[int, int, int]) -> bool:
    """Return True iff integer 3-vector ``vec`` lies in the Z-span of ``basis``."""

    x, y, z = int(vec[0]), int(vec[1]), int(vec[2])
    for b in basis:
        if b[0] != 0:
            if x % b[0] != 0:
                return False
            q = x // b[0]
            x, y, z = x - q * b[0], y - q * b[1], z - q * b[2]
        elif b[1] != 0:
            if x != 0 or y % b[1] != 0:
                return False
            q = y // b[1]
            y, z = y - q * b[1], z - q * b[2]
        elif b[2] != 0:
            if x != 0 or y != 0 or z % b[2] != 0:
                return False
            q = z // b[2]
            z = z - q * b[2]
    return x == 0 and y == 0 and z == 0


def _component_cycle_lattice(
    adj: Mapping[int, Sequence[Tuple[int, str, Tuple[int, int, int]]]],
    start: int,
    excluded_key: str,
) -> Tuple[Dict[int, Tuple[int, int, int]], List[List[int]]]:
    """Return spanning-tree shifts and HNF cycle-lattice basis for ``start`` in ``G \\ {excluded_key}``."""

    pos: Dict[int, Tuple[int, int, int]] = {start: (0, 0, 0)}
    q = deque([start])
    tree_edges: set[str] = set()
    cycle_vecs: List[Tuple[int, int, int]] = []
    while q:
        cur = q.popleft()
        cx, cy, cz = pos[cur]
        for nxt, nk, (sx, sy, sz) in adj[cur]:
            if nk == excluded_key:
                continue
            if nxt not in pos:
                pos[nxt] = (cx + sx, cy + sy, cz + sz)
                tree_edges.add(nk)
                q.append(nxt)
            elif nk not in tree_edges:
                nx_, ny_, nz_ = pos[nxt]
                dv = (cx + sx - nx_, cy + sy - ny_, cz + sz - nz_)
                if dv != (0, 0, 0):
                    cycle_vecs.append(dv)
    return pos, _hermite_normal_form_z3(cycle_vecs)


def find_unwrapped_bridges(
    multigraph: nx.MultiGraph,
    shifts: Mapping[str, Tuple[int, int, int]],
) -> Tuple[List[Tuple[int, int, object, dict]], set[Tuple[int, int]], set[Tuple[int, int]]]:
    """Identify real-space bridges in the periodic-unwrapped infinite network.

    A single lifted strand ``e_0`` connecting ``(u, 0)`` to ``(v, s_e)`` is a
    real-space bridge iff removing ``e_0`` (while retaining all other periodic
    copies ``e_t``, ``t != 0``) disconnects ``(u, 0)`` from ``(v, s_e)`` in the
    infinite lifted network.
    """

    folded_edges, projected_pairs, invalidated_pairs = find_parallel_aware_bridges(multigraph)
    folded_keys = {str(k) for _, _, k, _ in folded_edges}

    adj: Dict[int, List[Tuple[int, str, Tuple[int, int, int]]]] = {
        int(u): [] for u in multigraph.nodes()
    }
    edges: List[Tuple[int, int, str, Tuple[int, int, int], dict]] = []
    pair_shifts: Dict[Tuple[int, int, Tuple[int, int, int]], int] = {}

    for u, v, key, attrs in multigraph.edges(keys=True, data=True):
        iu, iv, k = int(u), int(v), str(key)
        sx, sy, sz = shifts[k]
        s_uv = (sx, sy, sz) if iu <= iv else (-sx, -sy, -sz)
        s_vu = (-s_uv[0], -s_uv[1], -s_uv[2])
        adj[iu].append((iv, k, s_uv))
        adj[iv].append((iu, k, s_vu))
        edges.append((iu, iv, k, s_uv, dict(attrs)))
        lo, hi = canonical_bond(iu, iv)
        s_can = s_uv if iu <= iv else (-s_uv[0], -s_uv[1], -s_uv[2])
        pair_shifts[(lo, hi, s_can)] = pair_shifts.get((lo, hi, s_can), 0) + 1

    # Pre-screen connected components: skip any component with zero wrapping cycles
    comp_id: Dict[int, int] = {}
    comp_wraps: Dict[int, bool] = {}
    cid = 0
    for start in adj:
        if start in comp_id:
            continue
        pos = {start: (0, 0, 0)}
        q = deque([start])
        tree_edges: set[str] = set()
        wraps = False
        while q:
            cur = q.popleft()
            comp_id[cur] = cid
            cx, cy, cz = pos[cur]
            for nxt, nk, (sx, sy, sz) in adj[cur]:
                if nxt not in pos:
                    pos[nxt] = (cx + sx, cy + sy, cz + sz)
                    tree_edges.add(nk)
                    q.append(nxt)
                elif nk not in tree_edges:
                    nx_, ny_, nz_ = pos[nxt]
                    if (cx + sx - nx_, cy + sy - ny_, cz + sz - nz_) != (0, 0, 0):
                        wraps = True
        comp_wraps[cid] = wraps
        cid += 1

    bridge_edges: List[Tuple[int, int, object, dict]] = []
    for iu, iv, k, s_uv, attrs in edges:
        if k in folded_keys:
            if not comp_wraps[comp_id[iu]]:
                bridge_edges.append((iu, iv, k, attrs))
                continue
            _, basis_u = _component_cycle_lattice(adj, iu, k)
            if not basis_u:
                bridge_edges.append((iu, iv, k, attrs))
                continue
            _, basis_v = _component_cycle_lattice(adj, iv, k)
            if not basis_v:
                bridge_edges.append((iu, iv, k, attrs))
            continue

        if not comp_wraps[comp_id[iu]]:
            continue
        lo, hi = canonical_bond(iu, iv)
        s_can = s_uv if iu <= iv else (-s_uv[0], -s_uv[1], -s_uv[2])
        if pair_shifts[(lo, hi, s_can)] >= 2:
            continue

        pos_u, basis_u = _component_cycle_lattice(adj, iu, k)
        if iv not in pos_u:
            if not basis_u:
                bridge_edges.append((iu, iv, k, attrs))
            else:
                _, basis_v = _component_cycle_lattice(adj, iv, k)
                if not basis_v:
                    bridge_edges.append((iu, iv, k, attrs))
        elif not basis_u and pos_u[iv] != s_uv:
            bridge_edges.append((iu, iv, k, attrs))

    return bridge_edges, projected_pairs, invalidated_pairs


def analyze_bridges(
    multigraph: nx.MultiGraph,
    *,
    shifts: Mapping[str, Tuple[int, int, int]] | None = None,
) -> BridgeAnalysis:
    """Compute parallel-aware bridge edges and maximal bridge-segment statistics.

    When ``shifts`` is provided, bridges are evaluated on the periodic-unwrapped
    infinite network rather than the folded periodic graph.
    """

    if shifts is not None:
        bridge_edges, projected_pairs, invalidated_pairs = find_unwrapped_bridges(multigraph, shifts)
    else:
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
