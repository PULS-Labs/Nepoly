"""Chordless cycles, weighted-isometric cycles (WICs), periodic zero-winding, and reuse.

Implements the graph-theoretical loop definitions in Section 2.4 and Appendix A
of the accompanying *Macromolecules* manuscript:
- **Chordless cycles** on the reduced graph, expanded across parallel physical
  strands when multiple N-N strands connect the same junction pair.
- **Weighted-isometric cycles (WICs):** weighted extension of Franzblau's
  shortest-path criterion where edge weights are covalent-bond contour lengths
  (``strand_length_bonds``), and full-network shortest paths use the minimum-weight
  parallel strand between each connected junction pair.
- **Zero-winding periodic classification:** walks each physical strand's ordered
  atomistic bond path using minimum-image displacements in an orthorhombic box
  to determine the integer periodic translation ``(tx, ty, tz)``. A cycle is
  *zero-winding* iff its net translation around the closed loop is ``(0, 0, 0)``.
- **Backbone-bond and reduced-edge reuse:** mean number of distinct retained
  chordless cycles traversing each cycle-bearing covalent bond or physical strand.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import heapq
import itertools
from typing import Dict, Iterable, Iterator, List, Mapping, Sequence, Tuple

import networkx as nx
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from nepoly.graph import canonical_bond, project_simple_graph
from nepoly.io import Snapshot


@dataclass(slots=True)
class PhysicalCycle:
    """Single physical cycle in the NePoly multigraph."""

    junction_ids: Tuple[int, ...]
    strand_keys: Tuple[str, ...]
    contour_bonds: int
    winding_vector: Tuple[int, int, int] | None
    is_weighted_isometric: bool
    rescued_by_lift: bool = False

    @property
    def n_junctions(self) -> int:
        return len(self.junction_ids)

    @property
    def is_zero_winding(self) -> bool | None:
        if self.winding_vector is None:
            return None
        return self.winding_vector == (0, 0, 0)


@dataclass(slots=True)
class CycleAnalysisSummary:
    """Aggregate loop metrics for one NePoly multigraph snapshot."""

    n_chordless_total: int
    n_chordless_zero_winding: int
    n_wic_total: int
    n_wic_zero_winding: int
    n_wic_rescued_by_lift: int
    n_wic_large_zero_winding: int
    n_two_cycles_zero_winding: int
    n_junctions_on_loops: int
    large_loop_min_bonds: int
    large_loop_max_bonds: int | None
    mean_atomistic_bond_reuse: float
    shared_atomistic_bond_fraction: float
    mean_strand_reuse: float
    shared_strand_fraction: float
    mean_wic_strand_reuse: float
    chordless_contour_histogram: Dict[int, int]
    wic_contour_histogram: Dict[int, int]

    def to_dict(self) -> dict[str, float | int | None]:
        return {
            "n_chordless_total": self.n_chordless_total,
            "n_chordless_zero_winding": self.n_chordless_zero_winding,
            "n_wic_total": self.n_wic_total,
            "n_wic_zero_winding": self.n_wic_zero_winding,
            "n_wic_rescued_by_lift": self.n_wic_rescued_by_lift,
            "n_wic_large_zero_winding": self.n_wic_large_zero_winding,
            "n_two_cycles_zero_winding": self.n_two_cycles_zero_winding,
            "n_junctions_on_loops": self.n_junctions_on_loops,
            "large_loop_min_bonds": self.large_loop_min_bonds,
            "large_loop_max_bonds": self.large_loop_max_bonds,
            "mean_atomistic_bond_reuse": self.mean_atomistic_bond_reuse,
            "shared_atomistic_bond_fraction": self.shared_atomistic_bond_fraction,
            "mean_strand_reuse": self.mean_strand_reuse,
            "shared_strand_fraction": self.shared_strand_fraction,
            "mean_wic_strand_reuse": self.mean_wic_strand_reuse,
        }


def compute_strand_periodic_shifts(
    snapshot: Snapshot,
    multigraph: nx.MultiGraph,
    *,
    max_bond_box_fraction: float = 0.49,
) -> Dict[str, Tuple[int, int, int]]:
    """Compute integer periodic translation ``(tx, ty, tz)`` for every physical strand.

    Each strand is oriented canonically from ``lo = min(u, v)`` to ``hi = max(u, v)``.
    When traversing the strand in the reverse direction ``hi -> lo``, the caller
    must negate the returned shift vector.

    Raises
    ------
    ValueError
        If any covalent bond along a strand has a minimum-image component
        ``>= max_bond_box_fraction`` of the box length (ambiguous nearest image).
    """

    lengths = snapshot.box_lengths
    coords = {atom_id: np.array(atom.position, dtype=float) for atom_id, atom in snapshot.atoms.items()}
    shifts_by_key: Dict[str, Tuple[int, int, int]] = {}

    for u, v, key, attrs in multigraph.edges(keys=True, data=True):
        lo, hi = canonical_bond(int(u), int(v))
        atom_path = [int(a) for a in attrs["atom_path"]]
        if (atom_path[0], atom_path[-1]) == (hi, lo):
            atom_path = list(reversed(atom_path))
        if (atom_path[0], atom_path[-1]) != (lo, hi):
            raise ValueError(
                f"Strand {key!r} atom_path endpoints {(atom_path[0], atom_path[-1])} "
                f"do not match {(lo, hi)}."
            )
        weight = int(attrs["strand_length_bonds"])
        if len(atom_path) - 1 != weight:
            raise ValueError(
                f"Strand {key!r} atom_path length {len(atom_path) - 1} disagrees with "
                f"strand_length_bonds={weight}."
            )

        positions = np.array([coords[atom_id] for atom_id in atom_path], dtype=float)
        displacements = np.diff(positions, axis=0) / lengths
        step_shifts = np.rint(displacements).astype(int)
        residuals = np.abs(displacements - step_shifts)
        if residuals.size and float(np.max(residuals)) >= max_bond_box_fraction:
            raise ValueError(
                f"Ambiguous minimum-image covalent bond in strand {key!r} "
                f"(max fractional residual {float(np.max(residuals)):.4f} >= {max_bond_box_fraction})."
            )
        total_shift = tuple(int(x) for x in step_shifts.sum(axis=0))
        shifts_by_key[str(key)] = total_shift

    return shifts_by_key


def all_pairs_bond_distances(simple_graph: nx.Graph) -> Tuple[Dict[int, int], np.ndarray]:
    """Compute all-pairs shortest-path distances weighted by ``strand_length_bonds``."""

    nodes = sorted(simple_graph.nodes())
    index = {int(node): i for i, node in enumerate(nodes)}
    if not nodes:
        return index, np.zeros((0, 0), dtype=float)

    rows: List[int] = []
    cols: List[int] = []
    weights: List[int] = []
    for u, v, attrs in simple_graph.edges(data=True):
        weight = int(attrs["strand_length_bonds"])
        if weight <= 0:
            raise ValueError(f"Non-positive strand_length_bonds for edge {(u, v)}: {weight}")
        iu, iv = index[int(u)], index[int(v)]
        rows.extend((iu, iv))
        cols.extend((iv, iu))
        weights.extend((weight, weight))

    matrix = coo_matrix((weights, (rows, cols)), shape=(len(nodes), len(nodes))).tocsr()
    distances = dijkstra(matrix, directed=False, return_predecessors=False)
    return index, distances


def is_every_pair_weighted_isometric(
    cycle_nodes: Sequence[int],
    edge_weights: Sequence[int],
    node_index: Dict[int, int],
    distances: np.ndarray,
    *,
    tol: float = 1e-9,
) -> bool:
    """Weighted Franzblau shortest-path criterion over all junction pairs on a cycle.

    Checks ``d_G(u, v) >= d_C(u, v)`` for every pair ``(u, v)`` on the cycle
    (including adjacent pairs, which also rejects non-shortest parallel strands).
    """

    perimeter = sum(edge_weights)
    indices = [node_index[int(node)] for node in cycle_nodes]
    prefix = [0]
    for weight in edge_weights[:-1]:
        prefix.append(prefix[-1] + int(weight))

    n_nodes = len(indices)
    for i in range(n_nodes):
        row = distances[indices[i]]
        for j in range(i + 1, n_nodes):
            clockwise = prefix[j] - prefix[i]
            cycle_dist = clockwise if clockwise <= perimeter - clockwise else perimeter - clockwise
            if row[indices[j]] < cycle_dist - tol:
                return False
    return True


def _canonical_cycle_tuple(nodes: Sequence[int]) -> Tuple[int, ...]:
    seq = tuple(int(n) for n in nodes)
    min_idx = min(range(len(seq)), key=seq.__getitem__)
    forward = seq[min_idx:] + seq[:min_idx]
    backward = (forward[0],) + tuple(reversed(forward[1:]))
    return forward if forward <= backward else backward


def enumerate_simple_chordless_cycles(
    simple_graph: nx.Graph,
    *,
    max_junctions: int | None = 44,
) -> List[Tuple[int, ...]]:
    """Enumerate all chordless (induced) cycles up to ``max_junctions`` vertices.

    Decomposes the graph into biconnected components first because every simple
    cycle lies entirely inside a single biconnected component.
    """

    unique: set[Tuple[int, ...]] = set()
    for component_nodes in nx.biconnected_components(simple_graph):
        if len(component_nodes) < 3:
            continue
        subgraph = simple_graph.subgraph(component_nodes)
        for cycle in nx.chordless_cycles(subgraph, length_bound=max_junctions):
            if len(cycle) >= 3:
                unique.add(_canonical_cycle_tuple(cycle))
    return sorted(unique, key=lambda c: (len(c), c))


def _build_lift_adj(
    multigraph: nx.MultiGraph,
    shifts_by_key: Mapping[str, Tuple[int, int, int]],
) -> Dict[int, List[Tuple[int, int, Tuple[int, int, int]]]]:
    """Build minimum-weight lifted adjacency list for same-image shortest-path checks."""

    best: Dict[Tuple[int, int, Tuple[int, int, int]], int] = {}
    for u, v, key, attrs in multigraph.edges(keys=True, data=True):
        iu, iv = int(u), int(v)
        w = int(attrs["strand_length_bonds"])
        sx, sy, sz = shifts_by_key[str(key)]
        s_uv = (sx, sy, sz) if iu <= iv else (-sx, -sy, -sz)
        s_vu = (-s_uv[0], -s_uv[1], -s_uv[2])
        for a, b, s in ((iu, iv, s_uv), (iv, iu, s_vu)):
            k = (a, b, s)
            if k not in best or w < best[k]:
                best[k] = w
    adj: Dict[int, List[Tuple[int, int, Tuple[int, int, int]]]] = defaultdict(list)
    for (a, b, s), w in best.items():
        adj[a].append((b, w, s))
    return adj


def _has_same_image_shortcut(
    adj: Mapping[int, Sequence[Tuple[int, int, Tuple[int, int, int]]]],
    start_node: int,
    target_node: int,
    target_shift: Tuple[int, int, int],
    bound_dist: float,
    *,
    tol: float = 1e-9,
) -> bool:
    """Return True iff ``(start_node, 0)`` reaches ``(target_node, target_shift)`` with weight < ``bound_dist``."""

    limit = bound_dist - tol
    pq: List[Tuple[int, int, int, int, int]] = [(0, start_node, 0, 0, 0)]
    dist: Dict[Tuple[int, int, int, int], int] = {(start_node, 0, 0, 0): 0}
    tx, ty, tz = target_shift
    while pq:
        d, u, x, y, z = heapq.heappop(pq)
        if d >= limit:
            return False
        if d > dist[(u, x, y, z)]:
            continue
        if u == target_node and x == tx and y == ty and z == tz:
            return True
        for v, w, (sx, sy, sz) in adj.get(u, ()):
            nd = d + w
            if nd >= limit:
                continue
            state = (v, x + sx, y + sy, z + sz)
            if nd < dist.get(state, 10**18):
                dist[state] = nd
                heapq.heappush(pq, (nd, v, state[1], state[2], state[3]))
    return False


def _is_lifted_weighted_isometric(
    cycle_nodes: Sequence[int],
    edge_weights: Sequence[int],
    strand_keys: Sequence[str],
    shifts_by_key: Mapping[str, Tuple[int, int, int]],
    node_index: Dict[int, int],
    distances: np.ndarray,
    lift_adj: Mapping[int, Sequence[Tuple[int, int, Tuple[int, int, int]]]],
    *,
    tol: float = 1e-9,
) -> bool:
    """Re-test pairs failing folded-graph isometry against same-image lifted shortest paths."""

    n = len(cycle_nodes)
    perim = sum(edge_weights)
    prefix = [0]
    cshifts: List[Tuple[int, int, int]] = [(0, 0, 0)]
    for idx in range(n):
        u = int(cycle_nodes[idx])
        v = int(cycle_nodes[(idx + 1) % n])
        sx, sy, sz = shifts_by_key[strand_keys[idx]]
        if u > v:
            sx, sy, sz = -sx, -sy, -sz
        if idx < n - 1:
            prefix.append(prefix[-1] + int(edge_weights[idx]))
            px, py, pz = cshifts[-1]
            cshifts.append((px + sx, py + sy, pz + sz))

    failing: List[Tuple[float, int, int, int]] = []
    for i in range(n):
        row = distances[node_index[int(cycle_nodes[i])]]
        for j in range(i + 1, n):
            cw = prefix[j] - prefix[i]
            dc = cw if cw <= perim - cw else perim - cw
            dg = float(row[node_index[int(cycle_nodes[j])]])
            if dg < dc - tol:
                failing.append((dg, i, j, dc))

    failing.sort(key=lambda item: item[0])
    for _, i, j, dc in failing:
        si = cshifts[i]
        sj = cshifts[j]
        dshift = (sj[0] - si[0], sj[1] - si[1], sj[2] - si[2])
        if _has_same_image_shortcut(lift_adj, int(cycle_nodes[i]), int(cycle_nodes[j]), dshift, dc, tol=tol):
            return False
    return True


def count_zero_winding_two_cycles(
    multigraph: nx.MultiGraph,
    shifts_by_key: Mapping[str, Tuple[int, int, int]] | None = None,
) -> int:
    """Count 2-junction parallel-strand rings (with zero net winding when shifts are given)."""

    by_pair: Dict[Tuple[int, int], List[Tuple[str, Tuple[int, int, int]]]] = defaultdict(list)
    for u, v, key in multigraph.edges(keys=True):
        if u == v:
            continue
        k = str(key)
        sh = shifts_by_key[k] if shifts_by_key is not None else (0, 0, 0)
        by_pair[canonical_bond(int(u), int(v))].append((k, sh))

    count = 0
    for strands in by_pair.values():
        if len(strands) < 2:
            continue
        for (_, s1), (_, s2) in itertools.combinations(strands, 2):
            if s1 == s2:
                count += 1
    return count


def iter_physical_chordless_cycles(
    multigraph: nx.MultiGraph,
    *,
    snapshot: Snapshot | None = None,
    shifts: Mapping[str, Tuple[int, int, int]] | None = None,
    max_junctions: int | None = 44,
    max_bond_box_fraction: float = 0.49,
    lifted_isometry: bool = True,
) -> Iterator[PhysicalCycle]:
    """Yield physical chordless cycles (expanding parallel super edges) with WIC & winding flags.

    Parameters
    ----------
    multigraph:
        Validated NePoly ``MultiGraph``.
    snapshot:
        Optional source :class:`Snapshot`. When provided, each physical cycle is
        annotated with its exact integer periodic winding vector ``(tx, ty, tz)``
        computed along its ordered atomistic bond paths.
    max_junctions:
        Maximum number of super nodes per chordless cycle (default ``44``).
    lifted_isometry:
        When ``True`` (default) and periodic shifts are available, re-test zero-winding
        cycles that fail folded-graph isometry against exact same-image lifted paths.
    """

    simple = project_simple_graph(multigraph, selection="shortest")
    node_index, distances = all_pairs_bond_distances(simple)

    shifts_by_key: Mapping[str, Tuple[int, int, int]] | None = shifts
    if shifts_by_key is None and snapshot is not None:
        shifts_by_key = compute_strand_periodic_shifts(
            snapshot, multigraph, max_bond_box_fraction=max_bond_box_fraction
        )
    lift_adj = _build_lift_adj(multigraph, shifts_by_key) if (lifted_isometry and shifts_by_key is not None) else None

    # Group physical strand options by canonical endpoint pair (lo, hi)
    strand_options: Dict[Tuple[int, int], List[Tuple[str, int]]] = defaultdict(list)
    for u, v, key, attrs in multigraph.edges(keys=True, data=True):
        strand_options[canonical_bond(int(u), int(v))].append(
            (str(key), int(attrs["strand_length_bonds"]))
        )
    for pair in strand_options:
        strand_options[pair].sort(key=lambda item: (item[1], item[0]))

    for cycle in enumerate_simple_chordless_cycles(simple, max_junctions=max_junctions):
        oriented_pairs = list(zip(cycle, cycle[1:] + (cycle[0],)))
        choice_lists = [strand_options[canonical_bond(u, v)] for u, v in oriented_pairs]

        for choice in itertools.product(*choice_lists):
            keys = tuple(item[0] for item in choice)
            weights = [item[1] for item in choice]
            contour = sum(weights)
            is_wic = is_every_pair_weighted_isometric(cycle, weights, node_index, distances)
            rescued = False

            winding: Tuple[int, int, int] | None = None
            if shifts_by_key is not None:
                wx = wy = wz = 0
                for (u, v), strand_key in zip(oriented_pairs, keys):
                    sx, sy, sz = shifts_by_key[strand_key]
                    if u < v:
                        wx += sx
                        wy += sy
                        wz += sz
                    else:
                        wx -= sx
                        wy -= sy
                        wz -= sz
                winding = (wx, wy, wz)
                if not is_wic and lift_adj is not None and winding == (0, 0, 0):
                    if _is_lifted_weighted_isometric(
                        cycle, weights, keys, shifts_by_key, node_index, distances, lift_adj
                    ):
                        is_wic = True
                        rescued = True

            yield PhysicalCycle(
                junction_ids=cycle,
                strand_keys=keys,
                contour_bonds=contour,
                winding_vector=winding,
                is_weighted_isometric=is_wic,
                rescued_by_lift=rescued,
            )


def analyze_cycles(
    multigraph: nx.MultiGraph,
    *,
    snapshot: Snapshot | None = None,
    shifts: Mapping[str, Tuple[int, int, int]] | None = None,
    max_junctions: int | None = 44,
    zero_winding_only: bool = True,
    lifted_isometry: bool = True,
    large_loop_min_bonds: int = 300,
    large_loop_max_bonds: int | None = None,
) -> Tuple[CycleAnalysisSummary, List[PhysicalCycle]]:
    """Compute chordless, WIC, zero-winding, and backbone-reuse metrics for one snapshot.

    Parameters
    ----------
    multigraph:
        Validated NePoly ``MultiGraph``.
    snapshot:
        Source :class:`Snapshot` (required when ``zero_winding_only=True``).
    max_junctions:
        Upper bound on super-node count for chordless cycle enumeration (default ``44``).
    zero_winding_only:
        If ``True`` (default), retain only cycles with net periodic winding
        ``(0, 0, 0)`` in histograms, reuse metrics, and WIC counts (matching the
        manuscript zero-winding filter). Total unfiltered counts are still
        reported in the summary.
    large_loop_min_bonds / large_loop_max_bonds:
        Inclusive contour-length window (in backbone bonds) for the extended-loop
        WIC population (default ``>= 300`` bonds, unbounded above).
    """

    if zero_winding_only and snapshot is None and shifts is None:
        raise ValueError("snapshot or shifts must be provided when zero_winding_only=True.")

    shifts_by_key = shifts
    if shifts_by_key is None and snapshot is not None:
        shifts_by_key = compute_strand_periodic_shifts(snapshot, multigraph)

    bond_paths_by_key: Dict[str, List[Tuple[int, int]]] = {
        str(key): [canonical_bond(int(a), int(b)) for a, b in attrs["bond_path"]]
        for _, _, key, attrs in multigraph.edges(keys=True, data=True)
    }

    n_chordless_total = 0
    n_chordless_zw = 0
    n_wic_total = 0
    n_wic_zw = 0
    n_wic_rescued = 0
    n_wic_large_zw = 0
    chordless_hist: Counter[int] = Counter()
    wic_hist: Counter[int] = Counter()
    atomistic_bond_uses: Counter[Tuple[int, int]] = Counter()
    strand_uses: Counter[str] = Counter()
    wic_strand_uses: Counter[str] = Counter()
    loop_junctions: set[int] = set()
    retained_cycles: List[PhysicalCycle] = []

    for cyc in iter_physical_chordless_cycles(
        multigraph,
        snapshot=snapshot,
        shifts=shifts_by_key,
        max_junctions=max_junctions,
        lifted_isometry=lifted_isometry,
    ):
        n_chordless_total += 1
        zw = True if cyc.is_zero_winding is None else cyc.is_zero_winding
        if zw:
            n_chordless_zw += 1
        if cyc.is_weighted_isometric:
            n_wic_total += 1
            if zw:
                n_wic_zw += 1
                if cyc.rescued_by_lift:
                    n_wic_rescued += 1

        include = zw if zero_winding_only else True
        if not include:
            continue

        retained_cycles.append(cyc)
        chordless_hist[cyc.contour_bonds] += 1
        loop_junctions.update(cyc.junction_ids)
        for key in cyc.strand_keys:
            strand_uses[key] += 1
            for bond in bond_paths_by_key[key]:
                atomistic_bond_uses[bond] += 1

        if cyc.is_weighted_isometric:
            wic_hist[cyc.contour_bonds] += 1
            for key in cyc.strand_keys:
                wic_strand_uses[key] += 1
            in_min = cyc.contour_bonds >= large_loop_min_bonds
            in_max = large_loop_max_bonds is None or cyc.contour_bonds <= large_loop_max_bonds
            if in_min and in_max:
                n_wic_large_zw += 1

    if atomistic_bond_uses:
        n_bonds = len(atomistic_bond_uses)
        mean_bond_reuse = sum(atomistic_bond_uses.values()) / n_bonds
        shared_bond_frac = sum(v > 1 for v in atomistic_bond_uses.values()) / n_bonds
    else:
        mean_bond_reuse = 0.0
        shared_bond_frac = 0.0

    if strand_uses:
        n_strands = len(strand_uses)
        mean_strand_reuse = sum(strand_uses.values()) / n_strands
        shared_strand_frac = sum(v > 1 for v in strand_uses.values()) / n_strands
    else:
        mean_strand_reuse = 0.0
        shared_strand_frac = 0.0

    mean_wic_strand_reuse = (
        sum(wic_strand_uses.values()) / len(wic_strand_uses) if wic_strand_uses else 0.0
    )
    n_two_cycles_zw = count_zero_winding_two_cycles(multigraph, shifts_by_key)

    summary = CycleAnalysisSummary(
        n_chordless_total=n_chordless_total,
        n_chordless_zero_winding=n_chordless_zw,
        n_wic_total=n_wic_total,
        n_wic_zero_winding=n_wic_zw,
        n_wic_rescued_by_lift=n_wic_rescued,
        n_wic_large_zero_winding=n_wic_large_zw,
        n_two_cycles_zero_winding=n_two_cycles_zw,
        n_junctions_on_loops=len(loop_junctions),
        large_loop_min_bonds=large_loop_min_bonds,
        large_loop_max_bonds=large_loop_max_bonds,
        mean_atomistic_bond_reuse=mean_bond_reuse,
        shared_atomistic_bond_fraction=shared_bond_frac,
        mean_strand_reuse=mean_strand_reuse,
        shared_strand_fraction=shared_strand_frac,
        mean_wic_strand_reuse=mean_wic_strand_reuse,
        chordless_contour_histogram=dict(sorted(chordless_hist.items())),
        wic_contour_histogram=dict(sorted(wic_hist.items())),
    )
    return summary, retained_cycles


def extract_weighted_isometric_cycles(
    multigraph: nx.MultiGraph,
    *,
    snapshot: Snapshot | None = None,
    shifts: Mapping[str, Tuple[int, int, int]] | None = None,
    max_junctions: int = 44,
    max_half_distance: int = 340,
    include_two_cycles: bool = True,
) -> List[PhysicalCycle]:
    """Extract all zero-winding weighted isometric cycles (WICs) directly via lifted shortest paths.

    Avoids enumerating non-isometric chordless cycles by assembling candidate WICs from
    equal-length shortest-path pairs on the periodic-lifted multigraph (Appendix A.3).

    Parameters
    ----------
    multigraph:
        Validated NePoly ``MultiGraph``.
    snapshot:
        Optional source :class:`Snapshot` used to compute periodic shifts if ``shifts`` is ``None``.
    shifts:
        Optional precomputed periodic shift map from :func:`compute_strand_periodic_shifts`.
        If both ``snapshot`` and ``shifts`` are ``None``, zero shifts ``(0, 0, 0)`` are used.
    max_junctions:
        Maximum number of super nodes per cycle (default ``44``).
    max_half_distance:
        Half-perimeter bound in backbone bonds for lifted Dijkstra searches (default ``340``,
        covering contour lengths up to ``680`` bonds).
    include_two_cycles:
        If ``True`` (default), include order-2 zero-winding parallel rings.
    """

    shifts_by_key: Mapping[str, Tuple[int, int, int]]
    if shifts is not None:
        shifts_by_key = shifts
    elif snapshot is not None:
        shifts_by_key = compute_strand_periodic_shifts(snapshot, multigraph)
    else:
        shifts_by_key = {str(key): (0, 0, 0) for _, _, key in multigraph.edges(keys=True)}

    adj: Dict[int, List[Tuple[int, str, int, Tuple[int, int, int]]]] = defaultdict(list)
    by_pair: Dict[Tuple[int, int], List[Tuple[str, int, Tuple[int, int, int]]]] = defaultdict(list)
    for u, v, key, attrs in multigraph.edges(keys=True, data=True):
        iu, iv, k = int(u), int(v), str(key)
        w = int(attrs["strand_length_bonds"])
        sx, sy, sz = shifts_by_key[k]
        if iu < iv:
            adj[iu].append((iv, k, w, (sx, sy, sz)))
            adj[iv].append((iu, k, w, (-sx, -sy, -sz)))
            by_pair[(iu, iv)].append((k, w, (sx, sy, sz)))
        elif iv < iu:
            adj[iu].append((iv, k, w, (-sx, -sy, -sz)))
            adj[iv].append((iu, k, w, (sx, sy, sz)))
            by_pair[(iv, iu)].append((k, w, (sx, sy, sz)))

    extracted: List[PhysicalCycle] = []
    if include_two_cycles:
        for (lo, hi), strands in sorted(by_pair.items()):
            if len(strands) < 2:
                continue
            strands_sorted = sorted(strands, key=lambda item: (item[1], item[0]))
            for (k1, w1, s1), (k2, w2, s2) in itertools.combinations(strands_sorted, 2):
                if s1 == s2:
                    extracted.append(
                        PhysicalCycle(
                            junction_ids=(lo, hi),
                            strand_keys=(k1, k2),
                            contour_bonds=w1 + w2,
                            winding_vector=(0, 0, 0),
                            is_weighted_isometric=True,
                        )
                    )

    nodes = sorted(int(u) for u in multigraph.nodes())
    all_dists: Dict[int, Dict[Tuple[int, int, int, int], int]] = {}
    for u in nodes:
        pq: List[Tuple[int, int, int, int, int]] = [(0, u, 0, 0, 0)]
        dist: Dict[Tuple[int, int, int, int], int] = {(u, 0, 0, 0): 0}
        while pq:
            d, cur, x, y, z = heapq.heappop(pq)
            if d > max_half_distance:
                break
            if d > dist[(cur, x, y, z)]:
                continue
            for nxt, _, w, (sx, sy, sz) in adj[cur]:
                nd = d + w
                if nd <= max_half_distance:
                    st = (nxt, x + sx, y + sy, z + sz)
                    if nd < dist.get(st, max_half_distance + 1):
                        dist[st] = nd
                        heapq.heappush(pq, (nd, nxt, st[1], st[2], st[3]))
        all_dists[u] = dist

    seen_cycles: set[Tuple[Tuple[int, ...], Tuple[str, ...]]] = set()

    def _is_chordless_and_lifted_wic(
        cycle_nodes: Tuple[int, ...],
        cycle_weights: Tuple[int, ...],
        cycle_shifts: Tuple[Tuple[int, int, int], ...],
    ) -> bool:
        n = len(cycle_nodes)
        if n < 3 or n > max_junctions:
            return False
        for i in range(n):
            ui = cycle_nodes[i]
            for j in range(i + 2, n):
                if i == 0 and j == n - 1:
                    continue
                if multigraph.has_edge(ui, cycle_nodes[j]):
                    return False
        perim = sum(cycle_weights)
        prefix = [0]
        for w in cycle_weights[:-1]:
            prefix.append(prefix[-1] + w)
        for i in range(n):
            ui = cycle_nodes[i]
            di_map = all_dists[ui]
            six, siy, siz = cycle_shifts[i]
            for j in range(i + 1, n):
                cw = prefix[j] - prefix[i]
                dc = cw if cw <= perim - cw else perim - cw
                sjx, sjy, sjz = cycle_shifts[j]
                st = (cycle_nodes[j], sjx - six, sjy - siy, sjz - siz)
                if di_map.get(st, 10**9) < dc:
                    return False
        return True

    max_half_n = max_junctions // 2 + 1
    for u0 in nodes:
        d0 = all_dists[u0]
        paths_by_state: Dict[
            Tuple[int, int, int, int],
            List[Tuple[Tuple[int, ...], Tuple[str, ...], Tuple[int, ...], Tuple[Tuple[int, int, int], ...], int]],
        ] = defaultdict(list)
        start_state = (u0, 0, 0, 0)
        stack = [(start_state, (u0,), (), (), ((0, 0, 0),), 0)]
        while stack:
            st, p_nodes, p_keys, p_weights, p_shifts, p_dist = stack.pop()
            if st != start_state:
                paths_by_state[st].append((p_nodes, p_keys, p_weights, p_shifts, p_dist))
            if len(p_nodes) >= max_half_n:
                continue
            cur = st[0]
            for nxt, key, w, (sx, sy, sz) in adj[cur]:
                if nxt <= u0 or nxt in p_nodes:
                    continue
                nst = (nxt, st[1] + sx, st[2] + sy, st[3] + sz)
                if d0.get(nst, -1) == p_dist + w:
                    stack.append((
                        nst,
                        p_nodes + (nxt,),
                        p_keys + (key,),
                        p_weights + (w,),
                        p_shifts + ((nst[1], nst[2], nst[3]),),
                        p_dist + w,
                    ))

        # Even-antipode cycles meeting at a shared lifted vertex
        for plist in paths_by_state.values():
            if len(plist) < 2:
                continue
            for a_idx in range(len(plist)):
                n1, k1, w1, s1, d1 = plist[a_idx]
                for b_idx in range(a_idx + 1, len(plist)):
                    n2, k2, w2, s2, d2 = plist[b_idx]
                    perim = d1 + d2
                    if d1 > perim / 2 or d2 > perim / 2:
                        continue
                    if set(n1[1:-1]) & set(n2[1:-1]):
                        continue
                    if n1[1] > n2[1]:
                        n1, k1, w1, s1, n2, k2, w2, s2 = n2, k2, w2, s2, n1, k1, w1, s1
                    c_nodes = n1 + tuple(reversed(n2[1:-1]))
                    c_keys = k1 + tuple(reversed(k2))
                    c_weights = w1 + tuple(reversed(w2))
                    c_shifts = s1 + tuple(reversed(s2[1:-1]))
                    if 3 <= len(c_nodes) <= max_junctions:
                        sig = (c_nodes, c_keys)
                        if sig not in seen_cycles and _is_chordless_and_lifted_wic(c_nodes, c_weights, c_shifts):
                            seen_cycles.add(sig)
                            extracted.append(
                                PhysicalCycle(
                                    junction_ids=c_nodes,
                                    strand_keys=c_keys,
                                    contour_bonds=sum(c_weights),
                                    winding_vector=(0, 0, 0),
                                    is_weighted_isometric=True,
                                )
                            )

        # Odd-antipode cycles closing across a single lifted edge
        for st1, plist1 in paths_by_state.items():
            u1 = st1[0]
            for u2, key, w, (sx, sy, sz) in adj[u1]:
                if u2 <= u0:
                    continue
                st2 = (u2, st1[1] + sx, st1[2] + sy, st1[3] + sz)
                plist2 = paths_by_state.get(st2)
                if not plist2:
                    continue
                for n1, k1, w1, s1, d1 in plist1:
                    for n2, k2, w2, s2, d2 in plist2:
                        perim = d1 + w + d2
                        if d1 > perim / 2 or d2 > perim / 2:
                            continue
                        if set(n1[1:]) & set(n2[1:]):
                            continue
                        c_nodes = n1 + tuple(reversed(n2[1:]))
                        c_keys = k1 + (key,) + tuple(reversed(k2))
                        c_weights = w1 + (w,) + tuple(reversed(w2))
                        c_shifts = s1 + tuple(reversed(s2[1:]))
                        if c_nodes[1] > c_nodes[-1]:
                            c_nodes = (c_nodes[0],) + tuple(reversed(c_nodes[1:]))
                            c_keys = tuple(reversed(c_keys))
                            c_weights = tuple(reversed(c_weights))
                            c_shifts = (c_shifts[0],) + tuple(reversed(c_shifts[1:]))
                        if 3 <= len(c_nodes) <= max_junctions:
                            sig = (c_nodes, c_keys)
                            if sig not in seen_cycles and _is_chordless_and_lifted_wic(c_nodes, c_weights, c_shifts):
                                seen_cycles.add(sig)
                                extracted.append(
                                    PhysicalCycle(
                                        junction_ids=c_nodes,
                                        strand_keys=c_keys,
                                        contour_bonds=sum(c_weights),
                                        winding_vector=(0, 0, 0),
                                        is_weighted_isometric=True,
                                    )
                                )

    extracted.sort(key=lambda c: (c.n_junctions, c.contour_bonds, c.junction_ids, c.strand_keys))
    return extracted
