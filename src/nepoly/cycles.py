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
import itertools
from typing import Dict, Iterable, Iterator, List, Sequence, Tuple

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
    n_wic_large_zero_winding: int
    large_loop_min_bonds: int
    large_loop_max_bonds: int | None
    mean_atomistic_bond_reuse: float
    shared_atomistic_bond_fraction: float
    mean_strand_reuse: float
    shared_strand_fraction: float
    chordless_contour_histogram: Dict[int, int]
    wic_contour_histogram: Dict[int, int]

    def to_dict(self) -> dict[str, float | int | None]:
        return {
            "n_chordless_total": self.n_chordless_total,
            "n_chordless_zero_winding": self.n_chordless_zero_winding,
            "n_wic_total": self.n_wic_total,
            "n_wic_zero_winding": self.n_wic_zero_winding,
            "n_wic_large_zero_winding": self.n_wic_large_zero_winding,
            "large_loop_min_bonds": self.large_loop_min_bonds,
            "large_loop_max_bonds": self.large_loop_max_bonds,
            "mean_atomistic_bond_reuse": self.mean_atomistic_bond_reuse,
            "shared_atomistic_bond_fraction": self.shared_atomistic_bond_fraction,
            "mean_strand_reuse": self.mean_strand_reuse,
            "shared_strand_fraction": self.shared_strand_fraction,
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
    max_junctions: int | None = 35,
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


def iter_physical_chordless_cycles(
    multigraph: nx.MultiGraph,
    *,
    snapshot: Snapshot | None = None,
    max_junctions: int | None = 35,
    max_bond_box_fraction: float = 0.49,
) -> Iterator[PhysicalCycle]:
    """Yield physical chordless cycles (expanding parallel strands) with WIC & winding flags.

    Parameters
    ----------
    multigraph:
        Validated NePoly ``MultiGraph``.
    snapshot:
        Optional source :class:`Snapshot`. When provided, each physical cycle is
        annotated with its exact integer periodic winding vector ``(tx, ty, tz)``
        computed along its ordered atomistic bond paths.
    max_junctions:
        Maximum number of junction nodes per chordless cycle (default ``35``).
    """

    simple = project_simple_graph(multigraph, selection="shortest")
    node_index, distances = all_pairs_bond_distances(simple)

    shifts_by_key: Dict[str, Tuple[int, int, int]] | None = None
    if snapshot is not None:
        shifts_by_key = compute_strand_periodic_shifts(
            snapshot, multigraph, max_bond_box_fraction=max_bond_box_fraction
        )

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

            yield PhysicalCycle(
                junction_ids=cycle,
                strand_keys=keys,
                contour_bonds=contour,
                winding_vector=winding,
                is_weighted_isometric=is_wic,
            )


def analyze_cycles(
    multigraph: nx.MultiGraph,
    *,
    snapshot: Snapshot | None = None,
    max_junctions: int | None = 35,
    zero_winding_only: bool = True,
    large_loop_min_bonds: int = 300,
    large_loop_max_bonds: int | None = 500,
) -> Tuple[CycleAnalysisSummary, List[PhysicalCycle]]:
    """Compute chordless, WIC, zero-winding, and backbone-reuse metrics for one snapshot.

    Parameters
    ----------
    multigraph:
        Validated NePoly ``MultiGraph``.
    snapshot:
        Source :class:`Snapshot` (required when ``zero_winding_only=True``).
    max_junctions:
        Upper bound on junction count for chordless cycle enumeration.
    zero_winding_only:
        If ``True`` (default), retain only cycles with net periodic winding
        ``(0, 0, 0)`` in histograms, reuse metrics, and WIC counts (matching the
        manuscript zero-winding filter). Total unfiltered counts are still
        reported in the summary.
    large_loop_min_bonds / large_loop_max_bonds:
        Inclusive contour-length window (in covalent bonds) for the extended-loop
        WIC population (default ``300`` to ``500`` bonds).
    """

    if zero_winding_only and snapshot is None:
        raise ValueError("snapshot must be provided when zero_winding_only=True.")

    bond_paths_by_key: Dict[str, List[Tuple[int, int]]] = {
        str(key): [canonical_bond(int(a), int(b)) for a, b in attrs["bond_path"]]
        for _, _, key, attrs in multigraph.edges(keys=True, data=True)
    }

    n_chordless_total = 0
    n_chordless_zw = 0
    n_wic_total = 0
    n_wic_zw = 0
    n_wic_large_zw = 0
    chordless_hist: Counter[int] = Counter()
    wic_hist: Counter[int] = Counter()
    atomistic_bond_uses: Counter[Tuple[int, int]] = Counter()
    strand_uses: Counter[str] = Counter()
    retained_cycles: List[PhysicalCycle] = []

    for cyc in iter_physical_chordless_cycles(
        multigraph, snapshot=snapshot, max_junctions=max_junctions
    ):
        n_chordless_total += 1
        zw = True if cyc.is_zero_winding is None else cyc.is_zero_winding
        if zw:
            n_chordless_zw += 1
        if cyc.is_weighted_isometric:
            n_wic_total += 1
            if zw:
                n_wic_zw += 1

        include = zw if zero_winding_only else True
        if not include:
            continue

        retained_cycles.append(cyc)
        chordless_hist[cyc.contour_bonds] += 1
        for key in cyc.strand_keys:
            strand_uses[key] += 1
            for bond in bond_paths_by_key[key]:
                atomistic_bond_uses[bond] += 1

        if cyc.is_weighted_isometric:
            wic_hist[cyc.contour_bonds] += 1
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

    summary = CycleAnalysisSummary(
        n_chordless_total=n_chordless_total,
        n_chordless_zero_winding=n_chordless_zw,
        n_wic_total=n_wic_total,
        n_wic_zero_winding=n_wic_zw,
        n_wic_large_zero_winding=n_wic_large_zw,
        large_loop_min_bonds=large_loop_min_bonds,
        large_loop_max_bonds=large_loop_max_bonds,
        mean_atomistic_bond_reuse=mean_bond_reuse,
        shared_atomistic_bond_fraction=shared_bond_frac,
        mean_strand_reuse=mean_strand_reuse,
        shared_strand_fraction=shared_strand_frac,
        chordless_contour_histogram=dict(sorted(chordless_hist.items())),
        wic_contour_histogram=dict(sorted(wic_hist.items())),
    )
    return summary, retained_cycles
