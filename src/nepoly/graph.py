"""Atomistic graph and block-reduced NePoly multigraph construction.

This module implements the NePoly network representation:
1. Build an undirected atomistic covalent graph from a LAMMPS snapshot.
2. Retain configured junction atoms (e.g. amine nitrogens) as vertices ``V``.
3. Contract uncured monomer interiors via a block library (or degree-2 walks
   when no block library is supplied) and traverse N-N covalent strands.
4. Enforce physical-strand invariants (simple atom path, simple bond path,
   no repeated blocks, no internal junctions, covalent bonds only, no
   duplicates) and retain parallel strands as distinct keyed edges in an
   undirected weighted ``networkx.MultiGraph`` with weight ``strand_length_bonds``.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Dict, Iterable, List, Literal, Tuple

import networkx as nx

from nepoly.blocks import BlockLibrary, load_block_library
from nepoly.io import Snapshot

ProjectionRule = Literal["shortest", "longest", "mean"]


def canonical_bond(a: int, b: int) -> Tuple[int, int]:
    """Return an undirected covalent bond key ``(min(a, b), max(a, b))``."""

    return (a, b) if a <= b else (b, a)


def physical_strand_id(u: int, v: int, atom_path: Iterable[int]) -> str:
    """Deterministic SHA-256 prefix identifying a physical N-N strand."""

    path = [int(a) for a in atom_path]
    u_int, v_int = int(u), int(v)
    oriented = path if u_int <= v_int else list(reversed(path))
    lo, hi = canonical_bond(u_int, v_int)
    payload = json.dumps([lo, hi, oriented], separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


@dataclass(slots=True)
class StrandEdge:
    """Validated physical N-N strand in the reduced NePoly multigraph."""

    edge_key: str
    node_u: int
    node_v: int
    atom_path: List[int]
    bond_path: List[Tuple[int, int]]
    strand_length_bonds: int
    strand_length_atoms: int
    block_sequence: List[Tuple[str, int, int]] = field(default_factory=list)


@dataclass(slots=True)
class RejectedRoute:
    """Audit record for a candidate route rejected by physical-strand invariants."""

    start: int
    end: int
    reasons: Tuple[str, ...]
    atom_path: Tuple[int, ...]
    bond_path: Tuple[Tuple[int, int], ...]
    block_sequence: Tuple[Tuple[str, int, int], ...]


@dataclass(slots=True)
class ReducedNetwork:
    """Container for the validated NePoly multigraph and provenance summary."""

    graph: nx.MultiGraph
    strands: Dict[str, StrandEdge] = field(default_factory=dict)
    rejected_routes: List[RejectedRoute] = field(default_factory=list)
    summary: Dict[str, int] = field(default_factory=dict)


def build_atom_graph(snapshot: Snapshot) -> nx.Graph:
    """Build the full undirected atomistic covalent graph."""

    graph = nx.Graph()
    for atom_id, atom in snapshot.atoms.items():
        graph.add_node(
            atom_id,
            atom_type=atom.atom_type,
            molecule_id=atom.molecule_id,
            charge=atom.charge,
            position=atom.position,
            image_flags=atom.image_flags,
        )
    graph.add_edges_from(snapshot.bonds)
    return graph


def _build_block_specs(
    snapshot: Snapshot,
    coarse_nodes: set[int],
    block_library: BlockLibrary,
) -> List[Dict[str, object]]:
    """Compute portal atoms and shortest internal portal-to-portal paths per block."""

    specs: List[Dict[str, object]] = []
    for block_type, blocks in block_library.items():
        for (start, end), internals in blocks.items():
            full_atoms = {int(start), int(end), *(int(a) for a in internals)}
            present_atoms = [atom_id for atom_id in full_atoms if atom_id in snapshot.atoms]
            if len(present_atoms) < 2:
                continue

            portals = {
                atom_id
                for atom_id in present_atoms
                if atom_id in coarse_nodes
                or any(neighbor_id not in full_atoms for neighbor_id in snapshot.neighbors.get(atom_id, ()))
            }
            if len(portals) < 2:
                continue

            subgraph = nx.Graph()
            subgraph.add_nodes_from(present_atoms)
            for atom_id in present_atoms:
                for neighbor_id in snapshot.neighbors.get(atom_id, ()):
                    if neighbor_id in full_atoms:
                        subgraph.add_edge(atom_id, neighbor_id)

            portal_paths: List[Tuple[int, int, List[int], List[Tuple[int, int]]]] = []
            sorted_portals = sorted(portals)
            for idx, atom_u in enumerate(sorted_portals):
                for atom_v in sorted_portals[idx + 1 :]:
                    try:
                        atom_path = nx.shortest_path(subgraph, atom_u, atom_v)
                    except nx.NetworkXNoPath:
                        continue
                    bond_path = [canonical_bond(a, b) for a, b in zip(atom_path[:-1], atom_path[1:])]
                    portal_paths.append((atom_u, atom_v, atom_path, bond_path))

            if portal_paths:
                specs.append(
                    {
                        "block_type": block_type,
                        "portals": portals,
                        "non_portal_atoms": full_atoms - portals,
                        "portal_paths": portal_paths,
                    }
                )
    return specs


def _build_reduced_block_graph(
    snapshot: Snapshot,
    coarse_nodes: set[int],
    block_library: BlockLibrary,
) -> nx.MultiGraph:
    """Contract monomer interiors into portal-to-portal shortcut edges."""

    block_specs = _build_block_specs(snapshot, coarse_nodes=coarse_nodes, block_library=block_library)
    kept_atoms = set(snapshot.atoms)
    for spec in block_specs:
        kept_atoms -= spec["non_portal_atoms"]  # type: ignore[operator]

    reduced = nx.MultiGraph()
    for atom_id in kept_atoms:
        atom = snapshot.atoms[atom_id]
        reduced.add_node(atom_id, atom_type=atom.atom_type, position=atom.position)

    for atom_a, atom_b in snapshot.bonds:
        if atom_a in kept_atoms and atom_b in kept_atoms:
            reduced.add_edge(
                atom_a,
                atom_b,
                atom_path=[atom_a, atom_b],
                bond_path=[canonical_bond(atom_a, atom_b)],
                edge_kind="bond",
            )

    for spec in block_specs:
        for atom_u, atom_v, atom_path, bond_path in spec["portal_paths"]:  # type: ignore[union-attr]
            reduced.add_edge(
                atom_u,
                atom_v,
                atom_path=atom_path,
                bond_path=bond_path,
                edge_kind="block",
                block_type=spec["block_type"],
            )

    return reduced


def _validate_candidate_route(
    snapshot: Snapshot,
    junction_types: set[int],
    start: int,
    end: int,
    atom_path: Tuple[int, ...],
    bond_path: Tuple[Tuple[int, int], ...],
    blocks: Tuple[Tuple[str, int, int], ...],
    actual_bonds: set[Tuple[int, int]],
) -> Tuple[str, ...]:
    """Validate all physical-strand invariants on a candidate N-N route."""

    reasons: List[str] = []
    if start == end:
        reasons.append("same_endpoint")
    if start not in snapshot.atoms or end not in snapshot.atoms:
        reasons.append("missing_endpoint")
    elif (
        snapshot.atoms[start].atom_type not in junction_types
        or snapshot.atoms[end].atom_type not in junction_types
    ):
        reasons.append("non_junction_endpoint")
    if len(atom_path) < 2 or atom_path[0] != start or atom_path[-1] != end:
        reasons.append("bad_endpoints")
    if len(atom_path) != len(set(atom_path)):
        reasons.append("repeated_atom")
    if len(bond_path) != len(set(bond_path)):
        reasons.append("repeated_bond")
    if len(blocks) != len(set(blocks)):
        reasons.append("repeated_block")
    if any(
        atom in snapshot.atoms and snapshot.atoms[atom].atom_type in junction_types
        for atom in atom_path[1:-1]
    ):
        reasons.append("internal_junction")
    if any(bond not in actual_bonds for bond in bond_path):
        reasons.append("noncovalent_bond")
    if len(bond_path) != max(0, len(atom_path) - 1):
        reasons.append("path_length_mismatch")
    if any(
        canonical_bond(atom_path[i], atom_path[i + 1]) != bond_path[i]
        for i in range(min(len(bond_path), len(atom_path) - 1))
    ):
        reasons.append("atom_bond_order_mismatch")
    return tuple(reasons)


def _canonical_route_signature(
    start: int,
    end: int,
    atom_path: Tuple[int, ...],
    bond_path: Tuple[Tuple[int, int], ...],
    blocks: Tuple[Tuple[str, int, int], ...],
) -> Tuple[object, ...]:
    lo, hi = canonical_bond(start, end)
    oriented_atoms = atom_path if start <= end else tuple(reversed(atom_path))
    return (lo, hi, tuple(sorted(bond_path)), tuple(sorted(blocks)), oriented_atoms)


def build_reduced_multigraph(
    snapshot: Snapshot,
    *,
    junction_atom_types: Iterable[int] = (8,),
    block_library: BlockLibrary | str | Path | None = None,
    allow_pickle: bool = False,
) -> ReducedNetwork:
    """Build the validated NePoly undirected weighted multigraph ``G = (V, E)``.

    Parameters
    ----------
    snapshot:
        Parsed atomistic LAMMPS snapshot.
    junction_atom_types:
        Atom types retained as junction vertices ``V`` (default ``(8,)`` for
        amine nitrogens in DGEBA/DDS).
    block_library:
        Precomputed :data:`BlockLibrary` dict or path to a JSON (or legacy
        ``.pkl`` with ``allow_pickle=True``) block library. If ``None``, a
        generic degree-2 strand contraction is performed directly on the
        atomistic bond graph.
    allow_pickle:
        Passed through to :func:`nepoly.blocks.load_block_library` when
        ``block_library`` is a ``.pkl`` path.
    """

    junction_types = {int(t) for t in junction_atom_types}
    coarse_nodes = {
        atom_id for atom_id, atom in snapshot.atoms.items() if atom.atom_type in junction_types
    }

    graph = nx.MultiGraph()
    for atom_id in sorted(coarse_nodes):
        atom = snapshot.atoms[atom_id]
        graph.add_node(
            atom_id,
            atom_type=atom.atom_type,
            molecule_id=atom.molecule_id,
            position=atom.position,
        )

    candidates: List[Tuple[int, int, List[int], List[Tuple[int, int]], List[Tuple[str, int, int]]]] = []
    if block_library is not None:
        loaded_library = (
            load_block_library(block_library, allow_pickle=allow_pickle)
            if isinstance(block_library, (str, Path))
            else block_library
        )
        reduced_graph = _build_reduced_block_graph(
            snapshot, coarse_nodes=coarse_nodes, block_library=loaded_library
        )
        bfs_signatures: set[Tuple[int, int, Tuple[Tuple[int, int], ...]]] = set()
        for start in sorted(coarse_nodes):
            queue: deque[
                Tuple[int, List[int], List[Tuple[int, int]], List[Tuple[str, int, int]], set[int]]
            ] = deque([(start, [start], [], [], {start})])
            while queue:
                current, atom_path, bond_path, block_seq, seen = queue.popleft()
                for _, neighbor, _, data in reduced_graph.edges(current, keys=True, data=True):
                    edge_atoms = list(data.get("atom_path", [current, neighbor]))
                    edge_bonds = list(data.get("bond_path", [canonical_bond(current, neighbor)]))
                    if edge_atoms[0] != current:
                        edge_atoms = list(reversed(edge_atoms))
                        edge_bonds = [
                            canonical_bond(a, b) for a, b in zip(edge_atoms[:-1], edge_atoms[1:])
                        ]

                    next_atom_path = atom_path + edge_atoms[1:]
                    next_bond_path = bond_path + edge_bonds
                    next_blocks = list(block_seq)
                    if data.get("edge_kind") == "block":
                        next_blocks.append(
                            (
                                str(data.get("block_type", "BLOCK")),
                                min(edge_atoms[0], edge_atoms[-1]),
                                max(edge_atoms[0], edge_atoms[-1]),
                            )
                        )

                    if neighbor in coarse_nodes and neighbor != start:
                        sig = (*canonical_bond(start, neighbor), tuple(sorted(next_bond_path)))
                        if sig in bfs_signatures:
                            continue
                        bfs_signatures.add(sig)
                        candidates.append((start, neighbor, next_atom_path, next_bond_path, next_blocks))
                        continue

                    if neighbor not in seen:
                        next_seen = set(seen)
                        next_seen.update(edge_atoms[1:])
                        queue.append((neighbor, next_atom_path, next_bond_path, next_blocks, next_seen))
    else:
        visited_bonds: set[Tuple[int, int]] = set()
        for start in sorted(coarse_nodes):
            for neighbor in sorted(snapshot.neighbors.get(start, ())):
                first_bond = canonical_bond(start, neighbor)
                if first_bond in visited_bonds:
                    continue
                atom_path = [start, neighbor]
                bond_path = [first_bond]
                previous, current = start, neighbor
                while current not in coarse_nodes:
                    next_candidates = [
                        cand for cand in snapshot.neighbors.get(current, ()) if cand != previous
                    ]
                    if len(next_candidates) != 1:
                        break
                    nxt = next_candidates[0]
                    atom_path.append(nxt)
                    bond_path.append(canonical_bond(current, nxt))
                    previous, current = current, nxt
                if current in coarse_nodes:
                    candidates.append((start, current, atom_path, bond_path, []))
                    visited_bonds.update(bond_path)

    actual_bonds = {canonical_bond(a, b) for a, b in snapshot.bonds}
    seen_signatures: set[Tuple[object, ...]] = set()
    strands: Dict[str, StrandEdge] = {}
    rejected: List[RejectedRoute] = []
    counts = Counter()

    for start, end, raw_atoms, raw_bonds, raw_blocks in candidates:
        u, v = int(start), int(end)
        atom_tuple = tuple(int(a) for a in raw_atoms)
        bond_tuple = tuple(canonical_bond(int(a), int(b)) for a, b in raw_bonds)
        block_tuple = tuple((str(k), int(l), int(r)) for k, l, r in raw_blocks)

        # Orient consistently so atom_path[0] == min(u, v) and atom_path[-1] == max(u, v)
        if u > v:
            u, v = v, u
            atom_tuple = tuple(reversed(atom_tuple))
            bond_tuple = tuple(reversed(bond_tuple))
            block_tuple = tuple(reversed(block_tuple))

        reasons = _validate_candidate_route(
            snapshot, junction_types, u, v, atom_tuple, bond_tuple, block_tuple, actual_bonds
        )
        if reasons:
            rejected.append(RejectedRoute(u, v, reasons, atom_tuple, bond_tuple, block_tuple))
            continue

        signature = _canonical_route_signature(u, v, atom_tuple, bond_tuple, block_tuple)
        if signature in seen_signatures:
            rejected.append(
                RejectedRoute(u, v, ("duplicate_route",), atom_tuple, bond_tuple, block_tuple)
            )
            continue
        seen_signatures.add(signature)

        edge_key = physical_strand_id(u, v, atom_tuple)
        strand = StrandEdge(
            edge_key=edge_key,
            node_u=u,
            node_v=v,
            atom_path=list(atom_tuple),
            bond_path=list(bond_tuple),
            strand_length_bonds=len(bond_tuple),
            strand_length_atoms=max(0, len(atom_tuple) - 2),
            block_sequence=list(block_tuple),
        )
        strands[edge_key] = strand
        graph.add_edge(
            u,
            v,
            key=edge_key,
            physical_id=edge_key,
            atom_path=strand.atom_path,
            bond_path=strand.bond_path,
            strand_length_bonds=strand.strand_length_bonds,
            strand_length_atoms=strand.strand_length_atoms,
            block_sequence=strand.block_sequence,
        )
        counts["accepted_routes"] += 1

    endpoint_pairs = {canonical_bond(u, v) for u, v in graph.edges()}
    summary = {
        "nodes": graph.number_of_nodes(),
        "accepted_routes": int(counts["accepted_routes"]),
        "rejected_routes": len(rejected),
        "endpoint_pairs": len(endpoint_pairs),
        "parallel_endpoint_pairs": sum(
            1 for u, v in endpoint_pairs if graph.number_of_edges(u, v) > 1
        ),
    }
    return ReducedNetwork(graph=graph, strands=strands, rejected_routes=rejected, summary=summary)


def project_simple_graph(
    multigraph: nx.MultiGraph,
    *,
    selection: ProjectionRule = "shortest",
) -> nx.Graph:
    """Project a NePoly ``MultiGraph`` to a simple ``Graph`` with a deterministic rule.

    For weighted shortest-path distances in Appendix A of the manuscript,
    ``selection="shortest"`` selects the minimum-bond-length parallel strand
    between each connected pair of junctions.
    """

    if selection not in {"shortest", "longest", "mean"}:
        raise ValueError(f"Unsupported projection rule: {selection!r}")

    simple = nx.Graph()
    simple.add_nodes_from(multigraph.nodes(data=True))
    for u, v in sorted({canonical_bond(int(a), int(b)) for a, b in multigraph.edges()}):
        candidates = list(multigraph.get_edge_data(u, v).values())
        candidates.sort(key=lambda d: (int(d["strand_length_bonds"]), tuple(d["bond_path"])))
        chosen = candidates[0] if selection == "shortest" else candidates[-1]
        attrs = dict(chosen)
        attrs["multiplicity"] = len(candidates)
        attrs["selection_rule"] = selection
        attrs["parallel_strand_lengths_bonds"] = [int(d["strand_length_bonds"]) for d in candidates]
        if selection == "mean":
            attrs["strand_length_bonds"] = float(
                sum(int(d["strand_length_bonds"]) for d in candidates) / len(candidates)
            )
        simple.add_edge(u, v, **attrs)
    return simple
