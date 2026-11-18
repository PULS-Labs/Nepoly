# NePoly

**NePoly** (*Network Representation of Polymers*) is a Python package for constructing block-reduced, undirected weighted multigraphs from atomistic polymer network snapshots (LAMMPS `atom_style full`) and quantifying bridge scaffolds, chordless cycles, weighted-isometric cycles (WICs), periodic zero-winding loops, and network-assembly stage boundaries.

This repository accompanies the manuscript:

> S. Pahi, C. R. Wick, and A.-S. Smith, *"Reaction Pathway Controls the Topology of a Polymer Network"*, *Macromolecules* (2026).

---

## Key Capabilities

1. **Block-Reduced Multigraph Construction (`nepoly.graph`, `nepoly.blocks`)**
   - Parses LAMMPS `atom_style full` snapshots (atoms, covalent bonds, orthorhombic box bounds, optional image flags).
   - Indexes uncured monomer building blocks (e.g., DGEBA and DDS) into a portable JSON block library (with opt-in support for trusted legacy `.pkl` archives).
   - Contracts monomer interiors between portal atoms and traverses junction-to-junction (N–N) covalent strands, enforcing strict physical-strand invariants (simple atom path, simple bond path, no repeated blocks, no internal junctions, covalent bonds only, no duplicate routes).
   - Retains distinct physical strands between the same junction pair as parallel edges in an undirected weighted `networkx.MultiGraph`, weighted by atomistic covalent-bond contour length (`strand_length_bonds`).

2. **Parallel-Aware Bridge & Scaffold Analysis (`nepoly.bridges`)**
   - Identifies true multigraph bridge edges (a physical strand is a bridge if and only if removing that single keyed edge disconnects the network; parallel strands are never bridges).
   - Joins adjacent bridge edges through degree-2 vertices of the bridge-only subgraph into maximal **bridge segments** and sums their covalent-bond contour lengths.
   - Integrates mean bridge-segment contour length over cure to compute **cumulative bridge exposure**.

3. **Chordless Cycles, Weighted-Isometric Cycles & Zero-Winding Filtering (`nepoly.cycles`)**
   - Enumerates chordless (induced) cycles up to a configurable junction bound (`max_junctions`, default `35`) and expands parallel physical strands.
   - Evaluates the weighted extension of Franzblau's shortest-path ring criterion (**weighted-isometric cycles**, WICs) using all-pairs covalent-bond shortest-path distances on the minimum-weight projection.
   - Computes exact integer periodic winding vectors `(tx, ty, tz)` along ordered atomistic bond paths using minimum-image displacements, separating non-wrapping (`(0, 0, 0)`, including cycles that cross a box face and return) from periodic-wrapping cycles.
   - Computes atomistic backbone-bond reuse and reduced-strand reuse across retained chordless cycles.

4. **Four-Stage Assembly Boundaries (`nepoly.stages`)**
   - Extracts $\chi_B$ (branching onset, first junction with degree $\ge 3$), $\chi_L$ (cyclic redundancy onset, first WIC), and $\chi_C$ (closure-dominated onset, peak physical bridge count) together with stage occupancy fractions.

---

## Installation

Requires Python $\ge 3.10$ and only three lightweight scientific dependencies (`networkx`, `numpy`, `scipy`). No C++ compiler is required.

```bash
git clone <repository-url>
cd nepoly
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

---

## Quickstart

Run NePoly on the bundled synthetic toy network (`examples/toy_network.data`, 7 junctions with a zero-winding loop, a parallel strand pair, a 2-edge bridge segment, and a periodic-wrapping loop):

```bash
nepoly analyze examples/toy_network.data \
  --junction-types 8 \
  --large-loop-min 8 \
  --large-loop-max 20 \
  -o toy_results/
```

This writes `summary.json`, `summary.csv`, `strands.csv`, and `cycles.csv` to `toy_results/`.

### Building a Block Library from an Uncured Snapshot

For atomistic epoxy–amine networks (such as DGEBA/4,4'-DDS):

```bash
nepoly build-blocks uncured_liquid.data \
  --size-map 49:DGEBA,29:DDS \
  -o block_library.json

nepoly analyze cured_snapshot.data \
  --block-library block_library.json \
  --junction-types 8 \
  --max-junctions 35 \
  -o results/
```

### Python API

```python
from nepoly import (
    load_snapshot,
    build_reduced_multigraph,
    analyze_bridges,
    analyze_cycles,
)

snapshot = load_snapshot("examples/toy_network.data")
reduced = build_reduced_multigraph(snapshot, junction_atom_types=(8,))
bridges = analyze_bridges(reduced.graph)
cycle_summary, cycles = analyze_cycles(
    reduced.graph,
    snapshot=snapshot,
    max_junctions=35,
    zero_winding_only=True,
)
print(bridges.to_dict())
print(cycle_summary.to_dict())
```

---

## Methodological Notes

- **Edge weight definition:** All shortest-path distances, bridge-segment lengths, and loop contour lengths in NePoly are weighted strictly by **atomistic covalent-bond count** (`strand_length_bonds`), not raw Euclidean Cartesian distances.
- **Periodic boundary conditions:** Periodic covalent bonds are preserved as topological adjacencies in the multigraph. Periodic winding vectors are computed by walking each physical strand's ordered atomistic bond path under minimum-image convention in an **orthorhombic** simulation box (triclinic cells are rejected by default). A cycle that crosses a box face and returns has net winding `(0, 0, 0)` and is retained; only cycles with nonzero net translation are excluded by the zero-winding filter.
- **Scope of zero-winding filter:** Consistent with the manuscript, the full periodic multigraph supplies all bridge metrics and the weighted shortest-path matrix $d_G(u, v)$ for the WIC criterion; zero-winding flags filter the resulting cycle populations rather than deleting periodic bonds from the graph.
- **3D Percolation:** Global 3D percolation thresholds reported in the manuscript are computed separately following Livraghi et al. (*J. Chem. Theory Comput.* 2021, 17, 6449–6457) and the PULS Group Percolation Analyzer, and are archived in the accompanying Zenodo figure-reproduction deposit.

---

## License & Citation

Released under the [MIT License](LICENSE). See [CITATION.cff](CITATION.cff) for citation metadata.
