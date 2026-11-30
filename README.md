# NePoly

**NePoly** (*Network Representation of Polymers*) is a Python package for constructing block-reduced, undirected weighted multigraphs from atomistic polymer network snapshots (LAMMPS `atom_style full`) and quantifying bridge strands, chordless cycles, weighted isometric cycles (WICs), periodic zero-winding loops, and network-assembly stage boundaries.

This repository accompanies the manuscript:

> S. Pahi, C. R. Wick, and A.-S. Smith, *"Reaction Pathway Shapes the Topology of an Epoxy Network"*.

---

## Key Capabilities

1. **Block-Reduced Multigraph Construction (`nepoly.graph`, `nepoly.blocks`)**
   - Parses LAMMPS `atom_style full` snapshots (atoms, covalent bonds, orthorhombic box bounds, optional image flags).
   - Indexes uncured monomer building blocks (e.g., DGEBA and DDS) into a portable JSON block library (with opt-in support for trusted legacy `.pkl` archives).
   - Contracts monomer interiors between portal atoms and traverses super-node-to-super-node (N–N) backbone segments, enforcing strict physical-segment invariants (simple atom path, simple bond path, no repeated blocks, no internal super nodes, covalent bonds only, no duplicate routes).
   - Retains distinct physical segments between the same super-node pair as parallel super edges in an undirected weighted `networkx.MultiGraph`, weighted by atomistic backbone-bond contour length (`strand_length_bonds`).

2. **Unwrapped & Parallel-Aware Bridge Strand Analysis (`nepoly.bridges`)**
   - Identifies single-copy bridges in the infinite periodic lift via the $\mathbb{Z}^3$ fundamental-cycle lattice. Removing one lifted edge leaves its other periodic copies available. Folded parallel-aware bridge analysis is also available.
   - Joins adjacent bridge super edges through degree-2 super nodes of the bridge-only subgraph into maximal **bridge strands** and sums their backbone-bond contour lengths ($\langle L_{\mathrm{BS}} \rangle$).
   - Integrates $\langle L_{\mathrm{BS}} \rangle(\chi)$ over cure to compute **cumulative bridge-strand exposure** ($S_{\mathrm{bridge}}^{\chi_{\mathrm{f}}}$, $S_{\mathrm{bridge}}^{\chi_{\mathrm{perc}}}$).

3. **Chordless Cycles, Weighted Isometric Cycles & Zero-Winding Filtering (`nepoly.cycles`)**
   - Extracts all zero-winding **weighted isometric cycles (WICs)** (including order-2 parallel rings) directly from lifted shortest-path trees (`extract_weighted_isometric_cycles`, default `max_junctions=44`, `max_half_distance=340`).
   - Enumerates chordless (induced) cycles up to a configurable super-node bound (`max_junctions`, default `44`) and expands parallel super edges.
   - Computes exact integer periodic winding vectors `(tx, ty, tz)` along ordered atomistic bond paths using minimum-image displacements, separating real-space (`(0, 0, 0)`) from periodic-wrapping cycles.
   - Computes atomistic backbone-bond reuse and super-edge multiplicity across retained cycles.

4. **Four-Stage Assembly Boundaries (`nepoly.stages`)**
   - Extracts $\chi_B$ (branching onset, first super node with degree $\ge 3$), *χ*<sub>*L*,5%</sub> (ensemble cyclic-redundancy onset where $f_{\mathrm{loop}} = 5$%), and $\chi_C$ (loop-dominance crossover where $f_{\mathrm{loop}} = 50$%) together with stage occupancy fractions.

---

## Installation

Requires Python $\ge 3.10$ and only three lightweight scientific dependencies (`networkx`, `numpy`, `scipy`). No C++ compiler is required.

```bash
git clone https://github.com/PULS-Labs/Nepoly.git
cd Nepoly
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
  --max-junctions 44 \
  --wics-only \
  -o results/
```

### Python API

```python
from nepoly import (
    load_snapshot,
    build_reduced_multigraph,
    compute_strand_periodic_shifts,
    analyze_bridges,
    extract_weighted_isometric_cycles,
)

snapshot = load_snapshot("examples/toy_network.data")
reduced = build_reduced_multigraph(snapshot, junction_atom_types=(8,))
shifts = compute_strand_periodic_shifts(snapshot, reduced.graph)
bridges = analyze_bridges(reduced.graph, shifts=shifts)
wics = extract_weighted_isometric_cycles(reduced.graph, shifts=shifts, max_junctions=44)
print(bridges.to_dict())
print(len(wics))
```

---

## Methodological Notes

- **Edge weight definition:** All shortest-path distances, bridge-strand lengths ($\langle L_{\mathrm{BS}} \rangle$), and loop contour lengths ($L_L$) in NePoly are weighted strictly by **atomistic backbone-bond count** (`strand_length_bonds`), not raw Euclidean Cartesian distances.
- **Periodic boundary conditions:** Periodic covalent bonds are preserved as topological adjacencies in the multigraph. Periodic winding vectors are computed by walking each segment's ordered atomistic bond path under minimum-image convention in an **orthorhombic** simulation box (triclinic cells are rejected by default). A cycle that crosses a box face and returns has net winding `(0, 0, 0)` and is retained; only cycles with nonzero net translation are excluded by the zero-winding filter.
- **Unwrapped bridges & lifted WIC isometry:** Consistent with Appendix A of the manuscript, real-space bridge super edges are identified on the periodic-unwrapped infinite network via $\mathbb{Z}^3$ cycle-lattice reduction, and WIC shortest-path checks are evaluated on the periodic-lifted multigraph so periodic-image shortcuts cannot falsely eliminate real-space loops.
- **3D Percolation:** Global 3D percolation thresholds reported in the manuscript are computed separately following Livraghi et al. (*J. Chem. Theory Comput.* 2021, 17, 6449–6457) and the PULS Group Percolation Analyzer, and are archived in the accompanying Zenodo figure-reproduction deposit.

---

## License & Citation

Released under the [MIT License](LICENSE). See [CITATION.cff](CITATION.cff) for citation metadata.
