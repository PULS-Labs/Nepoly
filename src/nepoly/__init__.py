"""NePoly: Block-reduced multigraph topology analysis for crosslinked polymer networks."""

from nepoly.blocks import (
    BlockLibrary,
    build_block_library_from_snapshot,
    load_block_library,
    save_block_library,
)
from nepoly.bridges import (
    BridgeAnalysis,
    analyze_bridges,
    cumulative_bridge_exposure,
    find_parallel_aware_bridges,
    find_unwrapped_bridges,
    maximal_bridge_segment_lengths,
)
from nepoly.cycles import (
    CycleAnalysisSummary,
    PhysicalCycle,
    all_pairs_bond_distances,
    analyze_cycles,
    compute_strand_periodic_shifts,
    count_zero_winding_two_cycles,
    enumerate_simple_chordless_cycles,
    extract_weighted_isometric_cycles,
    is_every_pair_weighted_isometric,
    iter_physical_chordless_cycles,
)
from nepoly.graph import (
    ReducedNetwork,
    RejectedRoute,
    StrandEdge,
    build_atom_graph,
    build_reduced_multigraph,
    canonical_bond,
    physical_strand_id,
    project_simple_graph,
)
from nepoly.io import Atom, Snapshot, load_snapshot, parse_lammps_data
from nepoly.stages import AssemblyStages, extract_assembly_stages

__all__ = [
    "AssemblyStages",
    "Atom",
    "BlockLibrary",
    "BridgeAnalysis",
    "CycleAnalysisSummary",
    "PhysicalCycle",
    "ReducedNetwork",
    "RejectedRoute",
    "Snapshot",
    "StrandEdge",
    "all_pairs_bond_distances",
    "analyze_bridges",
    "analyze_cycles",
    "build_atom_graph",
    "build_block_library_from_snapshot",
    "build_reduced_multigraph",
    "canonical_bond",
    "compute_strand_periodic_shifts",
    "count_zero_winding_two_cycles",
    "cumulative_bridge_exposure",
    "enumerate_simple_chordless_cycles",
    "extract_assembly_stages",
    "extract_weighted_isometric_cycles",
    "find_parallel_aware_bridges",
    "find_unwrapped_bridges",
    "is_every_pair_weighted_isometric",
    "iter_physical_chordless_cycles",
    "load_block_library",
    "load_snapshot",
    "maximal_bridge_segment_lengths",
    "parse_lammps_data",
    "physical_strand_id",
    "project_simple_graph",
    "save_block_library",
]

__version__ = "1.2.1"
