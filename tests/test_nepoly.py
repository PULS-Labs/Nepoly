"""Unit and integration tests for NePoly."""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

from nepoly import (
    analyze_bridges,
    analyze_cycles,
    build_block_library_from_snapshot,
    build_reduced_multigraph,
    compute_strand_periodic_shifts,
    cumulative_bridge_exposure,
    extract_assembly_stages,
    extract_weighted_isometric_cycles,
    load_block_library,
    load_snapshot,
    project_simple_graph,
    save_block_library,
)
from nepoly.cli import main as cli_main
from nepoly.io import Atom, Snapshot

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"


def _make_snapshot(atoms: dict[int, tuple[int, float, float, float]], bonds: list[tuple[int, int]], box: float = 20.0) -> Snapshot:
    atom_objs = {
        aid: Atom(atom_id=aid, molecule_id=aid, atom_type=atype, charge=0.0, x=x, y=y, z=z)
        for aid, (atype, x, y, z) in atoms.items()
    }
    neighbors: dict[int, set[int]] = {aid: set() for aid in atom_objs}
    for a, b in bonds:
        neighbors[a].add(b)
        neighbors[b].add(a)
    return Snapshot(
        atoms=atom_objs,
        bonds=bonds,
        neighbors=neighbors,
        box_bounds={"x": (0.0, box), "y": (0.0, box), "z": (0.0, box)},
    )


def test_parse_lammps_and_triclinic_rejection(tmp_path: Path) -> None:
    snap = load_snapshot(EXAMPLES_DIR / "toy_network.data")
    assert len(snap.atoms) == 22
    assert np.allclose(snap.box_lengths, [20.0, 20.0, 20.0])

    triclinic = tmp_path / "triclinic.data"
    triclinic.write_text(
        "1 atoms\n0 bonds\n1 atom types\n"
        "0.0 10.0 xlo xhi\n0.0 10.0 ylo yhi\n0.0 10.0 zlo zhi\n"
        "1.0 0.0 0.0 xy xz yz\n\nAtoms\n1 1 8 0.0 1.0 1.0 1.0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Triclinic"):
        load_snapshot(triclinic)
    snap_ok = load_snapshot(triclinic, require_orthorhombic=False)
    assert len(snap_ok.atoms) == 1


def test_block_library_roundtrip_and_pickle_guard(tmp_path: Path) -> None:
    snap = _make_snapshot(
        atoms={
            1: (8, 1.0, 1.0, 1.0),
            2: (1, 2.0, 1.0, 1.0),
            3: (8, 3.0, 1.0, 1.0),
            4: (1, 10.0, 1.0, 1.0),
            5: (1, 11.0, 1.0, 1.0),
        },
        bonds=[(1, 2), (2, 3), (4, 5)],
    )
    lib = build_block_library_from_snapshot(snap, size_to_block_type={3: "DDS", 2: "DGEBA"})
    assert set(lib.keys()) == {"DDS", "DGEBA"}
    out_json = save_block_library(lib, tmp_path / "blocks.json")
    reloaded = load_block_library(out_json)
    assert reloaded == lib

    fake_pkl = tmp_path / "legacy.pkl"
    fake_pkl.write_bytes(b"")
    with pytest.raises(ValueError, match="allow_pickle=True"):
        load_block_library(fake_pkl)


def test_parallel_aware_bridges_and_segments() -> None:
    # 1 == 2 (2 parallel strands: NOT a bridge), 2 -- 3 -- 4 (2 chained bridges: 1 segment of length 7)
    mg = nx.MultiGraph()
    mg.add_nodes_from([1, 2, 3, 4])
    mg.add_edge(1, 2, key="p1", strand_length_bonds=2, atom_path=[1, 10, 2], bond_path=[(1, 10), (10, 2)])
    mg.add_edge(1, 2, key="p2", strand_length_bonds=4, atom_path=[1, 11, 12, 13, 2], bond_path=[(1, 11), (11, 12), (12, 13), (13, 2)])
    mg.add_edge(2, 3, key="b1", strand_length_bonds=3, atom_path=[2, 20, 21, 3], bond_path=[(2, 20), (20, 21), (21, 3)])
    mg.add_edge(3, 4, key="b2", strand_length_bonds=4, atom_path=[3, 30, 31, 32, 4], bond_path=[(3, 30), (30, 31), (31, 32), (32, 4)])

    res = analyze_bridges(mg)
    assert res.projected_simple_bridge_pairs == {(1, 2), (2, 3), (3, 4)}
    assert res.parallel_invalidated_pairs == {(1, 2)}
    assert res.n_bridge_edges == 2
    assert res.n_bridge_segments == 1
    assert res.segment_lengths_bonds == [7]
    assert res.mean_segment_length == pytest.approx(7.0)

    exposure = cumulative_bridge_exposure([0.0, 0.2, 0.6], [0.0, 4.0, 8.0], upper_cure=0.4)
    # 0->0.2: area 0.4; 0.2->0.4 (y=4..6): area 1.0 => total 1.4
    assert exposure == pytest.approx(1.4)


def test_weighted_isometric_rejects_external_shortcut_and_long_parallel() -> None:
    # Chordless 4-cycle 1-2-3-4-1 with long edge (1,2)=10, others=2, plus external path 1-5-2 (length 4).
    # 1-2-3-4-1 is chordless but NOT weighted isometric because d_G(1,2)=4 < d_C(1,2)=6.
    # Triangle 1-2-5 IS weighted isometric because d_C(1,2)=min(10, 4)=4 == d_G(1,2)=4.
    mg = nx.MultiGraph()
    for u, v, w, key in [
        (1, 2, 10, "e12"),
        (2, 3, 2, "e23"),
        (3, 4, 2, "e34"),
        (4, 1, 2, "e41"),
        (1, 5, 2, "e15"),
        (5, 2, 2, "e52"),
    ]:
        mg.add_edge(u, v, key=key, strand_length_bonds=w, atom_path=[u, v], bond_path=[(u, v)])

    summary, cycles = analyze_cycles(mg, snapshot=None, zero_winding_only=False)
    # Chordless cycles: (1,2,3,4) [d_C(1,2)=6 > d_G(1,2)=4 -> NOT WIC] and
    # (1,2,5) [d_C(1,2)=min(10,4)=4 == d_G(1,2)=4 -> WIC].
    assert summary.n_chordless_total == 2
    assert summary.n_wic_total == 1
    wic_cycles = [c for c in cycles if c.is_weighted_isometric]
    assert set(wic_cycles[0].junction_ids) == {1, 2, 5}

    # Now make (1,2) weight 3 (and add a parallel edge of weight 5)
    mg[1][2]["e12"]["strand_length_bonds"] = 3
    mg.add_edge(1, 2, key="e12_long", strand_length_bonds=5, atom_path=[1, 99, 2], bond_path=[(1, 99), (99, 2)])
    summary2, cycles2 = analyze_cycles(mg, snapshot=None, zero_winding_only=False)
    # Each of the 2 simple chordless cycles expands to 2 physical cycles = 4 total
    assert summary2.n_chordless_total == 4
    # Only the 2 physical cycles using the weight-3 edge are weighted-isometric
    assert summary2.n_wic_total == 2


def test_zero_winding_orientation_invariance_and_box_crossing() -> None:
    # Build two cycles on a 10x10x10 periodic box:
    # 1) Box-crossing but NON-wrapping cycle (1-2-3-1): crosses x=10->0 on 1->2 and returns 0->10 on 2->3.
    #    Net winding = (0, 0, 0) -> MUST be retained!
    # 2) Wrapping cycle (1-4-2-1): wraps around x once -> net winding = (+1 or -1, 0, 0) -> MUST be excluded!
    # Also store one strand's atom_path in descending endpoint order to verify sign orientation.
    snap = _make_snapshot(
        atoms={
            1: (8, 9.0, 2.0, 5.0),
            2: (8, 1.0, 2.0, 5.0),
            3: (8, 9.0, 6.0, 5.0),
            4: (8, 5.0, 2.0, 5.0),
            # Linkers for 1-2 across PBC (9 -> 9.8 -> 0.2 -> 1.0)
            10: (1, 9.8, 2.0, 5.0),
            11: (1, 0.2, 2.0, 5.0),
            # Linkers for 2-3 back across PBC (1.0 -> 0.2 -> 9.8 -> 9.0)
            12: (1, 0.2, 4.0, 5.0),
            13: (1, 9.8, 5.0, 5.0),
            # Linker for 3-1 interior (9.0, 4.0)
            14: (1, 9.0, 4.0, 5.0),
            # Linkers for 2-4-1 interior (1 -> 3 -> 5 -> 7 -> 9)
            15: (1, 3.0, 2.0, 5.0),
            16: (1, 7.0, 2.0, 5.0),
        },
        bonds=[
            (1, 10), (10, 11), (11, 2),
            (2, 12), (12, 13), (13, 3),
            (3, 14), (14, 1),
            (2, 15), (15, 4),
            (4, 16), (16, 1),
        ],
        box=10.0,
    )
    reduced = build_reduced_multigraph(snap, junction_atom_types=(8,))
    mg = reduced.graph

    # Manually reverse one strand's stored atom_path to descending order (hi -> lo) to test orientation guard
    for u, v, k, attrs in mg.edges(keys=True, data=True):
        if {u, v} == {1, 2}:
            attrs["atom_path"] = list(reversed(attrs["atom_path"]))

    shifts = compute_strand_periodic_shifts(snap, mg)
    # 1 -> 2 crosses from x=9.8 to x=0.2, delta = -9.6, rint(-0.96) = -1
    k12 = next(k for u, v, k in mg.edges(keys=True) if {u, v} == {1, 2})
    assert shifts[str(k12)] == (-1, 0, 0)

    summary, retained = analyze_cycles(mg, snapshot=snap, zero_winding_only=True)
    # Chordless cycles: (1,2,3) [zero-winding] and (1,2,4) [wrapping]
    assert summary.n_chordless_total == 2
    assert summary.n_chordless_zero_winding == 1
    assert len(retained) == 1
    assert set(retained[0].junction_ids) == {1, 2, 3}
    assert retained[0].winding_vector == (0, 0, 0)


def test_assembly_stages() -> None:
    traj = [
        {"cure": 0.05, "max_junction_degree": 2, "n_wic_zero_winding": 0, "parallel_aware_bridge_edges": 10, "n_junctions_on_loops": 0, "n_junctions_on_bridges": 20},
        {"cure": 0.20, "max_junction_degree": 3, "n_wic_zero_winding": 0, "parallel_aware_bridge_edges": 40, "n_junctions_on_loops": 0, "n_junctions_on_bridges": 50},
        {"cure": 0.45, "max_junction_degree": 4, "n_wic_zero_winding": 2, "parallel_aware_bridge_edges": 90, "n_junctions_on_loops": 6, "n_junctions_on_bridges": 100},
        {"cure": 0.60, "max_junction_degree": 4, "n_wic_zero_winding": 20, "parallel_aware_bridge_edges": 120, "n_junctions_on_loops": 60, "n_junctions_on_bridges": 110},
        {"cure": 0.75, "max_junction_degree": 4, "n_wic_zero_winding": 45, "parallel_aware_bridge_edges": 80, "n_junctions_on_loops": 130, "n_junctions_on_bridges": 90},
        {"cure": 0.90, "max_junction_degree": 4, "n_wic_zero_winding": 80, "parallel_aware_bridge_edges": 40, "n_junctions_on_loops": 180, "n_junctions_on_bridges": 50},
    ]
    # Default loop_fraction (f_loop = 5%) interpolates between (0.20, 0.0) and (0.45, 6/106)
    stages_f = extract_assembly_stages(traj)
    expected_chi_l = 0.20 + 0.05 * (0.45 - 0.20) / (6.0 / 106.0)
    assert stages_f.chi_B == pytest.approx(0.20)
    assert stages_f.chi_L == pytest.approx(expected_chi_l)
    assert stages_f.chi_C == pytest.approx(0.75)

    stages = extract_assembly_stages(traj, chi_L_rule="first_wic")
    assert stages.chi_B == pytest.approx(0.20)
    assert stages.chi_L == pytest.approx(0.45)
    assert stages.chi_C == pytest.approx(0.75)
    assert stages.stage_I_fraction == pytest.approx(0.20 / 0.90)
    assert stages.stage_IV_fraction == pytest.approx(0.15 / 0.90)

    legacy = extract_assembly_stages(traj, chi_L_rule="first_wic", chi_C_rule="bridge_peak")
    assert legacy.chi_C == pytest.approx(0.60)


def test_unwrapped_bridges_and_lifted_wic_rescue() -> None:
    # 1) Wrapping triangle: 0 folded bridges -> 3 unwrapped real-space bridges
    toy = nx.MultiGraph()
    toy.add_edge(1, 2, key="a", strand_length_bonds=10, atom_path=[1, 2], bond_path=[(1, 2)])
    toy.add_edge(2, 3, key="b", strand_length_bonds=10, atom_path=[2, 3], bond_path=[(2, 3)])
    toy.add_edge(1, 3, key="c", strand_length_bonds=10, atom_path=[1, 3], bond_path=[(1, 3)])
    shifts = {"a": (0, 0, 0), "b": (0, 0, 0), "c": (1, 0, 0)}
    assert analyze_bridges(toy).n_bridge_edges == 0
    assert analyze_bridges(toy, shifts=shifts).n_bridge_edges == 3

    # 2) Zero-winding 4-cycle (1-2-3-4-1, side weights=10 => d_C(1,3)=20),
    #    plus a periodic-wrapping path 1 -> 5 -> 3 (weight 5, shift=(1,0,0)).
    #    Folded Dijkstra sees d_G(1,3)=5 < 20 (rejects); lifted check verifies
    #    that (3,(0,0,0)) has no same-image shortcut (retains as a lifted WIC).
    mg = nx.MultiGraph()
    mg.add_edge(1, 2, key="e12", strand_length_bonds=10, atom_path=[1, 2], bond_path=[(1, 2)])
    mg.add_edge(2, 3, key="e23", strand_length_bonds=10, atom_path=[2, 3], bond_path=[(2, 3)])
    mg.add_edge(3, 4, key="e34", strand_length_bonds=10, atom_path=[3, 4], bond_path=[(3, 4)])
    mg.add_edge(4, 1, key="e41", strand_length_bonds=10, atom_path=[4, 1], bond_path=[(4, 1)])
    mg.add_edge(1, 5, key="e15", strand_length_bonds=2, atom_path=[1, 5], bond_path=[(1, 5)])
    mg.add_edge(5, 3, key="e53", strand_length_bonds=3, atom_path=[5, 3], bond_path=[(5, 3)])
    sh = {"e12": (0, 0, 0), "e23": (0, 0, 0), "e34": (0, 0, 0), "e41": (0, 0, 0), "e15": (1, 0, 0), "e53": (0, 0, 0)}

    s_folded, _ = analyze_cycles(mg, shifts=sh, zero_winding_only=True, lifted_isometry=False)
    s_lifted, _ = analyze_cycles(mg, shifts=sh, zero_winding_only=True, lifted_isometry=True)
    direct_wics = extract_weighted_isometric_cycles(mg, shifts=sh, include_two_cycles=False)
    assert s_folded.n_wic_zero_winding == 0
    assert s_lifted.n_wic_zero_winding == 1
    assert s_lifted.n_wic_rescued_by_lift == 1
    assert len(direct_wics) == 1
    assert direct_wics[0].contour_bonds == 40


def test_unwrapped_bridges_single_lifted_edge_and_parallel_segments() -> None:
    # 1) Regression: U-V with three parallel edges of shifts -1, 0, +1.
    #    Removing only U0-V0 leaves U0 --(e_-1)--> V(-1) --(e_0@-1)--> U(-1) --(e_+1)--> V0,
    #    so none of the three edges is a single-lifted-edge bridge.
    g3 = nx.MultiGraph()
    g3.add_edge(0, 1, key="em", strand_length_bonds=10)
    g3.add_edge(0, 1, key="e0", strand_length_bonds=10)
    g3.add_edge(0, 1, key="ep", strand_length_bonds=10)
    shifts3 = {"em": (-1, 0, 0), "e0": (0, 0, 0), "ep": (1, 0, 0)}
    res3 = analyze_bridges(g3, shifts=shifts3)
    assert res3.n_bridge_edges == 0

    # 2) Regression: Two parallel lifted bridge edges (shifts 0 and +1, weights 10 and 18)
    #    must not collapse into a single simple-graph edge of length 18.
    g2 = nx.MultiGraph()
    g2.add_edge(0, 1, key="e0", strand_length_bonds=10)
    g2.add_edge(0, 1, key="e1", strand_length_bonds=18)
    shifts2 = {"e0": (0, 0, 0), "e1": (1, 0, 0)}
    res2 = analyze_bridges(g2, shifts=shifts2)
    assert res2.n_bridge_edges == 2
    assert sorted(res2.segment_lengths_bonds) == [10, 18]

    # 3) Attached degree-3 junction (node 1 connects to node 2): the two parallel lifted
    #    bridge edges (0-1 with shifts 0 and +1) chain through degree-2 node 0 into a
    #    single segment of length 10 + 18 = 28, plus the 1-2 segment of length 12.
    g2_branch = nx.MultiGraph()
    g2_branch.add_edge(0, 1, key="e0", strand_length_bonds=10)
    g2_branch.add_edge(0, 1, key="e1", strand_length_bonds=18)
    g2_branch.add_edge(1, 2, key="e2", strand_length_bonds=12)
    shifts2b = {"e0": (0, 0, 0), "e1": (1, 0, 0), "e2": (0, 0, 0)}
    res2b = analyze_bridges(g2_branch, shifts=shifts2b)
    assert res2b.n_bridge_edges == 3
    assert sorted(res2b.segment_lengths_bonds) == [12, 28]


def test_end_to_end_toy_network_and_cli(tmp_path: Path) -> None:
    out_dir = tmp_path / "toy_out"
    rc = cli_main(
        [
            "analyze",
            str(EXAMPLES_DIR / "toy_network.data"),
            "--junction-types",
            "8",
            "--large-loop-min",
            "8",
            "--large-loop-max",
            "20",
            "-o",
            str(out_dir),
        ]
    )
    assert rc == 0
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    # 7 junctions, 9 strands (4 in square + 1 parallel + 2 bridges + 2 real-space bridges in wrapping triangle)
    assert summary["nodes"] == 7
    assert summary["accepted_routes"] == 9
    assert summary["parallel_endpoint_pairs"] == 1
    assert summary["parallel_aware_bridge_edges"] == 4
    # Legacy periodic-graph bridges reproduces v1.0.0 count (2)
    out_legacy = tmp_path / "toy_legacy"
    assert cli_main([
        "analyze", str(EXAMPLES_DIR / "toy_network.data"), "--junction-types", "8",
        "--periodic-graph-bridges", "--bridges-only", "-o", str(out_legacy),
    ]) == 0
    assert json.loads((out_legacy / "summary.json").read_text(encoding="utf-8"))["parallel_aware_bridge_edges"] == 2
    # 1-2-3-4-1 (2 physical choices due to parallel edge 2-3, both zero-winding) + 1-7-2-1 (wrapping)
    assert summary["n_chordless_total"] == 3
    assert summary["n_chordless_zero_winding"] == 2
    # Only the shorter parallel strand (2 bonds) on 1-2-3-4-1 is weighted-isometric
    assert summary["n_wic_zero_winding"] == 1
    assert summary["n_wic_large_zero_winding"] == 1
    assert (out_dir / "summary.csv").is_file()
    assert (out_dir / "strands.csv").is_file()
    assert (out_dir / "cycles.csv").is_file()
