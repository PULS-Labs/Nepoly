"""Command-line interface for NePoly."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Sequence

import networkx as nx

from nepoly import __version__
from nepoly.blocks import build_block_library_from_snapshot, save_block_library
from nepoly.bridges import analyze_bridges, cumulative_bridge_exposure
from nepoly.cycles import (
    analyze_cycles,
    compute_strand_periodic_shifts,
    extract_weighted_isometric_cycles,
)
from nepoly.graph import build_reduced_multigraph
from nepoly.io import load_snapshot
from nepoly.stages import extract_assembly_stages


def _parse_int_list(raw: str) -> List[int]:
    return [int(item.strip()) for item in raw.split(",") if item.strip()]


def _parse_size_map(raw: str | None) -> Dict[int, str] | None:
    if not raw:
        return None
    mapping: Dict[int, str] = {}
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        size_str, label = item.split(":", 1)
        mapping[int(size_str.strip())] = label.strip().upper()
    return mapping


def _cmd_build_blocks(args: argparse.Namespace) -> int:
    snapshot = load_snapshot(args.uncured_snapshot, require_orthorhombic=not args.allow_triclinic)
    library = build_block_library_from_snapshot(
        snapshot,
        size_to_block_type=_parse_size_map(args.size_map),
        group_by=args.group_by,
    )
    out_path = save_block_library(library, args.output)
    counts = {k: len(v) for k, v in sorted(library.items())}
    print(f"Saved block library to {out_path} ({counts})")
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    snapshot = load_snapshot(args.snapshot, require_orthorhombic=not args.allow_triclinic)
    junction_types = _parse_int_list(args.junction_types)
    reduced = build_reduced_multigraph(
        snapshot,
        junction_atom_types=junction_types,
        block_library=args.block_library,
        allow_pickle=args.allow_pickle,
    )
    mg = reduced.graph
    shifts = (
        compute_strand_periodic_shifts(snapshot, mg)
        if (not args.no_zero_winding or not args.periodic_graph_bridges)
        else None
    )
    bridge_res = analyze_bridges(
        mg, shifts=None if args.periodic_graph_bridges else shifts
    )

    degrees = [deg for _, deg in mg.degree()]
    max_deg = max(degrees) if degrees else 0
    n_components = nx.number_connected_components(mg) if mg.number_of_nodes() else 0
    largest_cc = max((len(c) for c in nx.connected_components(mg)), default=0)
    cycle_rank = mg.number_of_edges() - mg.number_of_nodes() + n_components

    summary: dict[str, object] = {
        "snapshot": str(args.snapshot),
        **reduced.summary,
        "max_junction_degree": max_deg,
        "connected_components": n_components,
        "largest_component_nodes": largest_cc,
        "multigraph_cycle_rank": cycle_rank,
        **bridge_res.to_dict(),
    }

    retained_cycles = []
    if args.wics_only:
        retained_cycles = extract_weighted_isometric_cycles(
            mg,
            snapshot=snapshot if not args.no_zero_winding else None,
            shifts=shifts if not args.no_zero_winding else None,
            max_junctions=args.max_junctions,
        )
        n2 = sum(1 for c in retained_cycles if c.n_junctions == 2)
        n3p = len(retained_cycles) - n2
        n_large = sum(
            1
            for c in retained_cycles
            if c.contour_bonds >= args.large_loop_min
            and (args.large_loop_max is None or c.contour_bonds <= args.large_loop_max)
        )
        summary.update(
            {
                "n_two_cycles_zero_winding": n2,
                "n_wic_zero_winding": n3p,
                "n_wic_all_zero_winding": len(retained_cycles),
                "n_wic_large_zero_winding": n_large,
                "n_wic_compact_zero_winding": len(retained_cycles) - n_large,
            }
        )
    elif not args.bridges_only:
        cyc_summary, retained_cycles = analyze_cycles(
            mg,
            snapshot=snapshot if not args.no_zero_winding else None,
            shifts=shifts if not args.no_zero_winding else None,
            max_junctions=args.max_junctions,
            zero_winding_only=not args.no_zero_winding,
            lifted_isometry=not args.periodic_graph_isometry,
            large_loop_min_bonds=args.large_loop_min,
            large_loop_max_bonds=args.large_loop_max,
        )
        summary.update(cyc_summary.to_dict())

    if args.output_dir:
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summary.keys()))
            writer.writeheader()
            writer.writerow(summary)

        with (out_dir / "strands.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "edge_key",
                    "node_u",
                    "node_v",
                    "strand_length_bonds",
                    "strand_length_atoms",
                    "atom_path",
                ],
            )
            writer.writeheader()
            for strand in reduced.strands.values():
                writer.writerow(
                    {
                        "edge_key": strand.edge_key,
                        "node_u": strand.node_u,
                        "node_v": strand.node_v,
                        "strand_length_bonds": strand.strand_length_bonds,
                        "strand_length_atoms": strand.strand_length_atoms,
                        "atom_path": json.dumps(strand.atom_path),
                    }
                )

        if not args.bridges_only:
            with (out_dir / "cycles.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=[
                        "n_junctions",
                        "contour_bonds",
                        "is_weighted_isometric",
                        "winding_vector",
                        "junction_ids",
                        "strand_keys",
                    ],
                )
                writer.writeheader()
                for cyc in retained_cycles:
                    writer.writerow(
                        {
                            "n_junctions": cyc.n_junctions,
                            "contour_bonds": cyc.contour_bonds,
                            "is_weighted_isometric": int(cyc.is_weighted_isometric),
                            "winding_vector": json.dumps(cyc.winding_vector),
                            "junction_ids": json.dumps(cyc.junction_ids),
                            "strand_keys": json.dumps(cyc.strand_keys),
                        }
                    )
        print(f"Wrote NePoly outputs to {out_dir}")
    else:
        print(json.dumps(summary, indent=2))
    return 0


def _cmd_stages(args: argparse.Namespace) -> int:
    with Path(args.trajectory_csv).open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    stages = extract_assembly_stages(
        rows,
        cure_key=args.cure_col,
        max_degree_key=args.max_degree_col,
        wic_count_key=args.wic_col,
        bridge_count_key=args.bridge_col,
        loop_junctions_key=args.loop_junctions_col,
        bridge_junctions_key=args.bridge_junctions_col,
        chi_L_rule=args.chi_l_rule,
        chi_C_rule=args.chi_c_rule,
    )
    payload = stages.to_dict()
    if args.segment_length_col and all(args.segment_length_col in r for r in rows):
        cures = [float(r[args.cure_col]) for r in rows]
        seg_lens = [float(r[args.segment_length_col]) for r in rows]
        payload["cumulative_bridge_exposure_to_chi_C"] = (
            cumulative_bridge_exposure(cures, seg_lens, upper_cure=stages.chi_C)
            if stages.chi_C is not None
            else None
        )
    text = json.dumps(payload, indent=2)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
        print(f"Wrote stage summary to {args.output}")
    else:
        print(text)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nepoly",
        description="NePoly: block-reduced multigraph topology analysis for polymer networks.",
    )
    parser.add_argument("--version", action="version", version=f"nepoly {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_blocks = sub.add_parser(
        "build-blocks",
        help="Build a JSON block library from an uncured LAMMPS data snapshot.",
    )
    p_blocks.add_argument("uncured_snapshot", type=Path, help="Path to uncured LAMMPS data file.")
    p_blocks.add_argument("-o", "--output", type=Path, required=True, help="Output JSON path.")
    p_blocks.add_argument(
        "--size-map",
        type=str,
        default=None,
        help="Optional comma-separated atom-count labels, e.g. '49:DGEBA,29:DDS'.",
    )
    p_blocks.add_argument(
        "--group-by",
        choices=("connected_component", "molecule_id"),
        default="connected_component",
    )
    p_blocks.add_argument("--allow-triclinic", action="store_true")
    p_blocks.set_defaults(func=_cmd_build_blocks)

    p_analyze = sub.add_parser(
        "analyze",
        help="Analyze a single LAMMPS snapshot (multigraph, bridges, chordless/WIC cycles).",
    )
    p_analyze.add_argument("snapshot", type=Path, help="Path to LAMMPS atom_style full data file.")
    p_analyze.add_argument(
        "--block-library",
        type=Path,
        default=None,
        help="Optional block library (.json or legacy .pkl with --allow-pickle).",
    )
    p_analyze.add_argument("--allow-pickle", action="store_true", help="Allow trusted legacy .pkl block library.")
    p_analyze.add_argument(
        "--junction-types",
        type=str,
        default="8",
        help="Comma-separated LAMMPS atom types retained as junctions (default: '8').",
    )
    p_analyze.add_argument("--max-junctions", type=int, default=44, help="Max super nodes per cycle (default: 44).")
    p_analyze.add_argument(
        "--no-zero-winding",
        action="store_true",
        help="Disable periodic zero-winding filtering of cycles.",
    )
    p_analyze.add_argument(
        "--periodic-graph-bridges",
        action="store_true",
        help="Compute bridges on the folded periodic graph instead of the unwrapped network.",
    )
    p_analyze.add_argument(
        "--periodic-graph-isometry",
        action="store_true",
        help="Test WIC shortest paths on the folded periodic graph without lifted same-image re-check.",
    )
    p_analyze.add_argument("--wics-only", action="store_true", help="Extract lifted WICs directly without full chordless enumeration.")
    p_analyze.add_argument("--bridges-only", action="store_true", help="Skip cycle enumeration.")
    p_analyze.add_argument("--large-loop-min", type=int, default=300)
    p_analyze.add_argument("--large-loop-max", type=int, default=None)
    p_analyze.add_argument("--allow-triclinic", action="store_true")
    p_analyze.add_argument("-o", "--output-dir", type=Path, default=None, help="Directory for CSV/JSON outputs.")
    p_analyze.set_defaults(func=_cmd_analyze)

    p_stages = sub.add_parser(
        "stages",
        help="Extract four-stage assembly boundaries (chi_B, chi_L, chi_C) from a trajectory CSV.",
    )
    p_stages.add_argument("trajectory_csv", type=Path)
    p_stages.add_argument("--cure-col", default="cure")
    p_stages.add_argument("--max-degree-col", default="max_junction_degree")
    p_stages.add_argument("--wic-col", default="n_wic_zero_winding")
    p_stages.add_argument("--bridge-col", default="parallel_aware_bridge_edges")
    p_stages.add_argument("--loop-junctions-col", default="n_junctions_on_loops")
    p_stages.add_argument("--bridge-junctions-col", default="n_junctions_on_bridges")
    p_stages.add_argument(
        "--chi-l-rule",
        choices=("loop_fraction", "first_wic"),
        default="loop_fraction",
        help="Rule for chi_L: 5% loop-node fraction (default) or first WIC onset.",
    )
    p_stages.add_argument(
        "--chi-c-rule",
        choices=("loop_crossover", "bridge_peak"),
        default="loop_crossover",
        help="Rule for chi_C: loop-vs-bridge super-node crossover (default) or bridge_peak.",
    )
    p_stages.add_argument("--segment-length-col", default="mean_bridge_segment_length_bonds")
    p_stages.add_argument("-o", "--output", type=Path, default=None)
    p_stages.set_defaults(func=_cmd_stages)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
