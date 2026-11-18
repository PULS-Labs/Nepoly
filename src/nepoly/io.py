"""LAMMPS ``atom_style full`` data-file parser for polymer network snapshots."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Dict, Iterable, List, Tuple

import numpy as np

SECTION_NAMES = {
    "Atoms",
    "Bonds",
    "Angles",
    "Dihedrals",
    "Impropers",
    "Masses",
    "Velocities",
    "Pair Coeffs",
    "Bond Coeffs",
    "Angle Coeffs",
    "Dihedral Coeffs",
    "Improper Coeffs",
}

_TRICLINIC_PATTERN = re.compile(r"\b(?:xy\s+xz\s+yz|avec|bvec|cvec)\b")


@dataclass(slots=True)
class Atom:
    """Single atom record parsed from a LAMMPS ``atom_style full`` data file."""

    atom_id: int
    molecule_id: int
    atom_type: int
    charge: float
    x: float
    y: float
    z: float
    image_flags: Tuple[int, int, int] | None = None

    @property
    def position(self) -> Tuple[float, float, float]:
        return (self.x, self.y, self.z)


@dataclass(slots=True)
class Snapshot:
    """Atomistic polymer network snapshot containing atoms, bonds, and box bounds."""

    atoms: Dict[int, Atom]
    bonds: List[Tuple[int, int]]
    neighbors: Dict[int, set[int]]
    box_bounds: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    metadata: Dict[str, object] = field(default_factory=dict)

    @property
    def box_lengths(self) -> np.ndarray:
        """Return orthorhombic box lengths ``[Lx, Ly, Lz]``."""

        missing = [axis for axis in ("x", "y", "z") if axis not in self.box_bounds]
        if missing:
            raise ValueError(f"Snapshot is missing box bounds for axes: {missing}")
        lengths = np.array(
            [self.box_bounds[axis][1] - self.box_bounds[axis][0] for axis in ("x", "y", "z")],
            dtype=float,
        )
        if not np.all(lengths > 0.0):
            raise ValueError(f"Non-positive box lengths encountered: {lengths.tolist()}")
        return lengths


def _clean_lines(path: Path) -> Iterable[str]:
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.split("#", 1)[0].strip()
            if line:
                yield line


def parse_lammps_data(path: str | Path, *, require_orthorhombic: bool = True) -> Snapshot:
    """Parse a LAMMPS ``atom_style full`` data file into a :class:`Snapshot`.

    Parameters
    ----------
    path:
        Path to the LAMMPS data file (any filename extension or extensionless).
    require_orthorhombic:
        If ``True`` (default), reject triclinic headers (``xy xz yz`` / ``avec``)
        because periodic minimum-image winding assumes an orthorhombic cell.
    """

    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"LAMMPS data file not found: {file_path}")

    header_counts: Dict[str, int] = {}
    box_bounds: Dict[str, Tuple[float, float]] = {}
    atoms: Dict[int, Atom] = {}
    bonds: List[Tuple[int, int]] = []
    neighbors: Dict[int, set[int]] = defaultdict(set)

    current_section: str | None = None
    for line in _clean_lines(file_path):
        parts = line.split()
        joined_two = " ".join(parts[:2]) if len(parts) >= 2 else ""
        if line in SECTION_NAMES or joined_two in SECTION_NAMES:
            current_section = line if line in SECTION_NAMES else joined_two
            continue

        if current_section is None:
            if require_orthorhombic and _TRICLINIC_PATTERN.search(line):
                raise ValueError(
                    f"Triclinic simulation cell detected in {file_path}; "
                    "NePoly periodic winding requires an orthorhombic box."
                )
            if len(parts) == 4 and parts[2] in {"xlo", "ylo", "zlo"} and parts[3] in {"xhi", "yhi", "zhi"}:
                axis = parts[2][0]
                box_bounds[axis] = (float(parts[0]), float(parts[1]))
                continue
            if len(parts) >= 2 and parts[1].isalpha():
                try:
                    header_counts[" ".join(parts[1:])] = int(parts[0])
                except ValueError:
                    pass
            continue

        if current_section == "Atoms":
            if len(parts) not in {7, 10}:
                raise ValueError(f"Unsupported Atoms entry in {file_path}: {line}")
            atom_id, molecule_id, atom_type = map(int, parts[:3])
            charge = float(parts[3])
            x, y, z = map(float, parts[4:7])
            image_flags = tuple(map(int, parts[7:10])) if len(parts) == 10 else None
            atoms[atom_id] = Atom(
                atom_id=atom_id,
                molecule_id=molecule_id,
                atom_type=atom_type,
                charge=charge,
                x=x,
                y=y,
                z=z,
                image_flags=image_flags,
            )
            continue

        if current_section == "Bonds":
            if len(parts) < 4:
                raise ValueError(f"Malformed Bonds entry in {file_path}: {line}")
            atom_a, atom_b = int(parts[2]), int(parts[3])
            bonds.append((atom_a, atom_b))
            neighbors[atom_a].add(atom_b)
            neighbors[atom_b].add(atom_a)

    for atom_id in atoms:
        neighbors.setdefault(atom_id, set())

    metadata: Dict[str, object] = {
        "header_counts": header_counts,
        "source": str(file_path),
    }
    return Snapshot(
        atoms=atoms,
        bonds=bonds,
        neighbors=dict(neighbors),
        box_bounds=box_bounds,
        metadata=metadata,
    )


def load_snapshot(path: str | Path, *, require_orthorhombic: bool = True) -> Snapshot:
    """Alias for :func:`parse_lammps_data`."""

    return parse_lammps_data(path, require_orthorhombic=require_orthorhombic)
