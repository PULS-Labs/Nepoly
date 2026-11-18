"""Molecular building-block library construction and serialization.

In NePoly, uncured monomer molecules (e.g. DGEBA and DDS) are indexed into a
block library mapping each monomer type to its constituent atom IDs. When
applied to a cured snapshot, junction atoms and any atoms that gained external
crosslink bonds are preserved as *portals*, while block interiors are contracted
into portal-to-portal covalent paths.
"""

from __future__ import annotations

from collections import defaultdict, deque
import json
from pathlib import Path
import pickle
from typing import Dict, Iterable, List, Mapping, Tuple

from nepoly.io import Snapshot

BlockLibrary = Dict[str, Dict[Tuple[int, int], List[int]]]


def build_block_library_from_snapshot(
    uncured_snapshot: Snapshot,
    *,
    size_to_block_type: Mapping[int, str] | None = None,
    group_by: str = "connected_component",
) -> BlockLibrary:
    """Build a block library from an uncured LAMMPS snapshot.

    Parameters
    ----------
    uncured_snapshot:
        LAMMPS snapshot of the uncured liquid state (before crosslinking).
    size_to_block_type:
        Optional mapping from molecule atom count to block label, e.g.
        ``{49: "DGEBA", 29: "DDS"}``. Molecules whose atom count is not present
        in the mapping are labelled ``f"MOL_{size}"`` (or ``"BLOCK"`` when
        ``size_to_block_type`` is ``None``).
    group_by:
        How to partition uncured monomers: ``"connected_component"`` (default,
        derived purely from covalent bonds) or ``"molecule_id"``.
    """

    if group_by not in {"connected_component", "molecule_id"}:
        raise ValueError(f"Unsupported group_by mode: {group_by!r}")

    components: List[List[int]] = []
    if group_by == "molecule_id":
        by_mol: Dict[int, List[int]] = defaultdict(list)
        for atom_id, atom in uncured_snapshot.atoms.items():
            by_mol[atom.molecule_id].append(atom_id)
        for mol_id in sorted(by_mol):
            components.append(sorted(by_mol[mol_id]))
    else:
        seen: set[int] = set()
        for atom_id in sorted(uncured_snapshot.atoms):
            if atom_id in seen:
                continue
            queue = deque([atom_id])
            seen.add(atom_id)
            comp: List[int] = []
            while queue:
                current = queue.popleft()
                comp.append(current)
                for neighbor in uncured_snapshot.neighbors.get(current, ()):
                    if neighbor not in seen:
                        seen.add(neighbor)
                        queue.append(neighbor)
            components.append(sorted(comp))

    library: BlockLibrary = defaultdict(dict)
    for comp in components:
        if len(comp) < 2:
            continue
        if size_to_block_type is not None:
            block_type = str(size_to_block_type.get(len(comp), f"MOL_{len(comp)}")).upper()
        else:
            block_type = f"MOL_{len(comp)}"
        start, end = comp[0], comp[-1]
        internals = comp[1:-1]
        library[block_type][(start, end)] = internals

    return dict(library)


def save_block_library(library: BlockLibrary, path: str | Path) -> Path:
    """Save a block library in human-readable, safe JSON format."""

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        str(block_type).upper(): [
            {"start": int(start), "end": int(end), "internals": [int(a) for a in internals]}
            for (start, end), internals in sorted(blocks.items())
        ]
        for block_type, blocks in sorted(library.items())
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out_path


def load_block_library(path: str | Path, *, allow_pickle: bool = False) -> BlockLibrary:
    """Load a block library from JSON (default) or a trusted legacy ``.pkl`` file.

    Parameters
    ----------
    path:
        Path to a ``.json`` block library or a legacy ``.pkl`` file.
    allow_pickle:
        Must be explicitly set to ``True`` to load legacy ``.pkl`` files.
        Never load untrusted pickle files.
    """

    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Block library file not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix == ".json":
        raw = json.loads(file_path.read_text(encoding="utf-8"))
        library: BlockLibrary = {}
        for block_type, entries in raw.items():
            blocks: Dict[Tuple[int, int], List[int]] = {}
            for entry in entries:
                blocks[(int(entry["start"]), int(entry["end"]))] = [int(a) for a in entry["internals"]]
            library[str(block_type).upper()] = blocks
        return library

    if suffix in {".pkl", ".pickle"}:
        if not allow_pickle:
            raise ValueError(
                f"Refusing to unpickle {file_path} without allow_pickle=True. "
                "Convert the block library to JSON or pass allow_pickle=True for trusted archives."
            )
        with file_path.open("rb") as handle:
            data = pickle.load(handle)
        return {
            str(name).upper(): {
                (int(start), int(end)): [int(a) for a in internals]
                for (start, end), internals in blocks.items()
            }
            for name, blocks in data.items()
        }

    raise ValueError(f"Unsupported block library format: {file_path.suffix!r} (expected .json or .pkl)")
