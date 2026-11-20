"""Four-stage network assembly boundary extraction (chi_B, chi_L, chi_C).

Implements Section 2.4 & 3.3 of the manuscript:
- Stage I   (early assembly):               ``0     -> chi_B``
- Stage II  (scaffold growth):              ``chi_B -> chi_L``
- Stage III (scaffold-closure coexistence): ``chi_L -> chi_C``
- Stage IV  (closure-dominated growth):     ``chi_C -> chi_end``

Where:
- ``chi_B``: first cure value at which any junction node has degree ``>= 3``.
- ``chi_L``: first cure value at which at least one weighted-isometric cycle
  (WIC) is present.
- ``chi_C``: cure value at which the number of parallel-aware physical bridge
  edges reaches its maximum.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence


@dataclass(slots=True)
class AssemblyStages:
    """Stage boundaries and occupancy fractions for one curing trajectory."""

    chi_B: float | None
    chi_L: float | None
    chi_C: float | None
    chi_end: float
    stage_I_fraction: float | None
    stage_II_fraction: float | None
    stage_III_fraction: float | None
    stage_IV_fraction: float | None

    def to_dict(self) -> dict[str, float | None]:
        return {
            "chi_B": self.chi_B,
            "chi_L": self.chi_L,
            "chi_C": self.chi_C,
            "chi_end": self.chi_end,
            "stage_I_fraction": self.stage_I_fraction,
            "stage_II_fraction": self.stage_II_fraction,
            "stage_III_fraction": self.stage_III_fraction,
            "stage_IV_fraction": self.stage_IV_fraction,
        }


def extract_assembly_stages(
    records: Sequence[Mapping[str, float | int]],
    *,
    cure_key: str = "cure",
    max_degree_key: str = "max_junction_degree",
    wic_count_key: str = "n_wic_zero_winding",
    bridge_count_key: str = "parallel_aware_bridge_edges",
    loop_junctions_key: str = "n_junctions_on_loops",
    bridge_junctions_key: str = "n_junctions_on_bridges",
    chi_C_rule: str = "loop_crossover",
) -> AssemblyStages:
    """Extract ``chi_B``, ``chi_L``, ``chi_C``, and stage fractions from trajectory rows.

    Parameters
    ----------
    chi_C_rule:
        ``"loop_crossover"`` (default, matching the manuscript) selects the first cure
        at which ``n_junctions_on_loops > n_junctions_on_bridges``.
        ``"bridge_peak"`` (legacy v1.0.0) selects the cure of maximum bridge-edge count.
    """

    if not records:
        raise ValueError("Cannot extract assembly stages from an empty trajectory.")
    if chi_C_rule not in ("loop_crossover", "bridge_peak"):
        raise ValueError(f"Unsupported chi_C_rule: {chi_C_rule!r}")

    ordered = sorted(records, key=lambda r: float(r[cure_key]))
    chi_end = float(ordered[-1][cure_key])

    chi_B = next(
        (float(r[cure_key]) for r in ordered if int(r[max_degree_key]) >= 3),
        None,
    )
    chi_L = next(
        (float(r[cure_key]) for r in ordered if int(r[wic_count_key]) >= 1),
        None,
    )
    if chi_C_rule == "loop_crossover":
        chi_C = next(
            (
                float(r[cure_key])
                for r in ordered
                if int(r[loop_junctions_key]) > int(r[bridge_junctions_key])
            ),
            None,
        )
    else:
        peak_row = max(ordered, key=lambda r: (int(r[bridge_count_key]), -float(r[cure_key])))
        chi_C = float(peak_row[cure_key]) if int(peak_row[bridge_count_key]) > 0 else None

    if (
        chi_end > 0.0
        and chi_B is not None
        and chi_L is not None
        and chi_C is not None
        and 0.0 <= chi_B <= chi_L <= chi_C <= chi_end
    ):
        s1 = chi_B / chi_end
        s2 = (chi_L - chi_B) / chi_end
        s3 = (chi_C - chi_L) / chi_end
        s4 = (chi_end - chi_C) / chi_end
    else:
        s1 = s2 = s3 = s4 = None

    return AssemblyStages(
        chi_B=chi_B,
        chi_L=chi_L,
        chi_C=chi_C,
        chi_end=chi_end,
        stage_I_fraction=s1,
        stage_II_fraction=s2,
        stage_III_fraction=s3,
        stage_IV_fraction=s4,
    )
