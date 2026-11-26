"""Four-stage network assembly boundary extraction (chi_B, chi_L,5%, chi_C).

Implements Section 2.4 & 3.4 of the accompanying manuscript:
- Stage I   (early assembly):               ``0        -> chi_B``
- Stage II  (scaffold growth):              ``chi_B    -> chi_L``
- Stage III (scaffold-closure coexistence): ``chi_L    -> chi_C``
- Stage IV  (closure-dominated growth):     ``chi_C    -> chi_end``

Where:
- ``chi_B``: first cure value at which any super node has degree ``>= 3``.
- ``chi_L``: ensemble cyclic-redundancy onset ``chi_L,5%`` where the fraction
  of super nodes on loops ``f_loop = N_loop / (N_loop + N_bridge)`` first
  reaches 5% (default ``chi_L_rule="loop_fraction"``), or first WIC onset
  (``chi_L_rule="first_wic"``).
- ``chi_C``: loop-dominance crossover where ``f_loop`` first exceeds 50%
  (default ``chi_C_rule="loop_crossover"``), or peak bridge-edge count
  (``chi_C_rule="bridge_peak"``).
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


def _first_threshold_crossing(
    ordered: Sequence[Mapping[str, float | int]],
    cure_key: str,
    values: Sequence[float],
    threshold: float,
) -> float | None:
    """Linearly interpolate the first cure at which ``values`` reaches ``threshold``."""

    for idx, val in enumerate(values):
        if val >= threshold:
            if idx == 0:
                return float(ordered[0][cure_key])
            x0 = float(ordered[idx - 1][cure_key])
            x1 = float(ordered[idx][cure_key])
            y0, y1 = values[idx - 1], val
            return x0 + (threshold - y0) * (x1 - x0) / (y1 - y0) if y1 != y0 else x1
    return None


def extract_assembly_stages(
    records: Sequence[Mapping[str, float | int]],
    *,
    cure_key: str = "cure",
    max_degree_key: str = "max_junction_degree",
    wic_count_key: str = "n_wic_zero_winding",
    bridge_count_key: str = "parallel_aware_bridge_edges",
    loop_junctions_key: str = "n_junctions_on_loops",
    bridge_junctions_key: str = "n_junctions_on_bridges",
    chi_L_rule: str = "loop_fraction",
    loop_fraction_threshold: float = 0.05,
    chi_C_rule: str = "loop_crossover",
) -> AssemblyStages:
    """Extract ``chi_B``, ``chi_L``, ``chi_C``, and stage fractions from trajectory rows.

    Parameters
    ----------
    chi_L_rule:
        ``"loop_fraction"`` (default, matching the manuscript) linearly interpolates
        the first cure at which ``f_loop = N_loop / (N_loop + N_bridge) >= loop_fraction_threshold``
        (default ``0.05``). ``"first_wic"`` selects the first snapshot with at least one WIC.
    chi_C_rule:
        ``"loop_crossover"`` (default, matching the manuscript) selects the first cure
        at which ``n_junctions_on_loops > n_junctions_on_bridges`` (``f_loop > 0.50``).
        ``"bridge_peak"`` selects the cure of maximum bridge-edge count.
    """

    if not records:
        raise ValueError("Cannot extract assembly stages from an empty trajectory.")
    if chi_L_rule not in ("loop_fraction", "first_wic"):
        raise ValueError(f"Unsupported chi_L_rule: {chi_L_rule!r}")
    if chi_C_rule not in ("loop_crossover", "bridge_peak"):
        raise ValueError(f"Unsupported chi_C_rule: {chi_C_rule!r}")

    ordered = sorted(records, key=lambda r: float(r[cure_key]))
    chi_end = float(ordered[-1][cure_key])

    chi_B = next(
        (float(r[cure_key]) for r in ordered if int(r[max_degree_key]) >= 3),
        None,
    )
    if chi_L_rule == "loop_fraction":
        f_loop = [
            float(r[loop_junctions_key]) / (float(r[loop_junctions_key]) + float(r[bridge_junctions_key]))
            if (float(r[loop_junctions_key]) + float(r[bridge_junctions_key])) > 0.0
            else 0.0
            for r in ordered
        ]
        chi_L = _first_threshold_crossing(ordered, cure_key, f_loop, loop_fraction_threshold)
    else:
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
