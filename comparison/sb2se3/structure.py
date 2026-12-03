"""The Sb2Se3 structure that every code uses (Pnma, ICSD 30973).

The 20 atoms of the cell come from the cell lengths and the five 4c sites, in
the order of the expanded CIF of the paper. ``acom2d_repro.sb2se3.structure``
builds the same atoms for scatterem. This file needs only NumPy, so py4DSTEM
and pyxem read the same 20 atoms and not three CIF parsers' readings.
"""

from __future__ import annotations

import numpy as np

CELL = (11.7938, 3.9858, 11.6478)
SITES = (  # (Z, x, y, z)
    (51, 0.03036, 0.25, 0.32789),  # Sb1
    (51, 0.14745, 0.75, 0.03965),  # Sb2
    (34, 0.0536, 0.25, 0.8713),  # Se1
    (34, 0.1289, 0.75, 0.4447),  # Se2
    (34, 0.2141, 0.25, 0.19486),  # Se3
)


def load_structure() -> dict:
    """Fractional coordinates (20, 3), atomic numbers (20,), cell lengths (3,)."""
    frac, Z = [], []
    for z_, x, y, z in SITES:
        for p in ((x + 0.5, y, 0.5 - z), (x, y, z), (0.5 - x, y + 0.5, z + 0.5),
                  (-x, y + 0.5, -z)):
            frac.append(np.mod(p, 1.0))
            Z.append(z_)
    order = np.argsort(-np.asarray(Z), kind="stable")  # Sb first, as the CIF
    return {"frac": np.asarray(frac)[order], "Z": np.asarray(Z)[order],
            "cell": np.asarray(CELL)}
