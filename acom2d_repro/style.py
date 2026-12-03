"""Shared figure style for the 01_acom2d paper figures.

Panel letters are bold uppercase (Microscopy and Microanalysis asks for A, B,
C in the upper-left corner), 8 pt, top-left outside the panel; all other
text is sans-serif at 5-7 pt. Method colours are fixed per method (never by
rank) and every method also has its own marker, so identity never rests on
colour alone.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import numpy as np

FIG_DIR = Path(__file__).resolve().parents[2] / "typst" / "figures"
DOUBLE_COL_IN = 7.0

# Categorical slots 1-4 of the validated default palette (light surface).
METHOD_STYLE = {
    "scatterem": {"color": "#2a78d6", "marker": "o", "label": "scatterem"},
    "py4dstem_native": {"color": "#eb6834", "marker": "s", "label": "py4DSTEM"},
    "py4dstem": {"color": "#eda100", "marker": "D", "label": "py4DSTEM (matched)"},
    "pyxem": {"color": "#1baf7a", "marker": "^", "label": "pyxem"},
    # same scatterem run, before refinement (categorical slot 5)
    "scatterem_coarse": {"color": "#e87ba4", "marker": "v", "label": "scatterem (coarse)"},
    # same run, each match refined alone by the single-orientation refiner of
    # bb29088ed (before the point-process refiner; refine_scatterem.py keeps it)
    "scatterem_single": {"color": "#8a63c9", "marker": "P", "label": "scatterem (single)"},
}
INK = "#222222"
MUTED = "#888888"


def apply() -> None:
    """Set matplotlib rcParams for paper figures."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "Nimbus Sans", "DejaVu Sans"],
            "font.size": 6,
            "axes.titlesize": 6,
            "axes.labelsize": 6,
            "xtick.labelsize": 5,
            "ytick.labelsize": 5,
            "legend.fontsize": 5,
            "axes.linewidth": 0.5,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.major.size": 2,
            "ytick.major.size": 2,
            "lines.linewidth": 1.0,
            "lines.markersize": 3,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "savefig.dpi": 600,
        }
    )


def panel_label(ax, letter: str, dx: float = -0.02, dy: float = 0.02) -> None:
    """Bold uppercase panel letter, 8 pt, just outside the top-left corner.

    Callers may pass lowercase letters; the journal asks for uppercase.
    """
    fig = ax.figure
    bb = ax.get_position()
    fig.text(
        bb.x0 + dx,
        bb.y1 + dy,
        letter.upper(),
        fontsize=8,
        fontweight="bold",
        ha="right",
        va="bottom",
    )


def scalebar(ax, length: float, label: str, *, loc: str = "lower left",
             color: str = INK, box: bool = False, fontsize: float = 5) -> None:
    """Scale bar of ``length`` data units with its label.

    ``box=True`` puts the bar on a light box, for a panel whose corner holds
    data. Every image panel carries its own bar: real space in nm, reciprocal
    space in 1/Angstrom.
    """
    from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar

    lo, hi = ax.get_ylim()
    sb = AnchoredSizeBar(
        ax.transData, length, label, loc, pad=0.25, borderpad=0.3, sep=1.5,
        color=color, frameon=box, size_vertical=abs(hi - lo) / 60,
        fontproperties={"size": fontsize},
    )
    if box:
        sb.patch.set_facecolor("white")
        sb.patch.set_alpha(0.75)
        sb.patch.set_edgecolor("none")
    ax.add_artist(sb)


def save(fig, name: str) -> list[Path]:
    """Write ``<name>.pdf`` and ``<name>.png`` into ``typst/figures``."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = [FIG_DIR / f"{name}.pdf", FIG_DIR / f"{name}.png"]
    for p in out:
        fig.savefig(p, bbox_inches="tight", pad_inches=0.02)
    return out


# ----------------------------------------------------------------- IPF colours
def ipf_colors(beam_crystal: np.ndarray) -> np.ndarray:
    """Cubic m-3m IPF colours along the beam: red [001], green [101], blue [111].

    ``beam_crystal`` (N, 3) is the beam direction in the crystal frame; the
    sign is irrelevant under Laue symmetry.
    """
    v = np.sort(np.abs(beam_crystal), axis=1)  # 0 <= x <= y <= z
    v = v / np.linalg.norm(v, axis=1, keepdims=True).clip(1e-12)
    rgb = np.stack(
        [v[:, 2] - v[:, 1], v[:, 1] - v[:, 0], v[:, 0] * np.sqrt(3.0)], axis=1
    )
    rgb = rgb / rgb.max(axis=1, keepdims=True).clip(1e-12)
    return rgb**0.5


def beam_in_crystal(quats: np.ndarray) -> np.ndarray:
    """Beam (+z lab) in the crystal frame for crystal->lab quaternions (w,x,y,z).

    With ``R`` crystal->lab, the crystal-frame beam is ``R^T e_z``: the third
    row of ``R``.
    """
    q = np.asarray(quats, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True).clip(1e-12)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack(
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], axis=-1
    )


def ipf_key(ax, fontsize: float = 5, color: str = "black") -> None:
    """Draw the m-3m IPF colour key (stereographic standard triangle)."""
    t = np.linspace(0, 1, 160)
    u, s = np.meshgrid(t, t)
    d = np.stack([u * s, s, np.ones_like(s)], -1).reshape(-1, 3)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    p = d[:, :2] / (1 + d[:, 2:3])
    ax.scatter(p[:, 1], p[:, 0], c=ipf_colors(d), s=0.6, marker="s", linewidths=0)
    for lab, v, off in (
        ("001", (0, 0, 1), (-2, -6)),
        ("101", (0, 1, 1), (1, -6)),
        ("111", (1, 1, 1), (1, 1)),
    ):
        v = np.array(v, float) / np.linalg.norm(v)
        q = v[:2] / (1 + v[2])
        ax.annotate(
            lab, (q[1], q[0]), textcoords="offset points", xytext=off, fontsize=fontsize,
            color=color,
        )
    ax.set_aspect("equal")
    ax.axis("off")
