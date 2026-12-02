"""Compare computed numbers with the paper values. Report, never raise."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CheckRow:
    name: str
    got: float
    want: float
    tol: float
    ok: bool


def compare(got: dict[str, float], want: dict[str, tuple[float, float]]) -> list[CheckRow]:
    """`want` maps a name to (value, absolute tolerance)."""
    rows = []
    for name, (w, tol) in want.items():
        g = got.get(name, float("nan"))
        rows.append(CheckRow(name, g, w, tol, bool(abs(g - w) <= tol)))
    return rows


def table(rows: list[CheckRow]) -> str:
    lines = ["| quantity | got | paper | tol | ok |", "|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r.name} | {r.got:.6g} | {r.want:.6g} | {r.tol:.3g} | {'yes' if r.ok else 'NO'} |")
    return "\n".join(lines)
