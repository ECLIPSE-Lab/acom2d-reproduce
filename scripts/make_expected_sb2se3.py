"""Write acom2d_repro/expected/sb2se3.json from the deposited 0.6.0 results.

    python scripts/make_expected_sb2se3.py

The values come at full precision from the deposited JSON files of the
scatterem 0.6.0 re-run (sb2se3/reference/crop_stats.json, bending.json and
sb2se3/peaks/ef_calibration.json, HF tag v1.0). The paper values are the
printed values of typst/generated/sb2se3.typ.

The committed JSON is the reference. On 2026-12-02 the paper was re-pinned to
scatterem 0.6.0, and the paper values and notes of the JSON were edited by
hand; this script does not hold those edits. The step outputs that it reads
come from the authors' re-run and are available from the authors on request.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from acom2d_repro import fetch

OUT = Path(__file__).resolve().parents[1] / "acom2d_repro" / "expected" / "sb2se3.json"
Z = "scatterem_coarse_z0p25"

# key -> (paper value as printed, input, tolerance, reason)
HALF = "half the last printed digit: GPU float order in the matching moves a few matches"
CAL = "half the last printed digit: GPU float order in the step-2 matches (bit-identical here)"
EXACT = "same peaks, same orientations: deterministic"
BEND = ("grain segmentation of the own 0.25 deg map: a few changed matches can merge or "
        "split one grain")
SPEC = {
    "crop/n-positions": ("10,000", "run", 0, EXACT),
    "peaks-median/ef": ("47", "run", 0, EXACT),
    "dk/ef": ("0.016982", "run", 5e-7, CAL),
    "ell/ef": ("0.66", "run", 0.005, CAL),
    "dk-rel-unc/ef": ("0.003", "run", 0.0005, CAL),
    "shells-n/grid-0.01": ("131", "run", 0, EXACT),
    f"crop/expl/{Z}/ef": ("66.3", "run", 0.05, HALF),
    f"crop/expl/{Z}/noef": ("61.8", "run", 0.05, HALF),
    "crop/expl/py4dstem_matched/ef": ("59.2", "other", 1e-6, EXACT),
    "crop/expl/pyxem/ef": ("28.6", "other", 1e-6, EXACT),
    f"crop/rep-1deg/{Z}": ("95", "run", 0.5, HALF),
    f"crop/rep-median/{Z}": ("0.06", "run", 0.005, HALF),
    "crop/rep-1deg/py4dstem_matched": ("75", "other", 1e-6, EXACT),
    "crop/rep-median/py4dstem_matched": ("0.06", "other", 1e-6, EXACT),
    "crop/rep-1deg/pyxem": ("52", "other", 1e-6, EXACT),
    f"crop/prec/{Z}/in_plane/median": ("0.03", "run", 0.005, HALF),
    f"crop/prec/{Z}/in_plane/p75": ("0.05", "run", 0.005, HALF),
    f"crop/prec/{Z}/tilt/p75": ("0.35", "run", 0.005, HALF),
    "crop/rep-median/scatterem_refined": ("0.10", "refined", 0.005, HALF),
    "crop/rep-median/scatterem_pp": ("1.33", "joint", 0.005, HALF),
    "crop/expl/scatterem_pp/ef": ("56.4", "joint", 0.05, HALF),
    "beam-near-a-grains": ("42", "run", 1, BEND),
    "bend-grains-total": ("44", "run", 1, BEND),
    "bend-n-grains": ("44", "run", 1, BEND),
    "bend-frac-in-grains": ("77", "run", 0.5, HALF),
    "bend-grod-median": ("2.1", "run", 0.05, HALF),
    "bend-grod-p90": ("5.9", "run", 0.05, HALF),
    "bend-conc": ("0.74", "run", 0.005, HALF),
    "bend-conc-random": ("0.34", "run", 0.005, HALF),
    "bend-elev": ("2.2", "run", 0.05, HALF),
    "bend-axis-c-grains": ("32", "run", 1, BEND),
    "bend-axis-b-grains": ("12", "run", 1, BEND),
    "bend-axis-agree-10": ("93", "run", 0.5, HALF),
    "bend-pairs": ("43", "run", 1, BEND),
    "bend-axis-agree-median": ("1.4", "run", 0.05, HALF),
}

# Rows whose 0.6.0 value, printed as in the paper, differs from the paper.
# Causes from the authors' re-run report.
_STALE = ("The paper's crop_stats.json (step 24, 2026-11-30) read the joint-refinement "
          "result of an older run (lr 5e-3, 200 steps), not the paper run "
          "that the whole-scan numbers use.")
NOTES = {
    "crop/rep-median/scatterem_pp": _STALE + " On the paper run's own result, step 24 "
    "gives 0.87 deg; 0.6.0 gives 0.88 deg (last digit, GPU summation order of the joint "
    "refinement). The claim keeps its direction (refined: 0.10 deg).",
    "crop/expl/scatterem_pp/ef": _STALE + " On the paper run's own result, step 24 "
    "gives 57.5 %, the same as 0.6.0. The claim keeps its direction (refined: 66.5 %).",
}


def _printed(x: float, paper: str) -> str:
    """``x`` with as many decimals as the printed paper value."""
    p = paper.replace(",", "")
    nd = len(p.split(".")[1]) if "." in p else 0
    return f"{x:.{nd}f}"


def values_060() -> dict[str, float]:
    cr = json.loads(fetch("sb2se3/reference/crop_stats.json").read_text())
    b = json.loads(fetch("sb2se3/reference/bending.json").read_text())
    cal = json.loads(fetch("sb2se3/peaks/ef_calibration.json").read_text())
    ps = json.loads(fetch("sb2se3/peaks/ef_peaks_summary.json").read_text())
    m = cr["methods"]
    v = {"crop/n-positions": cr["n_positions"]["both"],
         "peaks-median/ef": ps["median_peaks_indexable"],
         "dk/ef": cal["dk"], "ell/ef": 100 * cal["ellipticity"],
         "dk-rel-unc/ef": 100 * cal["dk_relative_uncertainty"],
         "shells-n/grid-0.01": json.loads(
             fetch("sb2se3/reference/ef_scatterem_z0p25_log.json").read_text())["n_shells"]}
    for name in (Z, "py4dstem_matched", "pyxem", "scatterem_pp"):
        v[f"crop/expl/{name}/ef"] = 100 * m[name]["explained_mean"]["ef"]
    v[f"crop/expl/{Z}/noef"] = 100 * m[Z]["explained_mean"]["noef"]
    for name in (Z, "py4dstem_matched", "pyxem"):
        v[f"crop/rep-1deg/{name}"] = 100 * m[name]["repeat"]["frac_within_1deg"]
    for name in (Z, "py4dstem_matched", "scatterem_refined", "scatterem_pp"):
        v[f"crop/rep-median/{name}"] = m[name]["repeat"]["median_deg"]
    p = m[Z]["precision"]
    v[f"crop/prec/{Z}/in_plane/median"] = p["in_plane"]["median_deg"]
    v[f"crop/prec/{Z}/in_plane/p75"] = p["in_plane"]["p75_deg"]
    v[f"crop/prec/{Z}/tilt/p75"] = p["tilt"]["p75_deg"]
    v["bend-n-grains"] = b["n_grains_ef"]
    v["bend-frac-in-grains"] = 100 * b["frac_scan_in_grains_ef"]
    v["bend-grod-median"] = b["grod_median_deg_ef"]
    v["bend-grod-p90"] = b["grod_p90_deg_ef"]
    v["bend-conc"] = b["axis_concentration_median_sample_ef"]
    v["bend-conc-random"] = b["random_control_concentration_ef"]
    v["bend-elev"] = b["axis_elevation_median_deg_ef"]
    v["bend-pairs"] = b["matched_grain_pairs"]
    v["bend-axis-agree-median"] = b["ef_noef_dominant_axis_angle_median_deg"]
    v["bend-axis-agree-10"] = 100 * b["ef_noef_dominant_axis_within_10deg"]
    gs = [g for g in b["grains_ef"] if "axis_crystal" in g]
    ax = np.abs(np.array([g["axis_crystal"] for g in gs]))
    beam = np.abs(np.array([g["beam_crystal"] for g in gs]))
    near = ax.argmax(1)
    v["bend-axis-c-grains"] = int((near == 2).sum())
    v["bend-axis-b-grains"] = int((near == 1).sum())
    v["beam-near-a-grains"] = int((beam.argmax(1) == 0).sum())
    v["bend-grains-total"] = len(gs)
    return {k: float(x) for k, x in v.items()}


def main() -> None:
    v = values_060()
    differ = {k for k, (paper, *_) in SPEC.items()
              if _printed(v[k], paper) != paper.replace(",", "")}
    if differ != set(NOTES):
        raise SystemExit(f"rows that differ from the paper {sorted(differ)} != notes {sorted(NOTES)}")
    out = {
        "figure": "Fig. 4 (Sb2Se3), section 3.4 and abstract",
        "scatterem": "0.6.0",
        "value_source": "deposited 0.6.0 re-run (HF philipp-pelz/acom2d-paper v1.0, "
                        "sb2se3/reference/crop_stats.json, bending.json, "
                        "sb2se3/peaks/ef_calibration.json, ef_peaks_summary.json)",
        "paper_source": "typst/generated/sb2se3.typ of the paper (printed values)",
        "note": "a row with 'note' has a 0.6.0 value that differs from the printed paper "
                "value; the note gives the cause",
        "units": "fractions in percent, angles in degrees, dk in 1/A per px",
        "inputs": {"run": "computed by the notebook from the peaks",
                   "other": "py4DSTEM / pyxem orientations loaded, scored by the notebook",
                   "refined": "Eq. (7) refinement (1 deg path); loaded unless re-run",
                   "joint": "joint refinement (Eq. (8)); loaded unless re-run"},
        "values": {k: {"value": v[k], "paper": paper, "input": inp, "tol": tol, "reason": why,
                       **({"note": NOTES[k]} if k in NOTES else {})}
                   for k, (paper, inp, tol, why) in SPEC.items()},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {OUT} ({len(SPEC)} values)")


if __name__ == "__main__":
    main()
