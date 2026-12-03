"""Write acom2d_repro/expected/nialcrmo.json from the deposited 0.6.0 re-run.

    python scripts/make_expected_nialcrmo.py

Every value comes from the deposit (HF philipp-pelz/acom2d-paper, tag v1.0,
``nialcrmo/peaks`` and ``nialcrmo/reference``): the files of the 0.6.0
re-run of the paper's step scripts (the NiAl run of the authors). The script reads the JSON summaries of steps 3-6 and step 8 as they are;
only the share of positions more than 10 deg from the mean is counted from
the deposited step-6 map (``sum_misorientation.npz``), as ``compare.py`` of
the re-run does. It does not use the notebook code
(``acom2d_repro.nialcrmo``), so ``tests/test_nialcrmo.py`` can check that
code against these values.

The paper values are the printed values of section 3.6 of
``typst/paper.typ``, of Supplementary Section S7.4 and of Tables S3 and S4
of ``typst/supplement.typ``. ``-``: the paper does not print the value. For
two such counts, ``PAPER_RUN`` holds the value of the paper run (an earlier
development commit of scatterem), from the authors' re-run report.

The committed JSON is the reference. On 2026-12-02 the paper was re-pinned to
scatterem 0.6.0, and the paper values and notes of the JSON were edited by
hand; this script does not hold those edits. The step outputs that it reads
come from the authors' re-run and are available from the authors on request.

The script stops if a row differs from its paper value (or paper-run value)
and has no note, or has a note and does not differ.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from acom2d_repro import fetch

OUT = Path(__file__).resolve().parents[1] / "acom2d_repro" / "expected" / "nialcrmo.json"
P, R = "nialcrmo/peaks", "nialcrmo/reference"

EXACT = "count of the deposited peak list: deterministic"
CAL = ("half the last printed digit; the ring calibration is CPU NumPy/SciPy, and the "
       "notebook code gives the deposited q bit for bit")
HALF = ("half the last printed digit; on the same GPU type the notebook repeats the "
        "deposited 0.6.0 orientations bit for bit, and the paper run and the "
        "0.6.0 run differ by at most 3e-5 relative in these values")
PICK = "a choice on a grid: exact"
SETTING = "a setting of the run, not a result"
COUNT = ("a count of positions within 10 deg of the field mean in both maps; the same GPU "
         "type repeats it exactly; another GPU type can move a few near-tie patterns across "
         "the cut (not yet measured; tolerance 10 positions)")
# key -> (paper value as printed, input, tolerance, reason, where printed)
MAIN, S74, S3, S4 = ("section 3.6", "Supplementary Section S7.4", "Table S3", "Table S4")
SPEC = {
    "peaks/n": ("-", "peaks", 0, EXACT, "-"),
    "peaks/median": ("12", "peaks", 0, EXACT, MAIN),
    "peaks/p10": ("10", "peaks", 0, EXACT, S3),
    "peaks/p90": ("15", "peaks", 0, EXACT, S3),
    "cal/ring-max": ("within 1", "cal", 0.005, CAL, MAIN),
    "cal/ring/110": ("0.4", "cal", 0.05, CAL, S74),
    "cal/ring/211": ("1.0", "cal", 0.05, CAL, S74),
    "cal/ring/220": ("0.6", "cal", 0.05, CAL, S74),
    "cal/R0-min": ("28.7", "cal", 0.05, CAL, S3),
    "cal/R0-max": ("29.5", "cal", 0.05, CAL, S3),
    "cal/shell-check": ("-0.001", "run", 0.0005, CAL, S3),
    "acom/n-patterns": ("1,007,012", "peaks", 0, EXACT, MAIN),
    "plan/subsample": ("3,000", "setting", 0, SETTING, MAIN),
    "plan/delta": ("0.03", "run", 0, PICK, S4),
    "plan/sigma_s": ("0.02", "run", 0, PICK, S4),
    "plan/omega": ("0.25", "run", 0, PICK, S4),
    "plan/explained": ("-", "run", 0.05, HALF, "-"),
    "acom/n-zones": ("778", "run", 0, "the plan grid: exact", S4),
    "mis/gt10": ("1.3", "run", 0.05, HALF, MAIN),
    "mis/noise-z": ("0.12", "run", 0.005, HALF, MAIN),
    "mis/tilt-median": ("4", "run", 0.5, HALF, MAIN),
    "mis/omega-z-p1": ("-", "run", 0.05, HALF, "-"),
    "mis/omega-z-p50": ("-", "run", 0.05, HALF, "-"),
    "mis/omega-z-p99": ("-", "run", 0.05, HALF, "-"),
    "mis/kam-z-median": ("-", "run", 0.005, HALF, "-"),
    "t0/noise-z": ("0.19", "t0", 0.005, HALF, MAIN),
    "t0/tilt-median": ("8", "t0", 0.5, HALF, MAIN),
    "t0/kam-z-median": ("-", "t0", 0.005, HALF, "-"),
    "cmp/abs-diff-median": ("0.16", "cmp", 0.005, HALF, MAIN),
    "cmp/pearson": ("0.997", "cmp", 0.0005, HALF, MAIN),
    "cmp/offset": ("0.03", "cmp", 0.005, HALF, MAIN),
    "cmp/n-positions": ("-", "cmp", 10, COUNT, "-"),
}
# Values the paper does not print, from the paper run (an earlier development
# commit of scatterem): the authors' re-run report and section 3.6.
PAPER_RUN = {"peaks/n": "12,528,694", "cmp/n-positions": "1,002,137"}
NOTES = {  # rows whose 0.6.0 value differs from the paper value (or paper-run value)
    "cal/ring-max": (
        "The main text says the rings sit 'within 1 %' at 90 % of the positions. The largest "
        "p5-p95 error is 1.01 % ({211}), the same in the paper run and in 0.6.0; "
        "Supplementary Section S7.4 prints 1.0 %. A rounding question for the text; the "
        "decision on the wording is pending."),
    "peaks/n": (
        "Not printed. The paper-run peak list holds 12,528,694 peaks; the 0.6.0 "
        "detection finds 12,528,705 (149 of 1,007,012 patterns differ by one peak; "
        "the authors' re-run report). The notebooks use the deposited 0.6.0 list."),
    "cmp/n-positions": (
        "Not printed (a source comment in section 3.6 gives 1,002,137 for the paper run). "
        "0.6.0: 1,002,139, a result of the other peak lists (see peaks/n)."),
}


def _printed(x: float, paper: str) -> str:
    p = paper.replace(",", "").replace("within ", "")
    nd = len(p.split(".")[1]) if "." in p else 0
    s = f"{x:.{nd}f}"
    return "0" if s == "-0" else s


def _differs(v: float, paper: str) -> bool:
    if paper.startswith("within "):
        return v > float(paper.split()[1])
    return _printed(v, paper) != paper.replace(",", "")


def values_060() -> dict[str, float]:
    j = lambda p: json.loads(fetch(p).read_text())  # noqa: E731
    ps, cal = j(f"{P}/sum_peaks.json"), j(f"{P}/sum_calibration.json")
    log, ss, st = j(f"{R}/sum_acom_log.json"), j(f"{R}/sum_summary.json"), j(f"{R}/t0_summary.json")
    s8 = j(f"{R}/sum_vs_untilted.json")
    a = np.load(fetch(f"{R}/sum_misorientation.npz"))["angle"]
    a = a[np.isfinite(a)]
    ring = {k: 100 * max(abs(x) for x in r["relative_error_p5_p95"])
            for k, r in cal["check_rings"].items()}
    shell = float(log["calibration_check"].split("relative_error=")[1].split(",")[0])
    pp = log["plan_parameters"]
    v = {
        "peaks/n": ps["n_peaks"], "peaks/median": ps["peaks_per_pattern_median"],
        "peaks/p10": ps["peaks_per_pattern_p10_p90"][0],
        "peaks/p90": ps["peaks_per_pattern_p10_p90"][1],
        "cal/ring-max": max(ring.values()),
        **{f"cal/ring/{k}": x for k, x in ring.items()},
        "cal/R0-min": cal["smooth"]["R0"]["range"][0],
        "cal/R0-max": cal["smooth"]["R0"]["range"][1],
        "cal/shell-check": 100 * shell,
        "acom/n-patterns": log["n_patterns"], "plan/subsample": log["select_subsample"],
        "plan/delta": pp["delta"], "plan/sigma_s": pp["sigma_s"], "plan/omega": pp["omega"],
        "plan/explained": 100 * pp["explained"], "acom/n-zones": log["n_zones"],
        "mis/gt10": 100 * float((a > 10).mean()), "mis/noise-z": ss["omega_z_noise_deg"],
        "mis/tilt-median": ss["tilt_p1_p50_p99"][1],
        "mis/omega-z-p1": ss["omega_z_p1_p50_p99"][0],
        "mis/omega-z-p50": ss["omega_z_p1_p50_p99"][1],
        "mis/omega-z-p99": ss["omega_z_p1_p50_p99"][2],
        "mis/kam-z-median": ss["kam_z_median"],
        "t0/noise-z": st["omega_z_noise_deg"], "t0/tilt-median": st["tilt_p1_p50_p99"][1],
        "t0/kam-z-median": st["kam_z_median"],
        "cmp/abs-diff-median": s8["abs_diff_median_deg"], "cmp/pearson": s8["pearson_r"],
        "cmp/offset": abs(s8["median_offset_deg"]), "cmp/n-positions": s8["n_positions"],
    }
    return {k: float(x) for k, x in v.items()}


def main() -> None:
    v = values_060()
    differ = {k for k, (paper, *_) in SPEC.items() if paper != "-" and _differs(v[k], paper)}
    differ |= {k for k, p in PAPER_RUN.items() if _differs(v[k], p)}
    if differ != set(NOTES):
        raise SystemExit(f"rows that differ from the paper {sorted(differ)} != notes {sorted(NOTES)}")
    out = {
        "figure": "Fig. 7 (NiAl-Cr(Mo)), section 3.6, Supplementary Section S7.4, Tables S3, S4",
        "scatterem": "0.6.0",
        "value_source": "deposited 0.6.0 re-run (HF philipp-pelz/acom2d-paper v1.0, "
                        "nialcrmo/peaks/sum_peaks.json, sum_calibration.json, "
                        "nialcrmo/reference/sum_acom_log.json, sum_summary.json, "
                        "sum_misorientation.npz, t0_summary.json, sum_vs_untilted.json)",
        "paper_source": "typst/paper.typ section 3.6, typst/supplement.typ Section S7.4 and "
                        "Tables S3, S4 (paper commit ae711de; printed values; '-' = not printed)",
        "note": "a row with 'note' has a 0.6.0 value that differs from the printed paper "
                "value, or (not printed) from the paper run; the note gives the cause",
        "units": "fractions and ring errors in percent, angles in degrees, R0 in detector "
                 "pixels, plan parameters in 1/A (omega has no unit)",
        "inputs": {"run": "computed by the notebook from the peaks",
                   "peaks": "depends only on the peak lists (deposited: the raw scans are "
                            "not public)",
                   "cal": "ring calibration (step 4); the notebook re-runs it by default",
                   "t0": "the untilted scan alone; loaded unless run_untilted",
                   "cmp": "the sum map of this run against the untilted map",
                   "setting": "a setting of the run: not a check"},
        "values": {k: {"value": v[k], "paper": paper, "printed_in": where, "input": inp,
                       "tol": tol, "reason": why,
                       **({"paper_run": PAPER_RUN[k]} if k in PAPER_RUN else {}),
                       **({"note": NOTES[k]} if k in NOTES else {})}
                   for k, (paper, inp, tol, why, where) in SPEC.items()},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {OUT} ({len(SPEC)} values)")
    for k in SPEC:
        print(f"{k:22s} {v[k]:.8g}  paper {SPEC[k][0]}  {PAPER_RUN.get(k, '')}")


if __name__ == "__main__":
    main()
