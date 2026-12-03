"""Write acom2d_repro/expected/au_sem.json from the scatterem 0.6.0 re-run.

    python scripts/make_expected_au_sem.py WORK_ROOT

The values come at full precision from the step outputs of the 0.6.0 re-run
of the paper's step scripts (the Au run of the authors):
``WORK_ROOT/figures/1358/{explained_summary,explained_summary_pp,
harm_numbers,paper_numbers}.json`` and ``WORK_ROOT/figures/1358/split_eval.json``
(WORK_ROOT is the work folder of that run). These summary files
are not in the deposit. The calibration, the plan search and the peak
summary come from the deposit (HF tag v1.0, same bytes as the work root).
Beam directions after the joint refinement are computed here from the
deposited 0.6.0 orientations (``fig_au_gemini.py --pp`` did not run on 0.6.0).

The paper values are the printed values of section 3.5 of
``typst/paper.typ`` and of Table S5 of ``typst/supplement.typ``. ``-``: the
paper does not print the value (record only).

The committed JSON is the reference. On 2026-12-02 the paper was re-pinned to
scatterem 0.6.0, and the paper values and notes of the JSON were edited by
hand; this script does not hold those edits. The step outputs that it reads
come from the authors' re-run and are available from the authors on request.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


from acom2d_repro import au_sem, fetch

OUT = Path(__file__).resolve().parents[1] / "acom2d_repro" / "expected" / "au_sem.json"
if len(sys.argv) != 2:
    raise SystemExit("usage: python scripts/make_expected_au_sem.py WORK_ROOT")
WORK = Path(sys.argv[1])

EXACT = "counts on the deposited peaks: deterministic"
HALF = ("half the last printed digit; the 0.6.0 GPU re-run repeated every value of the "
        "earlier run to the printed digits")
PICK = "a choice on a grid: exact"
DK = "half the last printed digit of dk"
# key -> (figure, paper value as printed, input, tolerance, reason)
SPEC = {
    "peaks/frac-ge4": ("fig5", "87", "peaks", 0, EXACT),
    "acom/n-patterns": ("fig5", "124,745", "peaks", 0, EXACT),
    "cal/dk": ("fig5", "0.003876", "run", 5e-7, DK),
    "cal/max-ring-residual": ("fig5", "within 0.5", "run", 0.005, HALF),
    "plan/delta": ("fig5", "0.05", "run", 0, PICK),
    "plan/sigma_s": ("fig5", "0.12", "run", 0, PICK),
    "plan/omega": ("fig5", "0.75", "run", 0, PICK),
    "plan/explained": ("fig5", "93.9", "run", 0.05, HALF),
    "plan/explained-default": ("fig5", "89.8", "run", 0.05, HALF),
    "expl/coarse/median": ("fig5", "55", "run", 0.5, HALF),
    "expl/coarse/mean": ("fig5", "-", "run", 0.05, HALF),
    "expl/coarse/ge-half": ("fig5", "65", "run", 0.5, HALF),
    "expl/refined/median": ("fig5", "50", "run", 0.5, HALF),
    "expl/refined/mean": ("fig5", "-", "run", 0.05, HALF),
    "expl/refined/ge-half": ("fig5", "64", "run", 0.5, HALF),
    "expl/joint/median": ("fig5", "50", "joint", 0.5, HALF),
    "expl/joint/mean": ("fig5", "-", "joint", 0.05, HALF),
    "expl/joint/ge-half": ("fig5", "61", "joint", 0.5, HALF),
    "expl/random/mean": ("fig5", "2.4", "run", 0.05, HALF),
    "expl/random/ge-half": ("fig5", "0.7", "run", 0.05, HALF),
    "expl/coarse-k2/median": ("fig5", "83", "run", 0.5, HALF),
    "expl/coarse-k2/ge-half": ("fig5", "97", "run", 0.5, HALF),
    "expl/random-k2/mean": ("fig5", "4.9", "run", 0.05, HALF),
    "expl/random-k2/ge-half": ("fig5", "1.7", "run", 0.05, HALF),
    **{f"beam/{m}/{z}": ("fig5", p, {"joint": "joint", "random": "fixed"}.get(m, "run"), 0.05,
                         HALF)
       for m, vals in (("coarse", ("3.8", "6.9", "6.2")), ("random", ("4.5", "9.2", "6.1")),
                       ("map", ("4.2", "10.8", "8.0")), ("refined", ("3.3", "6.5", "6.2")),
                       ("joint", ("4.2", "7.2", "6.1")))
       for z, p in zip(("001", "101", "111"), vals)},
    "split/n-eval-test": ("fig6", "65,252", "peaks", 0, EXACT),
    "split/raw-unindexed": ("fig6", "20", "peaks", 0.5, EXACT),
    "split/nlstem-coverage": ("fig6", "-", "peaks", 0.5, EXACT),
    "split/held-out/harm": ("fig6", "3.70", "run", 0.005, HALF),
    "split/held-out/raw": ("fig6", "3.48", "run", 0.005, HALF),
    "split/held-out/nlstem": ("fig6", "3.55", "run", 0.005, HALF),
    "split/held-out/mrf": ("fig6", "3.50", "run", 0.005, HALF),
    "split/held-out/random": ("fig6", "0.17", "run", 0.005, HALF),
    "split/random-frac": ("fig6", "-", "run", 0.0005, HALF),
    "split/ge-half/raw": ("fig6", "57", "run", 0.5, HALF),
    "split/ge-half/harm": ("fig6", "61", "run", 0.5, HALF),
    "split/all/harm": ("fig6", "3.42", "run", 0.005, HALF),
    "split/all/raw": ("fig6", "2.77", "run", 0.005, HALF),
    "split/choice/harm-h": ("fig6", "-", "run", 0, PICK),
    "split/choice/harm-low": ("fig6", "-", "run", 0, PICK),
    "split/choice/mrf-beta": ("fig6", "-", "run", 0, PICK),
    "split/choice/nlstem-low": ("fig6", "-", "run", 0, PICK),
}
NOTES: dict[str, str] = {}  # rows whose 0.6.0 value differs from the printed paper value


def _printed(x: float, paper: str) -> str:
    p = paper.replace(",", "").replace("within ", "")
    nd = len(p.split(".")[1]) if "." in p else 0
    return f"{x:.{nd}f}"


def values_060() -> dict[str, float]:
    f = WORK / "figures" / "1358"
    j = lambda p: json.loads(Path(p).read_text())  # noqa: E731
    ex, exp = j(f / "explained_summary.json"), j(f / "explained_summary_pp.json")
    hn, pn, se = j(f / "harm_numbers.json"), j(f / "paper_numbers.json"), j(f / "split_eval.json")
    cal = json.loads(fetch(au_sem.FILES["calibration"]).read_text())
    log = json.loads(fetch(au_sem.FILES["log"]).read_text())
    ps = json.loads(fetch(au_sem.FILES["peaks_summary"]).read_text())
    pp = log["plan_parameters"]
    d, s, o = pp["delta"], *au_sem.DEFAULT_SO
    v = {
        "peaks/frac-ge4": 100 * ps["frac_ge4"], "acom/n-patterns": ex["n_patterns"],
        "cal/dk": cal["dk"], "cal/max-ring-residual": 100 * max(abs(r) for r in cal["residuals"]),
        "plan/delta": pp["delta"], "plan/sigma_s": pp["sigma_s"], "plan/omega": pp["omega"],
        "plan/explained": 100 * pp["explained"],
        "plan/explained-default": 100 * log["plan_scores"][str((d, s, o))],
        "expl/coarse/median": 100 * ex["coarse_median"], "expl/coarse/mean": 100 * ex["coarse_mean"],
        "expl/coarse/ge-half": 100 * ex["frac_patterns_coarse_ge_0p5"],
        "expl/refined/median": 100 * ex["refined_median"],
        "expl/refined/mean": 100 * ex["refined_mean"],
        "expl/refined/ge-half": 100 * ex["frac_patterns_refined_ge_0p5"],
        "expl/joint/median": 100 * exp["refined_median"], "expl/joint/mean": 100 * exp["refined_mean"],
        "expl/joint/ge-half": 100 * exp["frac_patterns_refined_ge_0p5"],
        "expl/random/mean": 100 * ex["random_mean"],
        "expl/random/ge-half": 100 * ex["frac_patterns_random_ge_0p5"],
        "expl/coarse-k2/median": 100 * ex["coarse_k2_median"],
        "expl/coarse-k2/ge-half": 100 * ex["frac_patterns_coarse_k2_ge_0p5"],
        "expl/random-k2/mean": 100 * ex["random_k2_mean"],
        "expl/random-k2/ge-half": 100 * ex["frac_patterns_random_k2_ge_0p5"],
    }
    for z in ("001", "101", "111"):
        v[f"beam/coarse/{z}"] = 100 * pn[f"near_{z}_10deg"]
        v[f"beam/random/{z}"] = 100 * pn[f"random_near_{z}_10deg"]
        v[f"beam/map/{z}"] = 100 * pn[f"map_near_{z}_10deg"]
        v[f"beam/refined/{z}"] = 100 * pn[f"refined_near_{z}_10deg"]
    joint = au_sem.beam_stats(au_sem.load_reference_joint()["quat"])
    for z in ("001", "101", "111"):
        v[f"beam/joint/{z}"] = 100 * joint[z]
    harm = next(k for k in hn if k.startswith("harm["))
    nl = next(k for k in hn if k.startswith("nlstem["))
    mrf = next(k for k in hn if k.startswith("mrf["))
    v.update({
        "split/n-eval-test": hn["n_eval_test"],
        "split/raw-unindexed": 100 * (1 - hn["raw"]["coverage"]),
        "split/nlstem-coverage": 100 * hn[nl]["coverage"],
        "split/held-out/harm": hn[harm]["raw_peaks"], "split/held-out/raw": hn["raw"]["raw_peaks"],
        "split/held-out/nlstem": hn[nl]["raw_peaks"], "split/held-out/mrf": hn[mrf]["raw_peaks"],
        "split/held-out/random": se["results"]["random"]["test_raw_positions"][
            "explained_peaks_mean"],
        "split/random-frac": hn["random_raw_frac_mean"],
        "split/ge-half/raw": 100 * hn["raw"]["raw_ge_half"],
        "split/ge-half/harm": 100 * hn[harm]["raw_ge_half"],
        "split/all/harm": hn[harm]["all_peaks"], "split/all/raw": hn["raw"]["all_peaks"],
        "split/choice/harm-h": se["harm_best"][1],
        "split/choice/harm-low": float(se["harm_best"][0] == "low"),
        "split/choice/mrf-beta": se["mrf_raw_best_beta"],
        "split/choice/nlstem-low": float(se["nlstem_best"] == "low"),
    })
    return {k: float(x) for k, x in v.items()}


def main() -> None:
    v = values_060()
    differ = {k for k, (_, paper, *_) in SPEC.items()
              if paper != "-" and _printed(v[k], paper) != paper.replace(",", "").replace(
                  "within ", "")
              and not (paper.startswith("within") and v[k] <= float(paper.split()[1]))}
    if differ != set(NOTES):
        raise SystemExit(f"rows that differ from the paper {sorted(differ)} != notes {sorted(NOTES)}")
    out = {
        "figure": "Figs. 5 and 6 (Au in the SEM), section 3.5 and Table S5",
        "scatterem": "0.6.0",
        "value_source": "0.6.0 re-run of the paper's step scripts by the authors; "
                        "calibration, plan search and peak summary from the deposit "
                        "(HF philipp-pelz/acom2d-paper v1.0, au_sem/peaks, au_sem/reference)",
        "paper_source": "typst/paper.typ section 3.5 and typst/supplement.typ Table S5 "
                        "(printed values; '-' = not printed)",
        "note": "a row with 'note' has a 0.6.0 value that differs from the printed paper "
                "value; the note gives the cause. No Au row differs.",
        "units": "fractions in percent (split/random-frac: a fraction), dk in 1/A per px, "
                 "held-out peaks per pattern",
        "inputs": {"run": "computed by the notebook",
                   "peaks": "depends only on the peak lists (deposited in the default path)",
                   "joint": "joint refinement (step 3b); loaded unless re-run",
                   "fixed": "fixed random draws (seed 0), no data: not a check"},
        "values": {k: {"value": v[k], "figure": fig, "paper": paper, "input": inp, "tol": tol,
                       "reason": why, **({"note": NOTES[k]} if k in NOTES else {})}
                   for k, (fig, paper, inp, tol, why) in SPEC.items()},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {OUT} ({len(SPEC)} values)")
    for k in SPEC:
        print(f"{k:28s} {v[k]:.6g}  paper {SPEC[k][1]}")


if __name__ == "__main__":
    main()
