"""Step 4: py4DSTEM ACOM on the SAME calibrated peak list (py4DSTEM environment).

    python step4_py4dstem.py --label ef --mode wu|native|matched [--cuda]

py4DSTEM gets the step-1 peaks with the step-2 affine calibration, pattern by
pattern, and the same 20-atom cell (``structure.py``), so differences from
step 3 come from the matching stage. It runs on every ``STRIDE``-th position
in both scan directions (``common.strided_positions``), identical for both
scans, because at a few patterns per second the full 10^5 would take hours.
``--part i --nparts N`` runs the i-th interleaved share (for array jobs on
a cluster); ``step4b_merge.py`` joins the shares.

Modes:
- ``wu``: Mingjian Wu's notebook settings (1.5 deg zone step,
  sigma_excitation_error 0.05, k_max 2.0; other plan settings default);
- ``native``: py4DSTEM's defaults (2 deg zones and in-plane, kernel 0.08,
  sigma 0.02, power 0.25);
- ``matched``: scatterem's selected delta / sigma_s / omega on a 1 deg grid.

Peak axes: py4DSTEM's ``qx`` is the first (row) detector axis. The raw
``orientation.matrix`` is kept; step 6 resolves the convention.
Writes ``orientations_py4dstem_<mode>[_cuda].npz`` and a log JSON.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import py4DSTEM
from emdfile import PointList

from common import ENERGY_EV, calibrated_peaks, read_json, strided_positions, work_dir, write_json
from structure import load_structure

STRIDE = 2  # every 2nd position in both directions (30 nm): 25,600 patterns
MIN_PEAKS = 4
NUM_MATCHES = 3


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", required=True)
    ap.add_argument("--mode", choices=("wu", "native", "matched"), required=True)
    ap.add_argument("--cuda", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="first N patterns only (timing)")
    ap.add_argument("--dk-override", type=float, default=None,
                    help="rescale the calibrated peaks to this isotropic dk (1/A per px), "
                         "e.g. the original analysis' 0.0166, to show its effect")
    ap.add_argument("--part", type=int, default=0, help="this job's share (0-based)")
    ap.add_argument("--nparts", type=int, default=1, help="number of shares (step4b merges)")
    args = ap.parse_args()
    w = work_dir(args.label)
    pk = calibrated_peaks(args.label)
    if args.dk_override is not None:
        px = np.load(work_dir(args.label) / "peaks_px.npz")["offset_px"].astype(np.float64)
        pk["q"] = (px * args.dk_override).astype(np.float32)
    n = int(np.prod(pk["scan_shape"]))
    counts = np.bincount(pk["idx"], minlength=n)
    sel = strided_positions(pk["scan_shape"], STRIDE)
    sel = sel[counts[sel] >= MIN_PEAKS]
    if args.limit:
        sel = sel[: args.limit]
    sel = sel[args.part :: args.nparts]  # interleaved shares balance the scan
    if args.mode == "wu":
        k_max = 2.0
        plan_kw = dict(angle_step_zone_axis=1.5, sigma_excitation_error=0.05)
    elif args.mode == "native":
        k_max = float(np.linalg.norm(pk["q"], axis=1).max()) + 0.1
        plan_kw = dict(angle_step_zone_axis=2.0, angle_step_in_plane=2.0,
                       corr_kernel_size=0.08, sigma_excitation_error=0.02,
                       power_intensity=0.25, power_intensity_experiment=0.25)
    else:
        k_max = float(np.linalg.norm(pk["q"], axis=1).max()) + 0.1
        pp = read_json(w / "scatterem_log.json")["plan_parameters"]
        plan_kw = dict(angle_step_zone_axis=1.0, angle_step_in_plane=1.0,
                       corr_kernel_size=pp["delta"], sigma_excitation_error=pp["sigma_s"],
                       power_intensity=pp["omega"], power_intensity_experiment=pp["omega"])

    s = load_structure()
    crystal = py4DSTEM.process.diffraction.Crystal(s["frac"], s["Z"], s["cell"])
    crystal.calculate_structure_factors(k_max)
    t0 = time.time()
    crystal.orientation_plan(zone_axis_range="auto", accel_voltage=ENERGY_EV,
                             CUDA=args.cuda, progress_bar=False, **plan_kw)
    t_plan = time.time() - t0
    print(f"plan: {crystal.orientation_vecs.shape[0]} zones in {t_plan:.1f} s", flush=True)

    order = np.argsort(pk["idx"], kind="stable")
    idx_sorted = pk["idx"][order]
    lo = np.searchsorted(idx_sorted, sel, "left")
    hi = np.searchsorted(idx_sorted, sel, "right")
    dtype = [("qx", np.float64), ("qy", np.float64), ("intensity", np.float64)]
    mats = np.zeros((len(sel), NUM_MATCHES, 3, 3))
    corr = np.zeros((len(sel), NUM_MATCHES))
    t0 = time.time()
    for i, (a, b) in enumerate(zip(lo, hi)):
        rows = order[a:b]
        data = np.zeros(len(rows), dtype=dtype)
        data["qx"] = pk["q"][rows, 0]
        data["qy"] = pk["q"][rows, 1]
        data["intensity"] = pk["intensity"][rows]
        ori = crystal.match_single_pattern(PointList(data), num_matches_return=NUM_MATCHES,
                                           verbose=False, plot_corr=False)
        m = np.asarray(ori.matrix)
        m = m if m.ndim == 3 else m[None]
        mats[i, : len(m)] = m[:NUM_MATCHES]
        c = np.atleast_1d(np.asarray(ori.corr))[:NUM_MATCHES]
        corr[i, : len(c)] = c
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(sel)} ({(i + 1) / (time.time() - t0):.1f} patterns/s)",
                  flush=True)
    t_match = time.time() - t0
    tag = (f"{args.mode}" + ("_cuda" if args.cuda else "")
           + (f"_dk{args.dk_override:g}".replace(".", "p") if args.dk_override else "")
           + (f"_limit{args.limit}" if args.limit else "")
           + (f"_part{args.part}of{args.nparts}" if args.nparts > 1 else ""))
    np.savez(w / f"orientations_py4dstem_{tag}.npz", sel=sel, matrix=mats, corr=corr)
    write_json(w / f"py4dstem_{tag}_log.json", {
        "py4DSTEM": py4DSTEM.__version__, "mode": args.mode, "n_patterns": len(sel),
        "stride": STRIDE, "part": args.part, "nparts": args.nparts, "n_zones": int(crystal.orientation_vecs.shape[0]),
        "plan_seconds": t_plan, "match_seconds": t_match,
        "patterns_per_s": len(sel) / t_match, "k_max": k_max, "cuda": args.cuda,
        "dk_override": args.dk_override, **plan_kw})
    print(f"py4DSTEM {tag}: {len(sel)} patterns in {t_match:.0f} s "
          f"({len(sel) / t_match:.1f} patterns/s)")


if __name__ == "__main__":
    main()
