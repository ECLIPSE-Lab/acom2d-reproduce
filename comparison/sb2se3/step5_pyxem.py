"""Step 5: pyxem template matching on the DENSE patterns (pyxem environment).

    python step5_pyxem.py --label ef

The pyxem run of the paper's CuTd data, adapted to Sb2Se3:

* the same positions as py4DSTEM (``common.strided_positions``, stride 2,
  >= 4 detected peaks) and the same 20-atom cell (``structure.py``, Pnma,
  space group 62);
* the step-2 calibration including its ellipticity: every pattern is
  resampled (bilinear ``scipy.ndimage.affine_transform``) so that its own
  direct beam sits on the array centre and one output pixel is ``dk``
  1/A in every direction -- pyxem then gets a scalar ``dk``;
* templates with the acquisition's precession angle (diffsims
  ``precession_angle``), 1 deg reduced fundamental zone.

Everything else is pyxem's recommended practice (difference-of-Gaussians
background, gamma 0.5, 360 azimuthal bins, no direct beam in templates).
Patterns are processed in chunks to bound memory. Output
``orientations_pyxem.npz``: sel, quat (N, 4) as pyxem returns them, corr,
mirror; step 6 resolves the convention.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pyxem as pxm
from diffpy.structure import Atom, Lattice, Structure
from diffsims.generators.simulation_generator import SimulationGenerator
from orix.crystal_map import Phase
from orix.sampling import get_sample_reduced_fundamental
from scipy.ndimage import affine_transform

from common import (
    ENERGY_EV,
    PRECESSION_DEG,
    calibrated_peaks,
    load_cube,
    strided_positions,
    work_dir,
    write_json,
)
from structure import load_structure

STRIDE = 2
MIN_PEAKS = 4
EXCLUDE_R_PX = 7.0  # as step 1's direct-beam mask
CHUNK = 4096
_SYMBOL = {34: "Se", 51: "Sb"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", required=True)
    ap.add_argument("--resolution", type=float, default=1.0)
    ap.add_argument("--max-excitation-error", type=float, default=0.05)
    ap.add_argument("--gamma", type=float, default=0.5)
    ap.add_argument("--dog", type=float, nargs=2, default=(1.0, 8.0))
    ap.add_argument("--frac-keep", type=float, default=0.5)
    ap.add_argument("--n-radial", type=int, default=100)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    w = work_dir(args.label)
    pk = calibrated_peaks(args.label)
    p = np.load(w / "peaks_px.npz")
    centres = p["centres"].astype(np.float64)
    n = int(np.prod(pk["scan_shape"]))
    counts = np.bincount(pk["idx"], minlength=n)
    sel = strided_positions(pk["scan_shape"], STRIDE)
    sel = sel[counts[sel] >= MIN_PEAKS]
    if args.limit:
        sel = sel[: args.limit]
    A = pk["A"]  # q (1/A) = A @ px offset
    dk = float(np.sqrt(abs(np.linalg.det(A))))
    q_max = float(np.linalg.norm(pk["q"], axis=1).max())
    q_min = EXCLUDE_R_PX * dk

    cube = load_cube(args.label)
    flat = cube.reshape(n, *cube.shape[2:])
    h, wd = flat.shape[1:]
    mid = np.array([(h - 1) / 2, (wd - 1) / 2])
    # output pixel u (rel. to mid) is q = dk * u; input offset = A^-1 q
    M = np.linalg.inv(A) * dk

    s_ = load_structure()
    structure = Structure(
        atoms=[Atom(_SYMBOL[int(z)], xyz) for z, xyz in zip(s_["Z"], s_["frac"])],
        lattice=Lattice(*s_["cell"], 90, 90, 90))
    phase = Phase(name="Sb2Se3", space_group=62, structure=structure)
    rot = get_sample_reduced_fundamental(resolution=args.resolution,
                                         point_group=phase.point_group)
    gen_kw = {"accelerating_voltage": ENERGY_EV / 1e3}
    if PRECESSION_DEG[args.label] > 0:
        gen_kw["precession_angle"] = float(PRECESSION_DEG[args.label])
    t0 = time.time()
    sims = SimulationGenerator(**gen_kw).calculate_diffraction2d(
        phase, rotation=rot, reciprocal_radius=q_max, with_direct_beam=False,
        max_excitation_error=args.max_excitation_error)
    t_sim = time.time() - t0
    print(f"templates: {rot.size} in {t_sim:.1f} s", flush=True)

    quat = np.zeros((len(sel), 4))
    corr = np.zeros(len(sel))
    mirror = np.zeros(len(sel))
    t_load = t_polar = t_match = 0.0
    for lo in range(0, len(sel), CHUNK):
        part = sel[lo : lo + CHUNK]
        t0 = time.time()
        data = np.empty((len(part), h, wd), np.float32)
        for i, j in enumerate(part):
            offset = centres[j] - M @ mid
            data[i] = affine_transform(flat[j].astype(np.float32), M, offset=offset,
                                       order=1, mode="constant")
        t_load += time.time() - t0
        s = pxm.signals.ElectronDiffraction2D(data)
        s.calibration.scale = dk
        s.calibration.units = "k_A^-1"
        s.calibration.center = None
        s.calibration.beam_energy = ENERGY_EV / 1e3
        t0 = time.time()
        s = s.subtract_diffraction_background("difference of gaussians",
                                              min_sigma=args.dog[0], max_sigma=args.dog[1],
                                              inplace=False, show_progressbar=False)
        s.data = np.clip(s.data, 0, None)
        polar = s.get_azimuthal_integral2d(npt=args.n_radial, npt_azim=360,
                                           radial_range=(q_min, q_max), inplace=False,
                                           mean=True, show_progressbar=False)
        polar = polar**args.gamma
        t_polar += time.time() - t0
        t0 = time.time()
        om = polar.get_orientation(sims, frac_keep=args.frac_keep, n_best=1,
                                   show_progressbar=False)
        t_match += time.time() - t0
        ori = om.to_single_phase_orientations(show_progressbar=False)
        k = slice(lo, lo + len(part))
        quat[k] = np.asarray(ori.data).reshape(len(part), -1, 4)[:, 0]
        corr[k] = np.asarray(om.data)[..., 0, 1].reshape(len(part))
        mirror[k] = np.asarray(om.data)[..., 0, 3].reshape(len(part))
        print(f"  {lo + len(part)}/{len(sel)}", flush=True)

    tag = f"_limit{args.limit}" if args.limit else ""
    np.savez(w / f"orientations_pyxem{tag}.npz", sel=sel, quat=quat, corr=corr, mirror=mirror)
    write_json(w / f"pyxem{tag}_log.json", {
        "pyxem": pxm.__version__, "n_patterns": len(sel), "stride": STRIDE,
        "n_templates": int(rot.size), "dk": dk, "affine_A": A,
        "precession_angle": gen_kw.get("precession_angle", 0.0),
        "radial_range": (q_min, q_max), **vars(args), "load_seconds": t_load,
        "polar_seconds": t_polar, "simulate_seconds": t_sim, "match_seconds": t_match,
        "patterns_per_s_match": len(sel) / t_match})
    print(f"pyxem: {len(sel)} patterns, {rot.size} templates, match {t_match:.1f} s")


if __name__ == "__main__":
    main()
