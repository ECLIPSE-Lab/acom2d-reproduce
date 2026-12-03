"""Fig. 7 of the paper: a crept NiAl-Cr(Mo) composite, MAPED scan (section 3.6).

This module holds the NiAl-Cr(Mo) pipeline of the paper in a few functions.
It uses only scatterem 0.6.0, NumPy, SciPy and huggingface_hub. The step
scripts of the paper are not public; they are available from the authors on
request. The functions follow these scripts:

- ``step4_calibrate.py``: :func:`calibrate` (position-dependent ring
  calibration)
- ``step5_acom.py``: :func:`load`, :func:`run_acom`
- ``step6_misorientation.py``: :func:`misorientation`
- ``step8_sum_vs_untilted.py``: :func:`sum_vs_untilted`
- ``step7_figdata.py`` and ``fig_nialcrmo.py``: :func:`pattern_rings`,
  :func:`figure`

All parameters are module constants with the values of the paper run. The
run script of the paper sets the step settings by environment variables
(``MAPED_*``); the constants below hold the same values.

The raw detector files are not public. Every run starts from the deposited
peak lists of step 3 (the five-tilt sum, or the untilted scan alone with the
same crop). Steps 0-3 (beam centres, descan, registration, detection on the
summed patterns) are not in this module. The averaged raw pattern of
panel B comes from the deposit (``reference/sum_figdata.npz``).
"""

from __future__ import annotations

import json
import time

import numpy as np
import torch

from .data import fetch

# ----------------------------------------------------------------- constants
SCAN_SHAPE = (1024, 1024)
SCAN_STEP_NM = 6.012387920861784  # master.h5 metadata_json, scan_step_nm
ENERGY_EV = 200e3
A_NIAL = 2.887  # B2 NiAl; bcc Cr(Mo) is modelled with the same a
G110 = np.sqrt(2) / A_NIAL  # 1/A
POINT_GROUP = "m-3m"
REF_SCAN = 763  # MAPED_REF_SCAN: the untilted scan (t0)
# Settings of the step-3 detection of the deposited peaks (run.sh:
# MAPED_EXCLUDE_R=10, MAPED_R_MAX=82, MAPED_DISK_R_PX=4.6). The notebooks do
# not detect: the raw scans are not public. Recorded here for reference.
DETECT_SETTINGS = {"exclude_r_px": 10.0, "r_max_px": 82.0, "disk_r_px": 4.6,
                   "bg_sigma_px": 6.0, "threshold_sigma": 6.0}

# Calibration (step 4)
BLK = 16  # scan positions per block side
COARSE = 64  # coarse blocks for the ring window and the check
SPLINE_KNOTS = 8
CAL_SHELLS = np.sqrt(np.array([4.0, 6, 8, 10]) / 2)  # {200} {211} {220} {310} in |g_110|
CHECK_RINGS = {"110": G110, "211": np.sqrt(6) / A_NIAL, "220": np.sqrt(8) / A_NIAL}

# Matching (step 5)
MIN_PEAKS = 4
ZONE_STEP = 1.0
NUM_MATCHES = 2
SELECT_SUBSAMPLE = 3000
SELECT_SEED = 0
SELECT_ZONE_STEP = 2.0
# The plan parameters that step 5's search selects on the sum (the CPU
# subset holds them fixed; Table S4).
PLAN_PARAMS = {"delta": 0.03, "sigma_s": 0.02, "omega": 0.25}

# Misorientation (step 6)
KAM_MAX = 5.0  # deg

# Figure (step 7 and fig_nialcrmo.py). run.sh: MAPED_PATTERN_AVG=5,
# MAPED_PATTERN_RC=888,547 (the pattern of panel B).
PATTERN_AVG = 5
PATTERN_RC = (888, 547)
RINGS = {"110": 1.0, "211": np.sqrt(3.0), "220": 2.0}
WZ_LIM = 8.0  # deg, colour range of panel D
IPF_MASK_DEG = 10.0  # panel C: grey above (the histogram has a gap at 9-13 deg)
MASK_GREY = 0.6

# The CPU subset: a band of scan rows (inside the crop rows 9-1012).
CPU_ROWS = (483, 495)  # 12 rows around the profile row of step 7 (scan row 489)

RAW_NOT_PUBLIC = "NiAl-Cr(Mo) raw scans are not public; use start_from='peaks'"

# Deposited files (paths relative to the repository root)
FILES = {}
for _w in ("sum", "t0"):
    FILES.update({
        f"{_w}_peaks": f"nialcrmo/peaks/{_w}_peaks.npz",  # step 3 (idx, offset_px, intensity)
        f"{_w}_peaks_json": f"nialcrmo/peaks/{_w}_peaks.json",  # step 3 summary, crop
        f"{_w}_q": f"nialcrmo/peaks/{_w}_q.npz",  # step 4 (q per peak, R0, a, b, kappa)
        f"{_w}_calibration": f"nialcrmo/peaks/{_w}_calibration.json",
        f"{_w}_orientations": f"nialcrmo/reference/{_w}_orientations.npz",  # step 5
        f"{_w}_acom_log": f"nialcrmo/reference/{_w}_acom_log.json",
        f"{_w}_misorientation": f"nialcrmo/reference/{_w}_misorientation.npz",  # step 6
        f"{_w}_summary": f"nialcrmo/reference/{_w}_summary.json",
        f"{_w}_figdata": f"nialcrmo/reference/{_w}_figdata.npz",  # step 7
        f"{_w}_figdata_json": f"nialcrmo/reference/{_w}_figdata.json",
    })
FILES["sum_vs_untilted"] = "nialcrmo/reference/sum_vs_untilted.json"  # step 8

# Files of the default path (the sum; the untilted map only for the
# comparison rows) and of the untilted run (switch run_untilted).
DEFAULT_FILES = ("sum_peaks", "sum_peaks_json", "sum_q", "sum_calibration", "sum_acom_log",
                 "sum_orientations", "sum_summary", "sum_figdata", "sum_figdata_json",
                 "t0_misorientation", "t0_summary", "sum_vs_untilted")
UNTILTED_FILES = ("t0_peaks", "t0_peaks_json", "t0_q", "t0_calibration", "t0_acom_log")


# ----------------------------------------------------------------- helpers
def check_start(start_from: str) -> str:
    """Stop before any download if the run asks for the raw scans."""
    if start_from == "raw":
        raise ValueError(RAW_NOT_PUBLIC)
    if start_from != "peaks":
        raise ValueError(f"start_from must be 'peaks' (got {start_from!r})")
    return start_from


def wavelength(ev: float = ENERGY_EV) -> float:
    """Relativistic electron wavelength in Angstrom (``common.wavelength``)."""
    return 12.2643 / np.sqrt(ev * (1 + 0.97848e-6 * ev))


def nial_phase(q_max: float):
    """B2 NiAl (Ni at 0 0 0, Al at 1/2 1/2 1/2), a = 2.887 A (``phases.py``)."""
    from scatterem.simulation.builders.lattice import structure_from_arrays
    from scatterem.simulation.kinematic.phases import make_phase

    frac = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])
    s = structure_from_arrays(frac, np.array([28, 13]), np.array([A_NIAL] * 3), title="NiAl")
    return make_phase(s, eV=ENERGY_EV, q_max=q_max, name="NiAl", laue_group=POINT_GROUP)


def _sync(dev) -> None:
    if str(dev).startswith("cuda"):
        torch.cuda.synchronize()


def _json(key: str) -> dict:
    return json.loads(fetch(FILES[key]).read_text())


def _npz(key: str) -> dict:
    d = np.load(fetch(FILES[key]))
    return {k: d[k] for k in d.files}


def download(keys) -> int:
    """Fetch the deposited files ``keys`` (sha256 checked); return their bytes."""
    return sum(fetch(FILES[k]).resolve().stat().st_size for k in keys)


def rows_positions(rows: tuple[int, int], nx: int = SCAN_SHAPE[1]) -> np.ndarray:
    """Flat scan indices of the scan rows ``rows[0]`` to ``rows[1] - 1``."""
    r = np.arange(rows[0], rows[1])
    return (r[:, None] * nx + np.arange(nx)[None, :]).ravel()


def align(ref_sel: np.ndarray, sel: np.ndarray, what: str = "deposited result") -> np.ndarray:
    """Rows of ``ref_sel`` that hold the patterns ``sel``; raise if one is missing."""
    p = np.searchsorted(ref_sel, sel)
    p_ok = np.minimum(p, len(ref_sel) - 1)
    hit = (p < len(ref_sel)) & (ref_sel[p_ok] == sel)
    if not hit.all():
        raise ValueError(f"{(~hit).sum()} of {len(sel)} patterns of this run are not in the "
                         f"{what}; run the step instead of loading it")
    return p


# ----------------------------------------------------------------- peaks
def load_peaks_px(which: str = "sum") -> dict:
    """The deposited step-3 peak list: ``idx`` (flat over the 1024^2 t0
    scan), ``offset_px`` (row, col) from the common centre, ``intensity``,
    and ``crop`` (rows and columns of the common crop of step 2)."""
    p = _npz(f"{which}_peaks")
    meta = _json(f"{which}_peaks_json")
    return {"idx": p["idx"], "offset_px": p["offset_px"], "intensity": p["intensity"],
            "scan_shape": tuple(int(v) for v in p["scan_shape"]),
            "crop": {"row": tuple(meta["crop_t0"]["row"]), "col": tuple(meta["crop_t0"]["col"])},
            "which": which}


def peak_counts(pk: dict) -> dict:
    """Peak counts of step 3: total, and median / p10 / p90 per pattern over
    the common crop (``step3_detect_sum.py``)."""
    (r0, r1), (c0, c1) = pk["crop"]["row"], pk["crop"]["col"]
    cnt = np.bincount(pk["idx"], minlength=int(np.prod(pk["scan_shape"]))).reshape(
        pk["scan_shape"])[r0:r1, c0:c1]
    p10, p90 = np.percentile(cnt, [10, 90])
    return {"n": int(len(pk["idx"])), "median": float(np.median(cnt)), "p10": float(p10),
            "p90": float(p90)}


# ----------------------------------------------------------------- step 4
def fit_spline(y, x, m, knots: int, rounds: int = 3):
    """Robust cubic spline over the scan (``step1_descan.fit_spline``)."""
    from scipy.interpolate import LSQBivariateSpline

    Y, X = np.meshgrid(y, x, indexing="ij")
    keep = np.isfinite(m)
    ty = np.linspace(0, SCAN_SHAPE[0] - 1, knots + 2)[1:-1]
    tx = np.linspace(0, SCAN_SHAPE[1] - 1, knots + 2)[1:-1]
    bb = [-0.5, SCAN_SHAPE[0] - 0.5, -0.5, SCAN_SHAPE[1] - 0.5]
    for _ in range(rounds):
        s = LSQBivariateSpline(Y[keep], X[keep], m[keep], ty, tx, bbox=bb, kx=3, ky=3)
        r = m - s.ev(Y, X)
        mad = 1.4826 * np.median(np.abs(r[keep]))
        keep = np.abs(r) < 4 * mad
    return s, keep


def _ring_fit(r, phi, rounds=3):
    X = np.c_[np.ones_like(r), np.cos(2 * phi), np.sin(2 * phi)]
    keep = np.ones(len(r), bool)
    c = np.full(3, np.nan)
    for _ in range(rounds):
        if keep.sum() < 20:
            return np.full(3, np.nan), 0
        c = np.linalg.lstsq(X[keep], r[keep], rcond=None)[0]
        e = r - X @ c
        keep = np.abs(e) < 3 * 1.4826 * np.median(np.abs(e[keep])) + 1e-6
    return np.array([c[0], c[1] / c[0], c[2] / c[0]]), int(keep.sum())


def calibrate(pk: dict) -> dict:
    """Position-dependent scale, ellipticity and radial term (step 4, CPU).

    Model, per 16 x 16 block of scan positions, smoothed by a spline:
    ``r = R0 rho (1 + kappa (rho^2 - 1)) (1 + a cos 2phi + b sin 2phi)``,
    with ``rho = |g| / |g_110|``. R0, a and b come from the {110} disks;
    kappa from the {200}, {211}, {220} and {310} disks. Returns ``q`` (1/A,
    one row per peak, file order), the maps ``R0``, ``a``, ``b``, ``kappa``
    (1024 x 1024), ``smooth`` (ranges and residuals) and ``check_rings``
    (the {110}, {211}, {220} rings per 64 x 64 block after correction).
    """
    t0 = time.time()
    ny, nx = SCAN_SHAPE
    idx = pk["idx"]
    off = pk["offset_px"].astype(np.float64)
    r = np.linalg.norm(off, axis=1)
    phi = np.arctan2(off[:, 0], off[:, 1])
    rows, cols = idx // nx, idx % nx

    # coarse {110} radius per 64 x 64 block, to set the ring window
    m0 = (r > 24) & (r < 34)
    ncb = (ny // COARSE) * (nx // COARSE)
    cb = (rows // COARSE) * (nx // COARSE) + cols // COARSE
    coarse = np.array([np.median(r[m0 & (cb == k)]) for k in range(ncb)])
    r_coarse = coarse[cb]
    on110 = np.abs(r / r_coarse - 1) < 0.15

    nby, nbx = ny // BLK, nx // BLK
    fb = (rows // BLK) * nbx + cols // BLK
    par = np.full((nby * nbx, 3), np.nan)
    order = np.argsort(fb[on110], kind="stable")
    fb110, r110, p110 = fb[on110][order], r[on110][order], phi[on110][order]
    bounds = np.searchsorted(fb110, np.arange(nby * nbx + 1))
    for k in range(nby * nbx):
        s = slice(bounds[k], bounds[k + 1])
        par[k], _ = _ring_fit(r110[s], p110[s])
    par = par.reshape(nby, nbx, 3)

    y = (np.arange(nby) + 0.5) * BLK - 0.5
    x = (np.arange(nbx) + 0.5) * BLK - 0.5
    smooth = np.zeros((ny, nx, 3))
    stats = {}
    for i, name in enumerate(("R0", "a", "b")):
        v = par[..., i].copy()
        v[~np.isfinite(v)] = np.nanmedian(v)
        s, keep = fit_spline(y, x, v, knots=SPLINE_KNOTS)
        smooth[..., i] = s(np.arange(ny, dtype=float), np.arange(nx, dtype=float), grid=True)
        res = v - s(y, x, grid=True)
        stats[name] = {"range": [float(smooth[..., i].min()), float(smooth[..., i].max())],
                       "block_residual_mad": float(1.4826 * np.median(np.abs(res))),
                       "blocks_kept": float(keep.mean())}
    R0, a, b = (smooth[..., i].reshape(-1)[idx] for i in range(3))
    rc = r / (1 + a * np.cos(2 * phi) + b * np.sin(2 * phi))
    rho_m = rc / R0

    # second pass: radial term kappa per block from the outer shells
    near = CAL_SHELLS[np.argmin(np.abs(rho_m[:, None] - CAL_SHELLS[None]), 1)]
    outer = np.abs(rho_m / near - 1) < 0.05
    kap_pk = (rho_m / near - 1) / (near**2 - 1)
    kap = np.full(nby * nbx, np.nan)
    fo, ko = fb[outer], kap_pk[outer]
    order = np.argsort(fo, kind="stable")
    fo, ko = fo[order], ko[order]
    bnd = np.searchsorted(fo, np.arange(nby * nbx + 1))
    for k in range(nby * nbx):
        if bnd[k + 1] - bnd[k] >= 20:
            kap[k] = np.median(ko[bnd[k]: bnd[k + 1]])
    kap = kap.reshape(nby, nbx)
    v = kap.copy()
    v[~np.isfinite(v)] = np.nanmedian(v)
    sk, keepk = fit_spline(y, x, v, knots=SPLINE_KNOTS)
    kappa_map = sk(np.arange(ny, dtype=float), np.arange(nx, dtype=float), grid=True)
    stats["kappa"] = {"range": [float(kappa_map.min()), float(kappa_map.max())],
                      "block_residual_mad": float(1.4826 * np.median(np.abs(v - sk(y, x, grid=True)))),
                      "blocks_kept": float(keepk.mean())}
    kp = kappa_map.reshape(-1)[idx]
    rho = rho_m.copy()
    for _ in range(4):  # Newton on f(rho) = rho (1 + kp (rho^2 - 1)) - rho_m
        f = rho * (1 + kp * (rho**2 - 1)) - rho_m
        df = 1 + kp * (3 * rho**2 - 1)
        rho = rho - f / df
    q = off / r[:, None] * (rho * G110)[:, None]

    # check: rings per 64 x 64 block ({110} sets R0; {211} and {220} are not in the R0 fit)
    qr = rho * G110
    check = {}
    for name, g in CHECK_RINGS.items():
        m = np.abs(qr / g - 1) < 0.05
        per = np.array([np.median(qr[m & (cb == k)]) / g - 1 if (m & (cb == k)).sum() > 50
                        else np.nan for k in range(ncb)])
        raw_m = np.abs(r / (r_coarse * g / G110) - 1) < 0.05
        raw = np.array([np.median(r[raw_m & (cb == k)]) for k in range(ncb)])
        check[name] = {"relative_error_median": float(np.nanmedian(per)),
                       "relative_error_p5_p95": np.nanpercentile(per, [5, 95]).tolist(),
                       "raw_radius_px_p5_p95": np.nanpercentile(raw, [5, 95]).tolist()}
    return {"q": q.astype(np.float32), "R0": smooth[..., 0].astype(np.float32),
            "a": smooth[..., 1].astype(np.float32), "b": smooth[..., 2].astype(np.float32),
            "kappa": kappa_map.astype(np.float32), "smooth": stats, "check_rings": check,
            "seconds": time.time() - t0, "source": "this run"}


def load_calibration(which: str = "sum") -> dict:
    """The deposited step-4 calibration (``<which>_q.npz`` and ``.json``)."""
    z = _npz(f"{which}_q")
    js = _json(f"{which}_calibration")
    return {"q": z["q"], "R0": z["R0"], "a": z["a"], "b": z["b"], "kappa": z["kappa"],
            "smooth": js["smooth"], "check_rings": js["check_rings"], "source": "deposited"}


def compare_calibration(cal: dict, ref: dict) -> dict:
    """Largest differences between two calibrations (q in 1/A, maps)."""
    return {"max_abs_dq": float(np.max(np.abs(cal["q"].astype(np.float64) - ref["q"]))),
            **{f"max_abs_d{k}": float(np.max(np.abs(cal[k].astype(np.float64) - ref[k])))
               for k in ("R0", "a", "b", "kappa")}}


# ----------------------------------------------------------------- step 5
def _table(info: dict, sel: np.ndarray):
    """BraggPeakTable over the ``sel`` patterns, rows renumbered 0..len(sel)-1
    (``step5_acom.peak_table``)."""
    from scatterem.data.sparse_bragg import BraggPeakTable

    remap = np.full(int(np.prod(info["scan_shape"])), -1)
    remap[sel] = np.arange(len(sel))
    m = remap[info["idx"]] >= 0
    return BraggPeakTable.from_peak_list(
        torch.from_numpy(remap[info["idx"][m]]), torch.from_numpy(info["q"][m]).float(),
        torch.from_numpy(info["intensity"][m]).float(), scan_shape=(1, len(sel)))


def load(which: str = "sum", *, calibration: dict | None = None, peaks: dict | None = None):
    """Peaks in 1/A of the crop rows, as step 5 builds them.

    ``which``: ``"sum"`` (five-tilt sum) or ``"t0"`` (untilted scan alone,
    same crop). ``calibration``: the output of :func:`calibrate`; default:
    the deposited calibration. ``peaks``: the step-3 list (default: load it).

    Returns ``(table, info)``: the BraggPeakTable of the patterns with at
    least 4 peaks in the crop rows (row i = pattern ``info["sel"][i]``), and
    ``info`` with ``sel``, ``idx``, ``q``, ``intensity`` of the crop rows,
    ``first_row``, ``last_row``, ``scan_shape``, ``q_max`` and the
    calibration.
    """
    pk = peaks if peaks is not None else load_peaks_px(which)
    cal = calibration if calibration is not None else load_calibration(which)
    ny, nx = pk["scan_shape"]
    n = ny * nx
    fr, lr = pk["crop"]["row"]
    keep = (pk["idx"] >= fr * nx) & (pk["idx"] < lr * nx)
    idx = pk["idx"][keep]
    q = cal["q"][keep].astype(np.float64)
    inten = pk["intensity"][keep]
    sel = np.nonzero(np.bincount(idx, minlength=n) >= MIN_PEAKS)[0]
    info = {"which": which, "sel": sel, "idx": idx, "q": q, "intensity": inten,
            "first_row": int(fr), "last_row": int(lr), "scan_shape": (ny, nx),
            "q_max": float(np.linalg.norm(q, axis=1).max()) + 0.1, "calibration": cal}
    return _table(info, sel), info


def run_acom(peaks, device: str, *, subset=None, params: dict | None = None) -> dict:
    """Harmonic ACOM of step 5.

    ``peaks``: the ``(table, info)`` pair of :func:`load`. ``subset``: flat
    scan indices (default: every pattern); the run keeps the patterns of the
    subset with at least 4 peaks in the crop rows. ``params=None`` runs
    ``select_plan_parameters`` on 3,000 patterns (seed 0, 2 deg zones);
    otherwise the given (delta, sigma_s, omega) are used.

    Then: the m-3m plan at 1 deg, ``match_orientations`` (2 matches) and
    ``refine_orientations`` of the best match (Eq. (7), with the plan's
    delta). Returns ``sel``, ``quat`` (refined), ``quat_coarse``, ``corr``,
    ``corr_coarse``, ``reliability``, the plan parameters and scores, the
    shell check, the row range and the timings.
    """
    from dataclasses import asdict

    from scatterem.reconstruction.crystallography.acom import (
        build_orientation_plan,
        check_shell_calibration,
        match_orientations,
        refine_orientations,
        select_plan_parameters,
    )

    table, info = peaks
    dev = device
    on_gpu = str(dev).startswith("cuda")
    if subset is None:
        sel, tab = info["sel"], table
        fr, lr = info["first_row"], info["last_row"]
    else:
        sub = np.unique(np.asarray(subset, np.int64))
        sel = info["sel"][np.isin(info["sel"], sub)]
        tab = _table(info, sel)
        nx = info["scan_shape"][1]
        fr, lr = int(sub.min() // nx), int(sub.max() // nx) + 1
    lam = wavelength()
    phase = nial_phase(info["q_max"])
    out = {"which": info["which"], "sel": sel, "n_patterns": int(len(sel)), "first_row": fr,
           "last_row": lr, "scan_shape": info["scan_shape"], "device": str(dev),
           "subset": subset is not None}
    t0 = time.time()
    out["calibration_check"] = asdict(check_shell_calibration(tab, phase))
    out["check_seconds"] = time.time() - t0

    t0 = time.time()
    if params is None:
        rng = np.random.default_rng(SELECT_SEED)
        sub = np.sort(rng.choice(sel, size=min(SELECT_SUBSAMPLE, len(sel)), replace=False))
        best, scores = select_plan_parameters(_table(info, sub).to(dev), phase, lam,
                                              zone_step_deg=SELECT_ZONE_STEP)
        params = {"delta": best.delta, "sigma_s": best.sigma_s, "omega": best.omega,
                  "explained": best.explained}
        out["plan_scores"] = {k: float(v) for k, v in scores.items()}
        out["select_subsample"] = int(len(sub))
    out["plan_parameters"] = dict(params)
    _sync(dev)
    out["select_seconds"] = time.time() - t0

    t0 = time.time()
    plan = build_orientation_plan(phase, lam, point_group=POINT_GROUP, zone_step_deg=ZONE_STEP,
                                  delta=params["delta"], sigma_s=params["sigma_s"],
                                  omega=params["omega"]).to(dev)
    tab = tab.to(dev)
    res = match_orientations(tab, [plan], num_matches=NUM_MATCHES,
                             pattern_chunk_size=4096 if on_gpu else 512)
    _sync(dev)
    out["match_seconds"] = time.time() - t0
    t0 = time.time()
    q_ref, c_ref = refine_orientations(tab, res.quats[:, 0], plan, delta=params["delta"])
    _sync(dev)
    out["refine_seconds"] = time.time() - t0
    out["n_zones"] = int(plan.zones.shape[0])
    out["quat"] = q_ref.detach().cpu().numpy()
    out["corr"] = c_ref.detach().cpu().numpy()
    out["quat_coarse"] = res.quats.detach().cpu().numpy()
    out["corr_coarse"] = res.corr.detach().cpu().numpy()
    out["reliability"] = res.reliability.detach().cpu().numpy()
    return out


def load_log(which: str = "sum") -> dict:
    """The deposited step-5 log of the 0.6.0 re-run (plan search, timings)."""
    return _json(f"{which}_acom_log")


def load_reference(which: str = "sum") -> dict:
    """The deposited 0.6.0 orientations of step 5 (``quat``, ``quat_coarse``, ...)."""
    return _npz(f"{which}_orientations")


def reference_acom(which: str = "sum", sel: np.ndarray | None = None,
                   rows: tuple[int, int] | None = None) -> dict:
    """The deposited step-5 result in the form of :func:`run_acom`, for the
    patterns ``sel`` (exact index match, else ValueError) and the row range
    ``rows`` (default: the crop rows)."""
    ref = load_reference(which)
    log = _json(f"{which}_acom_log")
    p = np.arange(len(ref["sel"])) if sel is None else align(ref["sel"], sel,
                                                            f"deposited {which} orientations")
    fr, lr = rows if rows is not None else (int(ref["first_row"]), int(ref["last_row"]))
    return {"which": which, "sel": ref["sel"][p], "quat": ref["quat"][p],
            "quat_coarse": ref["quat_coarse"][p], "corr": ref["corr"][p],
            "first_row": fr, "last_row": lr,
            "scan_shape": tuple(int(v) for v in ref["scan_shape"]),
            "plan_parameters": log["plan_parameters"], "n_zones": log["n_zones"],
            "n_patterns": int(len(p)), "select_subsample": log["select_subsample"],
            "calibration_check_text": log["calibration_check"]}


# ----------------------------------------------------------------- step 6
def _equivalents(r: torch.Tensor, ops: torch.Tensor) -> torch.Tensor:
    """(N, 2M, 3, 3): R op and Rz(180) R op."""
    rz = torch.diag(torch.tensor([-1.0, -1.0, 1.0], dtype=r.dtype, device=r.device))
    a = torch.einsum("nij,mjk->nmik", r, ops)
    return torch.cat([a, torch.einsum("ij,nmjk->nmik", rz, a)], 1)


def _rot_angle(m: torch.Tensor) -> torch.Tensor:
    tr = m.diagonal(dim1=-2, dim2=-1).sum(-1)
    return torch.rad2deg(torch.arccos(((tr - 1) / 2).clamp(-1, 1)))


def _rotvec(m: torch.Tensor) -> torch.Tensor:
    """Rotation vector (deg) of rotation matrices (..., 3, 3); small-angle safe."""
    ang = torch.arccos(((m.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1))
    v = torch.stack([m[..., 2, 1] - m[..., 1, 2], m[..., 0, 2] - m[..., 2, 0],
                     m[..., 1, 0] - m[..., 0, 1]], -1)
    s = torch.where(ang > 1e-8, ang / (2 * torch.sin(ang)), torch.full_like(ang, 0.5))
    return torch.rad2deg(v * s[..., None])


def _closest(r: torch.Tensor, ref: torch.Tensor, ops: torch.Tensor,
             chunk: int = 65536) -> torch.Tensor:
    """Equivalent of each r closest to ref (ref (3, 3) or (N, 3, 3))."""
    out = torch.empty_like(r)
    for lo in range(0, len(r), chunk):
        e = _equivalents(r[lo: lo + chunk], ops)
        rf = ref if ref.dim() == 2 else ref[lo: lo + chunk, None]
        d = _rot_angle(e @ rf.transpose(-1, -2))
        k = d.argmin(1)
        out[lo: lo + chunk] = e[torch.arange(len(k)), k]
    return out


def misorientation(result: dict, device: str | None = None) -> dict:
    """Orientation relative to the mean orientation of the field (step 6).

    ``result``: the output of :func:`run_acom` (or :func:`reference_acom`).
    The equivalence search uses the 24 rotations of m-3m and the 180 deg
    rotation about the beam (a zone-axis pattern cannot separate it).
    Returns maps over the rows ``first_row`` to ``last_row - 1`` (NaN where
    no pattern was indexed): ``omega`` (rotation vector in deg, lab frame;
    z along the beam), ``angle``, ``kam``, ``kam_z``; and ``ref``,
    ``noise_z`` (1.4826 MAD of the omega_z neighbour differences /
    sqrt 2) and the summary values of ``step6/summary.json``.
    """
    from scatterem.crystal.symmetry import laue_group
    from scatterem.rotation.quaternion import to_matrix

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    sel, fr, lr = result["sel"], int(result["first_row"]), int(result["last_row"])
    nx = int(result["scan_shape"][1])
    ops = laue_group(POINT_GROUP).to(dev, torch.float64)
    r = to_matrix(torch.from_numpy(np.ascontiguousarray(result["quat"])).to(dev, torch.float64))
    corr = torch.from_numpy(np.ascontiguousarray(result["corr"])).to(dev)

    # reference: start at the best-scoring pattern, then average twice
    ref = r[int(corr.argmax())]
    for _ in range(2):
        rc = _closest(r, ref, ops)
        u, _, vt = torch.linalg.svd(rc.mean(0))
        ref = u @ vt
    rc = _closest(r, ref, ops)
    om = _rotvec(rc @ ref.T)

    nrow = lr - fr
    n = nrow * nx
    pos = sel - fr * nx
    if pos.size and (pos.min() < 0 or pos.max() >= n):
        raise ValueError("patterns outside the rows first_row..last_row-1")
    full = torch.full((n, 3, 3), float("nan"), dtype=torch.float64, device=dev)
    full[torch.from_numpy(pos).to(dev)] = rc
    grid = full.reshape(nrow, nx, 3, 3)
    kam_sum = torch.zeros(nrow, nx, dtype=torch.float64, device=dev)
    kam_n = torch.zeros_like(kam_sum)
    for dy, dx in ((0, 1), (1, 0)):
        a = grid[: nrow - dy, : nx - dx].reshape(-1, 3, 3)
        b = grid[dy:, dx:].reshape(-1, 3, 3)
        ok = torch.isfinite(a[:, 0, 0]) & torch.isfinite(b[:, 0, 0])
        ang = torch.full((len(a),), float("nan"), dtype=torch.float64, device=dev)
        bc = _closest(b[ok], a[ok], ops)
        ang[ok] = _rot_angle(bc @ a[ok].transpose(-1, -2))
        ang = ang.reshape(nrow - dy, nx - dx)
        good = torch.isfinite(ang) & (ang <= KAM_MAX)
        v = torch.where(good, ang, torch.zeros_like(ang))
        for sl in ((slice(0, nrow - dy), slice(0, nx - dx)), (slice(dy, None), slice(dx, None))):
            kam_sum[sl] += v
            kam_n[sl] += good.double()
    kam = (kam_sum / kam_n).cpu().numpy()

    def to_map(v):
        o = np.full((n,) + v.shape[1:], np.nan)
        o[pos] = v
        return o.reshape(nrow, nx, *v.shape[1:])

    omega = to_map(om.cpu().numpy())
    angle = np.linalg.norm(omega, axis=-1)
    wz = omega[..., 2]
    kz_sum = np.zeros_like(wz)
    kz_n = np.zeros_like(wz)
    diffs = []
    for dy, dx in ((0, 1), (1, 0)):
        dd = np.abs(wz[dy:, dx:] - wz[: nrow - dy, : nx - dx])
        good = np.isfinite(dd) & (dd <= KAM_MAX)
        v = np.where(good, dd, 0.0)
        kz_sum[dy:, dx:] += v
        kz_n[dy:, dx:] += good
        kz_sum[: nrow - dy, : nx - dx] += v
        kz_n[: nrow - dy, : nx - dx] += good
        diffs.append((wz[dy:, dx:] - wz[: nrow - dy, : nx - dx])[good])
    with np.errstate(invalid="ignore", divide="ignore"):
        kam_z = kz_sum / kz_n
    diffs = np.concatenate(diffs)
    noise_z = float(1.4826 * np.median(np.abs(diffs - np.median(diffs))) / np.sqrt(2))
    tilt = np.hypot(omega[..., 0], omega[..., 1])
    with np.errstate(invalid="ignore"):
        gt10 = float((angle[np.isfinite(angle)] > IPF_MASK_DEG).mean())
    return {
        "omega": omega.astype(np.float32), "angle": angle.astype(np.float32),
        "kam": kam.astype(np.float32), "kam_z": kam_z.astype(np.float32),
        "ref": ref.cpu().numpy(), "first_row": fr, "last_row": lr, "noise_z": noise_z,
        "omega_z_p1_p50_p99": np.nanpercentile(wz, [1, 50, 99]).tolist(),
        "tilt_p1_p50_p99": np.nanpercentile(tilt, [1, 50, 99]).tolist(),
        "kam_median": float(np.nanmedian(kam)), "kam_z_median": float(np.nanmedian(kam_z)),
        "frac_gt10": gt10, "n_patterns": int(len(sel)), "indexed_fraction": len(sel) / n,
    }


def load_misorientation(which: str = "sum") -> dict:
    """The deposited 0.6.0 step-6 maps and summary of ``which``."""
    m = _npz(f"{which}_misorientation")
    s = _json(f"{which}_summary")
    a = m["angle"]
    return {"omega": m["omega"], "angle": a, "kam": m["kam"], "kam_z": m["kam_z"],
            "ref": m["ref"], "first_row": int(m["first_row"]), "last_row": int(m["last_row"]),
            "noise_z": s["omega_z_noise_deg"], "omega_z_p1_p50_p99": s["omega_z_p1_p50_p99"],
            "tilt_p1_p50_p99": s["tilt_p1_p50_p99"], "kam_median": s["kam_median"],
            "kam_z_median": s["kam_z_median"],
            "frac_gt10": float((a[np.isfinite(a)] > IPF_MASK_DEG).mean()),
            "n_patterns": s["n_patterns"]}


def rows_of(mis: dict, rows: tuple[int, int]) -> dict:
    """The maps of ``mis`` cut to the scan rows ``rows``."""
    lo, hi = rows[0] - mis["first_row"], rows[1] - mis["first_row"]
    if lo < 0 or hi > mis["omega"].shape[0]:
        raise ValueError(f"rows {rows} are outside the map rows {mis['first_row']}-"
                         f"{mis['last_row'] - 1}")
    return {**{k: mis[k][lo:hi] for k in ("omega", "angle", "kam", "kam_z")},
            "first_row": rows[0], "last_row": rows[1]}


# ----------------------------------------------------------------- step 8
def sum_vs_untilted(mis_sum: dict, mis_t0: dict) -> dict:
    """omega_z of the sum against the untilted scan alone (step 8).

    Positions within 10 deg of the field mean in both maps; the median
    offset is removed (each map is relative to its own field mean). The
    untilted scan is one of the five summed scans: the two maps are not
    independent.
    """
    if (mis_sum["first_row"], mis_sum["omega"].shape) != (mis_t0["first_row"],
                                                          mis_t0["omega"].shape):
        raise ValueError("the two maps cover other scan rows")
    za = mis_sum["omega"][..., 2].astype(np.float64)
    zb = mis_t0["omega"][..., 2].astype(np.float64)
    with np.errstate(invalid="ignore"):
        ok = np.isfinite(za) & np.isfinite(zb) & (np.abs(za) < 10) & (np.abs(zb) < 10)
    d = za[ok] - zb[ok]
    off = float(np.median(d))
    ad = np.abs(d - off)
    return {"n_positions": int(ok.sum()), "median_offset_deg": off,
            "abs_diff_median_deg": float(np.median(ad)),
            "abs_diff_p90_deg": float(np.percentile(ad, 90)),
            "pearson_r": float(np.corrcoef(za[ok], zb[ok])[0, 1])}


# ----------------------------------------------------------------- numbers
def numbers(*, peaks: dict | None = None, calibration: dict | None = None,
            acom: dict | None = None, mis: dict | None = None, t0: dict | None = None,
            cmp: dict | None = None) -> dict[str, float]:
    """The numbers of section 3.6 and Tables S3 and S4 (keys of
    ``expected/nialcrmo.json``). Keys of a missing input are left out.

    ``peaks``: the step-3 list (:func:`load_peaks_px`); ``calibration``:
    :func:`calibrate` or :func:`load_calibration`; ``acom``: :func:`run_acom`
    (or :func:`reference_acom`); ``mis``: :func:`misorientation` of the sum;
    ``t0``: the misorientation of the untilted scan; ``cmp``:
    :func:`sum_vs_untilted`.
    """
    v: dict[str, float] = {}
    if peaks is not None:
        c = peak_counts(peaks)
        v.update({"peaks/n": c["n"], "peaks/median": c["median"], "peaks/p10": c["p10"],
                  "peaks/p90": c["p90"]})
    if calibration is not None:
        cr = calibration["check_rings"]
        ring = {k: 100 * max(abs(x) for x in cr[k]["relative_error_p5_p95"]) for k in cr}
        v["cal/ring-max"] = max(ring.values())
        v.update({f"cal/ring/{k}": x for k, x in ring.items()})
        v["cal/R0-min"], v["cal/R0-max"] = calibration["smooth"]["R0"]["range"]
    if acom is not None:
        if "n_patterns" in acom:
            v["acom/n-patterns"] = acom["n_patterns"]
        if "calibration_check" in acom:
            v["cal/shell-check"] = 100 * acom["calibration_check"]["relative_error"]
        if "select_subsample" in acom:
            v["plan/subsample"] = acom["select_subsample"]
        pp = acom["plan_parameters"]
        v.update({"plan/delta": pp["delta"], "plan/sigma_s": pp["sigma_s"],
                  "plan/omega": pp["omega"]})
        if "explained" in pp:
            v["plan/explained"] = 100 * pp["explained"]
        if "n_zones" in acom:
            v["acom/n-zones"] = acom["n_zones"]
    if mis is not None:
        v.update({"mis/gt10": 100 * mis["frac_gt10"], "mis/noise-z": mis["noise_z"],
                  "mis/tilt-median": mis["tilt_p1_p50_p99"][1],
                  "mis/omega-z-p1": mis["omega_z_p1_p50_p99"][0],
                  "mis/omega-z-p50": mis["omega_z_p1_p50_p99"][1],
                  "mis/omega-z-p99": mis["omega_z_p1_p50_p99"][2],
                  "mis/kam-z-median": mis["kam_z_median"]})
    if t0 is not None:
        v.update({"t0/noise-z": t0["noise_z"], "t0/tilt-median": t0["tilt_p1_p50_p99"][1],
                  "t0/kam-z-median": t0["kam_z_median"]})
    if cmp is not None:
        v.update({"cmp/abs-diff-median": cmp["abs_diff_median_deg"],
                  "cmp/pearson": cmp["pearson_r"],
                  "cmp/offset": abs(cmp["median_offset_deg"]),
                  "cmp/n-positions": cmp["n_positions"]})
    return {k: float(x) for k, x in v.items()}


def load_expected() -> dict:
    """``expected/nialcrmo.json``: the 0.6.0 values, the paper values, tolerances."""
    from importlib.resources import files

    return json.loads(files("acom2d_repro").joinpath("expected/nialcrmo.json").read_text())


def from_reference(device: str | None = None) -> dict[str, float]:
    """The numbers of the deposited 0.6.0 results only (no matching).

    Peak counts from the deposited peaks; the calibration rows from the
    deposited calibration; the step-6 maps of the sum and of the untilted
    scan computed here (:func:`misorientation`) from the deposited
    orientations; the comparison from those two maps. The result must equal
    the 0.6.0 values of ``expected/nialcrmo.json``: a check of this module's
    step-6 and counting code.
    """
    acom = reference_acom("sum")
    acom["calibration_check"] = {"relative_error": _shell_error(acom["calibration_check_text"])}
    mis = misorientation(acom, device)
    t0 = misorientation(reference_acom("t0"), device)
    return numbers(peaks=load_peaks_px("sum"), calibration=load_calibration("sum"), acom=acom,
                   mis=mis, t0=t0, cmp=sum_vs_untilted(mis, t0))


def _shell_error(text: str) -> float:
    """relative_error of the CalibrationCheck text in the step-5 log."""
    return float(text.split("relative_error=")[1].split(",")[0])


# ----------------------------------------------------------------- check
_INPUT_NOTE = {
    "run": "this run",
    "peaks": "counts of the peak lists only",
    "t0": "untilted scan (switch run_untilted)",
    "cmp": "this run's sum map against the untilted map",
    "cal": "ring calibration (step 4)",
    "setting": "a setting of the run",
}
LOADED_INPUT = "deposited 0.6.0 step-5 log (plan search not run)"


def check(got: dict[str, float], *,
          ran: tuple[str, ...] = ("run", "peaks", "cal", "t0", "cmp"),
          loaded: tuple[str, ...] = (), skip_missing: bool = False,
          expected: dict | None = None) -> tuple[list[dict], str]:
    """Compare ``got`` with the rows of ``expected/nialcrmo.json``.

    Status: ``ok`` / ``NOT OK`` for values this run computed.
    ``ok (from deposited peaks)``: the value counts only the peak lists,
    which this run did not detect (the raw scans are not public).
    ``loaded, not re-run``: the input of the row is not in ``ran`` (the
    untilted scan without ``run_untilted``; the ring calibration rows,
    input ``cal``, when the calibration was loaded). ``ok (against deposited untilted map)``: the
    comparison rows when only the sum ran. ``not a check: setting``: the
    value is a setting of the run. ``not computed``: ``got`` has no value
    (left out with ``skip_missing``). ``loaded``: keys whose value this run
    read from the deposit (the plan parameters of a CPU subset run); their
    input column says so.
    """
    from .check import compare

    exp = (expected or load_expected())["values"]
    have = {k: (e["value"], e["tol"]) for k, e in exp.items() if k in got}
    by_name = {r.name: r for r in compare(got, have)}
    rows = []
    for k, e in exp.items():
        r = by_name.get(k)
        inp = e["input"]
        if r is None:
            if skip_missing:
                continue
            status = "not computed"
        elif k in loaded:
            status = "loaded, not re-run" + ("" if r.ok else " (differs)")
        elif inp == "setting":
            status = "not a check: setting of the run" + ("" if r.ok else " (differs)")
        elif inp == "peaks":
            status = "ok (from deposited peaks)" if r.ok else "NOT OK"
        elif inp == "cmp" and "t0" not in ran:
            status = "ok (against deposited untilted map)" if r.ok else "NOT OK"
        elif inp not in ran and inp != "cmp":
            status = "loaded, not re-run" + ("" if r.ok else " (differs)")
        else:
            status = "ok" if r.ok else "NOT OK"
        rows.append({"name": k, "got": None if r is None else r.got, "want": e["value"],
                     "paper": e["paper"], "tol": e["tol"], "status": status,
                     "input": (LOADED_INPUT if k in loaded else _INPUT_NOTE[e["input"]]),
                     "note": e.get("note")})
    return rows, _table_md(rows, {k: exp[k] for k in (r["name"] for r in rows)})


def _fmt(x: float) -> str:
    """Counts above 10^5 in full, other values with 6 significant digits."""
    return f"{x:,.0f}" if abs(x) >= 1e5 and float(x).is_integer() else f"{x:.6g}"


def _table_md(rows: list[dict], exp: dict) -> str:
    lines = ["| quantity | got | 0.6.0 | paper | tol | status | input |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        g = "-" if r["got"] is None else _fmt(r["got"])
        paper = r["paper"] + (" (note)" if r["note"] else "")
        lines.append(f"| `{r['name']}` | {g} | {_fmt(r['want'])} | {paper} | {r['tol']:.2g} "
                     f"| {r['status']} | {r['input']} |")
    notes = [(k, e["note"]) for k, e in exp.items() if "note" in e]
    if notes:
        lines += ["", "Rows whose 0.6.0 value differs from the paper value (or from the "
                  "paper run, for values the paper does not print):", ""]
        lines += [f"- `{k}`: {n}" for k, n in notes]
    return "\n".join(lines)


def is_ok(status: str) -> bool:
    return status.startswith("ok") or (status.startswith(("loaded, not re-run", "not a check"))
                                       and "differs" not in status)


def _agreement(qa: np.ndarray, qb: np.ndarray, deg: float) -> float:
    """Percent of pairs whose disorientation (m-3m) is below ``deg``."""
    from scatterem.crystal.symmetry import laue_group
    from scatterem.rotation.quaternion import to_matrix

    if len(qa) == 0:
        return float("nan")
    ops = laue_group(POINT_GROUP).to(torch.float64)
    a = to_matrix(torch.from_numpy(np.ascontiguousarray(qa)).double())
    b = to_matrix(torch.from_numpy(np.ascontiguousarray(qb)).double())
    out = []
    for lo in range(0, len(a), 65536):
        e = torch.einsum("nij,mjk->nmik", a[lo: lo + 65536], ops)
        d = _rot_angle(e @ b[lo: lo + 65536, None].transpose(-1, -2)).min(1).values
        out.append(d)
    return 100 * float((torch.cat(out) < deg).double().mean())


# CPU subset runs: observed bounds, CPU (20-core workstation, 10 torch
# threads) against the deposited GPU run, scan rows 480-483 (4,012 patterns):
# coarse slot 0 identical on 67 %, refined (Eq. (7)) on 15 %; the largest
# difference 6.5e-5 deg (coarse) and 2.4e-5 deg (refined). The step-6 values
# of the band moved by at most 3e-6 deg. The bounds below are about 15x and
# 300x these: an observed margin, not a proven one; another CPU or BLAS
# build may need more. The agreement rows want >= 99 % within the angle.
SUBSET_AGREE_DEG = 0.001
SUBSET_ANGLE_TOL = 0.001  # deg, angle rows of the band


def check_subset(state: dict, device: str = "cpu") -> tuple[list[dict], str]:
    """Check of a subset run (CPU, a band of scan rows).

    ``state``: ``acom`` and ``mis`` of the sum band; ``t0``: the untilted
    map (deposited whole-field map, or this run's band); ``t0_acom``: this
    run's untilted band result, or None when the untilted map was loaded.

    The deposited 0.6.0 orientations of the same patterns go through the
    same step-6 code (reference orientation of the band, KAM, noise), and
    their numbers are the reference values. ``acom/n-patterns`` compares the
    patterns this run selects from the peak list with the patterns of the
    deposited orientations in the band. Extra rows give the share of subset
    matches within ``SUBSET_AGREE_DEG`` of the deposited ones. With
    ``t0_acom``, the same rows are added for the untilted band, and the
    comparison rows use this run's untilted map on the ``got`` side and the
    deposited untilted orientations (same step-6 code) on the ``want`` side.
    """
    acom, mis = state["acom"], state["mis"]
    t0_acom = state.get("t0_acom")
    rows = (acom["first_row"], acom["last_row"])
    band = rows_positions(rows)
    racom = reference_acom("sum", acom["sel"], rows)
    rmis = misorientation(racom, device)
    keys = ("mis/gt10", "mis/noise-z", "mis/tilt-median", "mis/omega-z-p1", "mis/omega-z-p50",
            "mis/omega-z-p99", "mis/kam-z-median")
    got = {k: x for k, x in numbers(mis=mis).items() if k in keys}
    want = {k: x for k, x in numbers(mis=rmis).items() if k in keys}
    tol = {k: (0.05 if k == "mis/gt10" else SUBSET_ANGLE_TOL) for k in keys}
    statuses = {}
    # Patterns with >= 4 peaks in the band (this run, from the peak list)
    # against the patterns of the deposited step-5 orientations in the band.
    got["acom/n-patterns"] = float(acom["n_patterns"])
    want["acom/n-patterns"] = float(np.isin(load_reference("sum")["sel"], band).sum())
    tol["acom/n-patterns"] = 0
    statuses["acom/n-patterns"] = "peaks"
    agree = {
        f"subset/coarse-within-{SUBSET_AGREE_DEG:g}deg": (acom["quat_coarse"][:, 0],
                                                         racom["quat_coarse"][:, 0]),
        f"subset/refined-within-{SUBSET_AGREE_DEG:g}deg": (acom["quat"], racom["quat"]),
    }
    if t0_acom is not None:
        rt0 = reference_acom("t0", t0_acom["sel"], rows)
        rt0mis = misorientation(rt0, device)
        g, w = numbers(t0=state["t0"]), numbers(t0=rt0mis)
        for k in ("t0/noise-z", "t0/tilt-median", "t0/kam-z-median"):
            got[k], want[k], tol[k] = g[k], w[k], SUBSET_ANGLE_TOL
        got["t0/n-patterns"] = float(t0_acom["n_patterns"])
        want["t0/n-patterns"] = float(np.isin(load_reference("t0")["sel"], band).sum())
        tol["t0/n-patterns"] = 0
        statuses["t0/n-patterns"] = "peaks"
        agree[f"subset/t0-refined-within-{SUBSET_AGREE_DEG:g}deg"] = (t0_acom["quat"],
                                                                     rt0["quat"])
        gc = numbers(cmp=sum_vs_untilted(mis, state["t0"]))
        wc = numbers(cmp=sum_vs_untilted(rmis, rt0mis))
        cmp_status = "run"
    elif state.get("t0") is not None:
        t0b = rows_of(state["t0"], rows)
        gc = numbers(cmp=sum_vs_untilted(mis, t0b))
        wc = numbers(cmp=sum_vs_untilted(rmis, t0b))
        cmp_status = "cmp"
    else:
        gc = wc = None
    if gc is not None:
        for k in ("cmp/abs-diff-median", "cmp/pearson", "cmp/offset"):
            got[k], want[k] = gc[k], wc[k]
            tol[k] = 0.0005 if k == "cmp/pearson" else SUBSET_ANGLE_TOL
            statuses[k] = cmp_status
    for k, (qa, qb) in agree.items():
        got[k], want[k], tol[k] = _agreement(qa, qb, SUBSET_AGREE_DEG), 100.0, 1.0
    from .check import compare

    out = []
    for r in compare(got, {k: (want[k], tol[k]) for k in want}):
        st = statuses.get(r.name, "run")
        if st == "peaks":
            status = "ok (from deposited peaks)" if r.ok else "NOT OK"
        elif st == "cmp":
            status = "ok (against deposited untilted map)" if r.ok else "NOT OK"
        else:
            status = "ok" if r.ok else "NOT OK"
        out.append({"name": r.name, "got": r.got, "want": r.want, "tol": r.tol,
                    "status": status})
    lines = ["| quantity (subset) | got | deposited 0.6.0, same patterns | tol | status |",
             "|---|---|---|---|---|"]
    for r in out:
        lines.append(f"| `{r['name']}` | {r['got']:.6g} | {r['want']:.6g} | {r['tol']:.2g} "
                     f"| {r['status']} |")
    return out, "\n".join(lines)


# ----------------------------------------------------------------- figure
def load_figdata() -> dict:
    """Deposited step-7 arrays: the virtual ADF of scan 763 and the pattern
    of panel B, the mean of the raw frames of the untilted scan 763 at the
    5 x 5 positions around ``PATTERN_RC`` (not the sum), with its beam
    centre and the disks of the sum peak list at ``PATTERN_RC``. The raw
    scans are not public, so the pattern comes from the deposit in every
    run."""
    d = _npz("sum_figdata")
    js = _json("sum_figdata_json")
    if tuple(int(v) for v in d["pattern_rc"]) != PATTERN_RC or js["pattern_avg"] != PATTERN_AVG:
        raise ValueError("deposited figure pattern is not at PATTERN_RC / PATTERN_AVG")
    return {"vadf_full": d["vadf_full"], "pattern": d["pattern"],
            "pattern_centre": d["pattern_centre"], "pattern_rc": PATTERN_RC,
            "pattern_peaks": d["pattern_peaks"]}


def pattern_rings(peaks: dict, calibration: dict, figdata: dict) -> dict:
    """The disks of the sum peak list at ``PATTERN_RC`` and the {110},
    {211}, {220} rings of the local calibration (``step7_figdata.py``).

    The disks drawn are the deposited ones of ``figdata``; the function
    checks that the loaded peak list gives the same disks (ValueError if
    not), so panel B and the peak list of the run agree.
    """
    r, c = PATTERN_RC
    flat = r * SCAN_SHAPE[1] + c
    centre = figdata["pattern_centre"]
    m = peaks["idx"] == flat
    R0, a, b, kap = (float(calibration[k][r, c]) for k in ("R0", "a", "b", "kappa"))
    phi = np.linspace(0, 2 * np.pi, 361)
    rings = {}
    for name, rho in RINGS.items():
        rad = R0 * rho * (1 + kap * (rho**2 - 1)) * (1 + a * np.cos(2 * phi) + b * np.sin(2 * phi))
        rings[name] = np.stack([centre[0] + rad * np.sin(phi), centre[1] + rad * np.cos(phi)], 1)
    mine = peaks["offset_px"][m] + centre
    dep = figdata["pattern_peaks"]
    if mine.shape != dep.shape or not np.allclose(mine, dep, atol=1e-4):
        raise ValueError("the peak list gives other disks at PATTERN_RC than the deposited "
                         "figure data")
    return {"peaks": dep, "rings": rings, "R0": R0}


# A: one lamella of each phase, (row, col) in the untilted scan. The Cr(Mo) lamellae are brighter in
# the virtual ADF than the NiAl matrix (higher mean Z and density); the matcher cannot tell them apart.
PHASE_LABELS = (("Cr(Mo)", (830, 232)), ("NiAl", (830, 335)))
PHASE_LABEL_DY = 85  # label text this many scan pixels above the arrow tip

_BOX = {"boxstyle": "round,pad=0.2", "facecolor": "white", "alpha": 0.8, "edgecolor": "none"}


def _clean(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def _bar(ax, length, label, color):
    from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar

    ax.add_artist(AnchoredSizeBar(ax.transData, length, label, "lower left", pad=0.3,
                                  borderpad=0.2, sep=2, color=color, frameon=False,
                                  size_vertical=length / 25, fontproperties={"size": 5}))


def figure(acom: dict, mis: dict, figdata: dict, rings: dict, *, band: bool = False,
           rings_from: str = "this run"):
    """Fig. 7, with the layout of ``fig_nialcrmo.py``.

    A, virtual ADF of the whole scan (deposited), the rows used marked, one
    lamella of each phase labelled;
    B, the mean of 5 x 5 untilted raw frames and the disks of the sum peak
    list at that position (deposited)
    and the local {110}, {211}, {220} rings of the calibration
    (``rings_from``: "this run" or "deposited"); C, IPF map along the beam, grey
    where the orientation is more than 10 deg from the mean; D, rotation
    about the beam relative to the mean orientation. ``band=True``: C and D
    show the band of rows of a subset run.
    """
    import matplotlib.pyplot as plt
    from matplotlib import patheffects
    from matplotlib.colors import LogNorm
    from scatterem.vis.colors import colormap_for_role

    from . import style

    fr, lr = int(mis["first_row"]), int(mis["last_row"])
    nx = SCAN_SHAPE[1]
    um = SCAN_STEP_NM / 1e3
    vadf = figdata["vadf_full"]
    ny = vadf.shape[0]
    ext_full = [0, nx * um, ny * um, 0]
    ext_win = [0, nx * um, (lr - fr) * um, 0]

    style.apply()
    if band:
        fig = plt.figure(figsize=(style.DOUBLE_COL_IN, 5.2))
        gs = fig.add_gridspec(3, 2, height_ratios=[1, 0.25, 0.25], hspace=0.12, wspace=0.03,
                              left=0.01, right=0.93, top=0.99, bottom=0.01)
        pos_c, pos_d = gs[1, :], gs[2, :]
    else:
        fig = plt.figure(figsize=(style.DOUBLE_COL_IN, 6.75))
        gs = fig.add_gridspec(2, 2, hspace=0.03, wspace=0.03, left=0.01, right=0.93,
                              top=0.99, bottom=0.01)
        pos_c, pos_d = gs[1, 0], gs[1, 1]
    axes = {}

    a = fig.add_subplot(gs[0, 0])
    a.imshow(vadf, cmap="gray", extent=ext_full, vmin=np.percentile(vadf, 0.5),
             vmax=np.percentile(vadf, 99.5))
    if not (fr == 0 and lr == ny):
        for y in (fr, lr):
            a.axhline(y * um, color="#ffcc33", lw=0.8, ls="--")
    for txt, (r, c) in PHASE_LABELS:
        a.annotate(txt, xy=(c * um, r * um), xytext=(c * um, (r - PHASE_LABEL_DY) * um),
                   color="white", fontsize=6, ha="center", va="bottom",
                   path_effects=[patheffects.withStroke(linewidth=1.2, foreground="black")],
                   arrowprops={"arrowstyle": "-|>", "color": "white", "lw": 0.7, "shrinkA": 0,
                               "shrinkB": 0, "mutation_scale": 5})
    _clean(a)
    _bar(a, 1.0, "1 µm", "white")
    axes["a"] = (a, "virtual ADF (deposited)")

    a = fig.add_subplot(gs[0, 1])
    pat = figdata["pattern"]
    a.imshow(pat + 0.05, cmap=colormap_for_role("intensity").cmap,
             norm=LogNorm(vmin=max(0.05, float(np.percentile(pat, 5))),
                          vmax=np.percentile(pat, 99.95)), interpolation="nearest")
    for name, col in (("110", "#66ccee"), ("211", "#ccbb44"), ("220", "#ee6677")):
        ring = rings["rings"][name]
        a.plot(ring[:, 1], ring[:, 0], color=col, lw=0.6, ls=":")
        a.text(ring[45, 1] + 2, ring[45, 0] + 2, "{" + name + "}", color=col, fontsize=6)
    p = rings["peaks"]
    a.scatter(p[:, 1], p[:, 0], s=16, facecolors="none", edgecolors="white", linewidths=0.5)
    c = figdata["pattern_centre"]
    a.set_xlim(c[1] - 92, c[1] + 92)
    a.set_ylim(c[0] + 92, c[0] - 92)
    bar_px = 0.5 / G110 * rings["R0"]
    _bar(a, bar_px, "0.5 Å$^{-1}$", "white")
    _clean(a)
    axes["b"] = (a, "deposited: mean of 5×5 untilted raw frames,\ndisks of the sum peak "
                    f"list (raw not public); rings: {rings_from} calibration")

    ipf = np.full(((lr - fr) * nx, 3), 1.0)
    ipf[acom["sel"] - fr * nx] = style.ipf_colors(style.beam_in_crystal(acom["quat"]))
    ipf = ipf.reshape(lr - fr, nx, 3)
    with np.errstate(invalid="ignore"):
        ipf[np.linalg.norm(mis["omega"], axis=-1) > IPF_MASK_DEG] = MASK_GREY
    a = fig.add_subplot(pos_c)
    asp = "auto" if band else None  # a band of a few rows: stretch it vertically
    a.imshow(ipf, extent=ext_win, interpolation="nearest", aspect=asp)
    _clean(a)
    if not band:
        _bar(a, 1.0, "1 µm", "white")
        k = a.inset_axes([0.74, 0.71, 0.19, 0.23])  # inside the panel, so the 111 and 101 labels are not cut
        k.patch.set_alpha(0.0)
        style.ipf_key(k, fontsize=6, color="white")
    band_txt = f"this run: rows {fr}-{lr - 1} (CPU subset; rows stretched)"
    axes["c"] = (a, band_txt if band else None)

    a = fig.add_subplot(pos_d)
    im = a.imshow(mis["omega"][..., 2], extent=ext_win,
                  cmap=colormap_for_role("signed").cmap, vmin=-WZ_LIM, vmax=WZ_LIM,
                  interpolation="nearest", aspect=asp)
    _clean(a)
    if not band:
        _bar(a, 1.0, "1 µm", "white")
    cax = a.inset_axes([1.02, 0.0, 0.015 if band else 0.03, 1.0])
    cb = fig.colorbar(im, cax=cax, extend="both")
    cb.set_label("rotation about beam (°)", fontsize=6)
    cb.ax.tick_params(labelsize=5)
    axes["d"] = (a, band_txt if band else None)

    for letter, (ax, text) in axes.items():
        t = ax.text(0.02, 0.98, letter.upper(), transform=ax.transAxes, ha="left", va="top",
                    fontsize=8, fontweight="bold", color="black", zorder=10, bbox=_BOX)
        if text:
            ax.annotate(text, xy=(1, 0.5), xycoords=t, xytext=(4, 0),
                        textcoords="offset points", ha="left", va="center", fontsize=5.5,
                        color="black", bbox=_BOX, zorder=10)
    return fig
