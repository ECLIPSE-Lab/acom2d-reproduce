"""Fig. 4 of the paper: harmonic ACOM of a bent Sb2Se3 film (section 3.4).

This module holds the Sb2Se3 pipeline of the paper in a few functions. It
uses only scatterem 0.6.0 and NumPy. The step scripts of the paper are not
public; they are available from the authors on request. The functions follow
these scripts:

- ``step1_detect_peaks.py``: :func:`detect_from_raw`
- ``step2_calibrate.py``: :func:`calibrate`
- ``step3_scatterem.py`` (0.25 deg path, and the 1 deg path with Eq. (7)):
  :func:`run_acom`
- ``step3d_pointprocess.py`` (joint refinement): :func:`run_joint`
- ``step6_compare.py`` (one yardstick for every code): :func:`common_set`
- ``step7_repeat.py``, ``step9_precision.py``, ``step24_crop.py``:
  :func:`crop_stats`
- ``step8_bending.py``: :func:`bending`
- ``sb2se3_numbers.py``: :func:`numbers`
- ``fig_sb2se3.py``: :func:`figure`

The py4DSTEM and pyxem runs (steps 4 and 5) are in ``comparison/`` of this
repository. This module loads their deposited outputs.

All parameters are module constants with the values of the paper. The
structure (Pnma, ICSD 30973) is built from its cell and atom positions in
code. Nothing reads a CIF file.

A scan is ``"ef"`` (20 eV energy filter) or ``"noef"`` (no filter). Both
scans are 320 x 320 positions at 15 nm step over the same area.
"""

from __future__ import annotations

import json
import time
from collections import deque

import numpy as np
import torch

from .data import fetch

# ----------------------------------------------------------------- constants
ENERGY_EV = 200e3
POINT_GROUP = "mmm"
SCAN_SHAPE = (320, 320)
STEP_NM = 15.0
SCANS = ("ef", "noef")
RAW_MASTER = {
    "ef": "Sb2Se3_320@15nm_20kHz_Y0p7_EF20eV_master.h5",
    "noef": "Sb2Se3_320@15nm_20kHz_Y0p7_noEF_master.h5",
}
PRECESSION_DEG = 0.7
N_PRECESSION = 12

# Sb2Se3, Pnma, ICSD 30973: cell (A) and the five 4c sites (x, y, z).
CELL = (11.7938, 3.9858, 11.6478)
SITES = (  # (Z, x, y, z)
    (51, 0.03036, 0.25, 0.32789),  # Sb1
    (51, 0.14745, 0.75, 0.03965),  # Sb2
    (34, 0.0536, 0.25, 0.8713),  # Se1
    (34, 0.1289, 0.75, 0.4447),  # Se2
    (34, 0.2141, 0.25, 0.19486),  # Se3
)

# Peak detection (step 1)
DISK_R = 2.2  # px, half-maximum radius of the direct beam
DETECT = dict(disk_r=DISK_R, background="radial", bg_sigma=4.0, exclude_r=7.0, min_peaks=4)
PREVIEW_THRESHOLDS = (20.0, 40.0, 50.0, 60.0, 70.0, 80.0, 100.0)
DETECT_BLOCK = 2048

# Calibration (step 2)
MIN_PEAKS = 4
Q_MAX = 1.6  # 1/A
PLAN_SHELLS = {"shells": "grid", "shell_tol": 0.01}
CAL_N_SUB = 2000
CAL_PLAN = dict(zone_step_deg=2.0, delta=0.02, sigma_s=0.04, omega=0.5, **PLAN_SHELLS)
TOL = 0.012  # 1/A, measured-to-predicted match radius
S_CUT = 0.05  # 1/A, excitation error cut of the predicted reflections
DK_GRID = np.round(np.arange(0.0156, 0.01725, 0.0001), 5)
N_AFFINE_ITER = 25
N_BOOT = 200

# Matching (step 3). The library's grid search (step 3, 1 deg run, 512
# patterns, seed 0) selected these (delta, sigma_s, omega) per scan.
PLAN_PARAMS = {
    "ef": {"delta": 0.01, "sigma_s": 0.12, "omega": 0.25},
    "noef": {"delta": 0.01, "sigma_s": 0.04, "omega": 0.25},
}
ZONE_STEP = 0.25  # deg, the grid of Fig. 4
ZONE_STEP_REFINE = 1.0  # deg, the grid of the refined variants
NUM_MATCHES = 3
REFINE_CHUNK = 256

# Joint point-process refinement (step 3d)
PP_FIT_SUBSAMPLE = 512
PP_FIT_SEED = 0
PP_ZONE_STEP = 5.0

# Comparison (steps 6, 7, 9, 24)
STRIDE = 2  # py4DSTEM and pyxem ran on every second position
N_VOTE = 2000
MIN_EXPLAINED = 0.2
CROP_GRID = (slice(6, 106), slice(26, 126))  # stride-2 grid rows, cols (3 um)
CROP_FULL = (slice(6 * STRIDE, 106 * STRIDE), slice(26 * STRIDE, 126 * STRIDE))
PREC_METHODS = ("scatterem_coarse_z0p25", "scatterem_coarse", "py4dstem_matched",
                "scatterem_mixture_plan", "pyxem", "scatterem_pp", "scatterem_pp_z0p25")

SUBSET_ANGLE_TOL = 0.02  # deg, ef/noef angle statistics of a subset run (see check_subset)

# Bending (step 8)
JOIN_DEG = 2.0
MIN_GRAIN = 200
N_MEDOID = 300
AXIS_MIN_DEG = 1.0

# Codes whose orientations the notebook does not compute: the other codes
# (py4DSTEM, pyxem) and the scatterem refinements that take hours.
LOADED = {
    "py4dstem_matched": "reference/{s}_orientations_py4dstem_matched_cuda.npz",
    "pyxem": "reference/{s}_orientations_pyxem.npz",
    "scatterem_refined": "reference/{s}_orientations_scatterem.npz",
    "scatterem_pp": "reference/{s}_orientations_scatterem_pp.npz",
}

_PLANS: dict = {}  # plan cache: (scan, zone step, device) -> plan


# ----------------------------------------------------------------- helpers
def wavelength(ev: float = ENERGY_EV) -> float:
    """Relativistic electron wavelength in Angstrom."""
    return 12.2643 / np.sqrt(ev * (1 + 0.97848e-6 * ev))


def structure() -> dict:
    """The 20 atoms of the Pnma cell from the five 4c sites.

    The four 4c positions come in the order of the paper's expanded CIF:
    (x+1/2, y, 1/2-z), (x, y, z), (1/2-x, y+1/2, z+1/2), (-x, y+1/2, -z).
    """
    frac, Z = [], []
    for z_, x, y, z in SITES:
        for p in ((x + 0.5, y, 0.5 - z), (x, y, z), (0.5 - x, y + 0.5, z + 0.5),
                  (-x, y + 0.5, -z)):
            frac.append(np.mod(p, 1.0))
            Z.append(z_)
    order = np.argsort(-np.asarray(Z), kind="stable")  # Sb first, as the CIF
    return {"frac": np.asarray(frac)[order], "Z": np.asarray(Z)[order],
            "cell": np.asarray(CELL)}


def phase(q_max: float = Q_MAX, device=None):
    """scatterem PhaseTable of Sb2Se3 at 200 kV out to ``q_max`` (1/A)."""
    from scatterem.simulation.builders.lattice import structure_from_arrays
    from scatterem.simulation.kinematic.phases import make_phase

    s = structure()
    st = structure_from_arrays(s["frac"], s["Z"], s["cell"], title="Sb2Se3 Pnma")
    return make_phase(st, eV=ENERGY_EV, q_max=q_max, name="Sb2Se3", device=device)


def _sync(dev: str) -> None:
    if str(dev).startswith("cuda"):
        torch.cuda.synchronize()


def _arrays(tab) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(idx, qdet float64, intensity) of a host BraggPeakTable."""
    return (tab.scan_index_per_peak().cpu().numpy(),
            tab.qdet.cpu().numpy().astype(np.float64), tab.intensity.cpu().numpy())


def _table(idx, q, inten, scan_shape):
    from scatterem.data.sparse_bragg import BraggPeakTable

    return BraggPeakTable.from_peak_list(
        torch.from_numpy(np.asarray(idx, np.int64)),
        torch.from_numpy(np.asarray(q, np.float32)),
        torch.from_numpy(np.asarray(inten, np.float32)), scan_shape=tuple(scan_shape))


def _sub_table(idx, q, inten, n_all, sel):
    """Table of the positions ``sel`` only, scan shape (1, len(sel))."""
    remap = np.full(n_all, -1)
    remap[sel] = np.arange(len(sel))
    keep = remap[idx] >= 0
    return _table(remap[idx[keep]], q[keep], inten[keep], (1, len(sel)))


def calibrated(peaks, calibration: dict):
    """Peaks in 1/A: the detector offsets (px) times the 2 x 2 affine map."""
    idx, px, inten = _arrays(peaks)
    A = np.asarray(calibration["affine_A"], np.float64)
    return _table(idx, (px @ A.T).astype(np.float32), inten, peaks.scan_shape)


def counts_of(peaks) -> np.ndarray:
    return peaks.offsets.diff().cpu().numpy()


def strided_positions(scan_shape=SCAN_SHAPE, stride: int = STRIDE) -> np.ndarray:
    ny, nx = scan_shape
    yy, xx = np.mgrid[0:ny:stride, 0:nx:stride]
    return (yy * nx + xx).ravel()


def common_positions(peaks) -> np.ndarray:
    """The common set: stride-2 positions with >= 4 peaks (what every code ran on)."""
    sel = strided_positions(peaks.scan_shape)
    return sel[counts_of(peaks)[sel] >= MIN_PEAKS]


def crop_grid_positions(grid_rows: tuple[int, int] = (0, 100)) -> np.ndarray:
    """Flat indices of the stride-2 grid points of the crop, crop grid rows
    ``grid_rows[0]`` to ``grid_rows[1] - 1`` (the CPU subset)."""
    nx = SCAN_SHAPE[1]
    rows = np.arange(CROP_GRID[0].start, CROP_GRID[0].stop)[slice(*grid_rows)]
    cols = np.arange(CROP_GRID[1].start, CROP_GRID[1].stop)
    return (STRIDE * rows[:, None] * nx + STRIDE * cols[None, :]).ravel()


def crop_positions(scan_shape=SCAN_SHAPE) -> np.ndarray:
    """Flat indices of every position of the 3 um crop of Fig. 4 (raster order)."""
    ny, nx = scan_shape
    rows = np.arange(ny)[CROP_FULL[0]]
    cols = np.arange(nx)[CROP_FULL[1]]
    return (rows[:, None] * nx + cols[None, :]).ravel()


def in_crop(sel: np.ndarray, nx: int = SCAN_SHAPE[1]) -> np.ndarray:
    r, c = sel // nx // STRIDE, (sel % nx) // STRIDE
    rs, cs = CROP_GRID
    return (r >= rs.start) & (r < rs.stop) & (c >= cs.start) & (c < cs.stop)


# ----------------------------------------------------------------- input
def load_peaks(scan: str):
    """The deposited peak list of ``scan`` as a BraggPeakTable in detector px.

    ``qdet`` holds the (row, col) offsets from each pattern's own direct beam
    in pixels. :func:`calibrated` converts them to 1/A.
    """
    p = np.load(fetch(f"sb2se3/peaks/{scan}_peaks_px.npz"))
    return _table(p["idx"], p["offset_px"], p["intensity"], tuple(int(v) for v in p["scan_shape"]))


def load_calibration(scan: str) -> dict:
    """The deposited calibration (step 2) of ``scan``."""
    return json.loads(fetch(f"sb2se3/peaks/{scan}_calibration.json").read_text())


def load_virtual(scan: str) -> dict:
    """Deposited virtual bright-field and annular dark-field images."""
    d = np.load(fetch(f"sb2se3/peaks/{scan}_virtual.npz"))
    return {k: d[k] for k in d.files}


def peaks_median(peaks) -> float:
    """Median number of peaks of the patterns with >= 4 peaks."""
    n = counts_of(peaks)
    return float(np.median(n[n >= MIN_PEAKS]))


# ----------------------------------------------------------------- step 1
def raw_paths(scan: str) -> dict:
    """Download the master and data file of one raw ARINA scan (about 1.7 GB)."""
    stem = RAW_MASTER[scan].removesuffix("_master.h5")
    master = fetch(f"sb2se3/raw/{RAW_MASTER[scan]}")
    data = fetch(f"sb2se3/raw/{stem}_data_000001.h5")
    return {"master": master, "data": data}


def read_raw(scan: str):
    """Yield (first frame, frames as uint16 (B, 192, 192)) of a raw ARINA scan.

    Minimal reader (h5py + hdf5plugin): the data file holds the frames as
    ``entry/data/data`` in raster order, compressed with bitshuffle-LZ4.
    scatterem 0.6.0 has no reader for this format. Also returns the detector
    pixel mask of the master file via :func:`raw_pixel_mask`.
    """
    import h5py
    import hdf5plugin  # noqa: F401  registers bitshuffle-LZ4

    paths = raw_paths(scan)
    with h5py.File(paths["data"], "r") as f:
        d = f["entry/data/data"]
        n = SCAN_SHAPE[0] * SCAN_SHAPE[1]
        if d.shape[0] != n:
            raise ValueError(f"{scan}: {d.shape[0]} frames, expected {n}")
        for lo in range(0, n, DETECT_BLOCK):
            yield lo, d[lo: lo + DETECT_BLOCK]


def raw_pixel_mask(scan: str) -> np.ndarray:
    """Detector pixels flagged in the master file (True = zero this pixel)."""
    import h5py
    import hdf5plugin  # noqa: F401

    with h5py.File(raw_paths(scan)["master"], "r") as f:
        return f["entry/instrument/detector/detectorSpecific/pixel_mask"][()] != 0


def _direct_beam_centres(b, yy, xx, r_win: float, n_iter: int = 3):
    flat = b.flatten(1).argmax(1)
    c = torch.stack([(flat // b.shape[-1]).float(), (flat % b.shape[-1]).float()], 1)
    for _ in range(n_iter):
        win = ((yy - c[:, :1, None]) ** 2 + (xx - c[:, 1:, None]) ** 2) <= r_win**2
        wb = b * win
        tot = wb.sum((-2, -1)).clamp_min(1e-6)
        c = torch.stack([(wb * yy).sum((-2, -1)) / tot, (wb * xx).sum((-2, -1)) / tot], 1)
    return c


def _radial_background(b, yy, xx):
    """Each pattern's azimuthal mean about its own direct beam, as an image."""
    c = _direct_beam_centres(b, yy, xx, r_win=2 * DISK_R + 1)
    r = torch.sqrt((yy[None] - c[:, :1, None]) ** 2 + (xx[None] - c[:, 1:, None]) ** 2)
    ri = r.round().long()
    n_r = int(ri.max().item()) + 2
    i0 = r.floor().long()
    t = r - i0
    out = torch.zeros_like(b)
    for k in range(b.shape[0]):
        s_ = torch.bincount(ri[k].flatten(), b[k].flatten(), minlength=n_r)
        n_ = torch.bincount(ri[k].flatten(), minlength=n_r).clamp_min(1)
        prof = s_ / n_
        out[k] = prof[i0[k]] * (1 - t[k]) + prof[(i0[k] + 1).clamp_max(n_r - 1)] * t[k]
    return out


def _detect_block(b, yy, xx, tpl):
    from scatterem.reconstruction.crystallography.bragg_detect import detect_peaks_batch

    c = _direct_beam_centres(b, yy, xx, r_win=2 * DISK_R + 1)
    keep = ((yy[None] - c[:, :1, None]) ** 2
            + (xx[None] - c[:, 1:, None]) ** 2) > DETECT["exclude_r"] ** 2
    hp = (b - _radial_background(b, yy, xx)) * keep
    pi, pos, inten = detect_peaks_batch(hp, tpl, threshold_rel=1e-6, max_peaks=4000)
    return c, pi, pos, inten


def _smooth_centre_map(centres, ny, nx, deg=3, tol_px=2.0, n_iter=5):
    yy, xx = np.mgrid[:ny, :nx]
    u, v = (yy.ravel() / ny - 0.5), (xx.ravel() / nx - 0.5)
    A = np.stack([u**i * v**j for i in range(deg + 1) for j in range(deg + 1 - i)], 1)
    inl = np.ones(len(u), bool)
    for _ in range(n_iter):
        coef, *_ = np.linalg.lstsq(A[inl], centres[inl], rcond=None)
        fit = A @ coef
        inl = np.linalg.norm(centres - fit, axis=1) <= tol_px
    return fit, ~inl


def detect_from_raw(scan: str, device: str, *, info: dict | None = None):
    """Repeat the peak detection of step 1 on the raw ARINA scan.

    1. Choose the threshold on 4096 random patterns: the lowest threshold of
       ``PREVIEW_THRESHOLDS`` with < 1 false peak per pattern on a Poisson
       noise control (each pattern's azimuthal mean, Bragg peaks removed).
    2. Detect the peaks of every pattern with that threshold.
    3. Replace direct-beam centres more than 2 px from a smooth fit.

    Returns a BraggPeakTable in detector px, as :func:`load_peaks`. If
    ``info`` is a dict, it receives the threshold, the virtual images and
    the timings.
    """
    from scatterem.reconstruction.crystallography.bragg_detect import disk_template

    t_start = time.time()
    ny, nx = SCAN_SHAPE
    n = ny * nx
    dev = device
    keep_px = torch.from_numpy(~raw_pixel_mask(scan)).to(dev).float()
    tpl = disk_template(DISK_R).to(dev)
    h = w = int(keep_px.shape[0])
    yy, xx = torch.meshgrid(torch.arange(h, device=dev, dtype=torch.float32),
                            torch.arange(w, device=dev, dtype=torch.float32), indexing="ij")

    # 1. threshold from the noise control on a fixed random subsample
    rng = np.random.default_rng(0)
    sub = np.sort(rng.choice(n, min(4096, n), replace=False))
    import h5py
    import hdf5plugin  # noqa: F401

    with h5py.File(raw_paths(scan)["data"], "r") as f:
        frames = f["entry/data/data"][sub]  # h5py fancy index: sorted rows
    b = torch.from_numpy(frames.astype(np.float32)).to(dev) * keep_px
    _, pi, _, inten = _detect_block(b, yy, xx, tpl)
    g = torch.Generator(device=dev).manual_seed(0)
    ctrl = torch.poisson(_radial_background(b, yy, xx).clamp_min(0), g)
    _, pi_c, _, inten_c = _detect_block(ctrl, yy, xx, tpl)
    ok_t = []
    for t in PREVIEW_THRESHOLDS:
        nf = torch.bincount(pi_c[inten_c > t], minlength=len(sub)).cpu().numpy()
        if nf.mean() < 1.0:
            ok_t.append(t)
    thr = min(ok_t) if ok_t else max(PREVIEW_THRESHOLDS)
    del b, ctrl

    # 2. every pattern; also the mean pattern and virtual images
    idx, off, ints, centres = [], [], [], []
    mean = np.zeros((h, w))
    for lo, block in read_raw(scan):
        mean += block.sum(0, dtype=np.float64)
        b = torch.from_numpy(block.astype(np.float32)).to(dev) * keep_px
        c, pi, pos, inten = _detect_block(b, yy, xx, tpl)
        ok = inten > thr
        pi, pos, inten = pi[ok], pos[ok], inten[ok]
        idx.append((pi + lo).cpu().numpy())
        off.append((pos - c[pi]).cpu().numpy())
        ints.append(inten.cpu().numpy())
        centres.append(c.cpu().numpy())
    idx, off, ints, centres = map(np.concatenate, (idx, off, ints, centres))
    fitted, outlier = _smooth_centre_map(centres, ny, nx)
    new_c = np.where(outlier[:, None], fitted, centres)
    off = off + (centres - new_c)[idx]
    if info is not None:
        info.update({"threshold": thr, "centre_outliers_replaced": int(outlier.sum()),
                     "seconds": time.time() - t_start})
        info["virtual"] = _virtual_from_raw(scan, mean / n * keep_px.cpu().numpy())
    return _table(idx, off.astype(np.float32), ints.astype(np.float32), SCAN_SHAPE)


def _virtual_from_raw(scan: str, mean: np.ndarray) -> dict:
    """Virtual BF (r < 8 px) and ADF (r > 20 px) about the mean-pattern maximum."""
    keep_px = ~raw_pixel_mask(scan)
    c = np.unravel_index(np.argmax(mean), mean.shape)
    yy, xx = np.mgrid[: mean.shape[0], : mean.shape[1]]
    r = np.hypot(yy - c[0], xx - c[1])
    bf, adf = (r < 8) & keep_px, (r > 20) & keep_px
    vbf, vadf = np.zeros(SCAN_SHAPE[0] * SCAN_SHAPE[1]), np.zeros(SCAN_SHAPE[0] * SCAN_SHAPE[1])
    for lo, block in read_raw(scan):
        b = block.astype(np.float32)
        vbf[lo: lo + len(b)] = b[:, bf].sum(-1)
        vadf[lo: lo + len(b)] = b[:, adf].sum(-1)
    return {"vbf": vbf.reshape(SCAN_SHAPE), "vadf": vadf.reshape(SCAN_SHAPE),
            "centre_mean_dp": np.array(c)}


# ----------------------------------------------------------------- step 2
def _pairs(quats, idx, q_meas, px, ph, lam, dev, chunk=256):
    """Measured peaks within TOL of a predicted reflection of each match."""
    from scatterem.reconstruction.crystallography.acom.delta import _predicted_spots

    n = quats.shape[0]
    rows, pxs, qps = [], [], []
    frac = np.zeros(n)
    order = np.argsort(idx, kind="stable")
    idx, q_meas, px = idx[order], q_meas[order], px[order]
    starts = np.searchsorted(idx, np.arange(n + 1))
    for lo in range(0, n, chunk):
        hi = min(lo + chunk, n)
        pred, keep = _predicted_spots(quats[lo:hi].to(dev), ph, lam, S_CUT)
        for b in range(hi - lo):
            i = lo + b
            s0, s1 = starts[i], starts[i + 1]
            if s1 == s0:
                continue
            qm = torch.from_numpy(q_meas[s0:s1]).to(dev, torch.float64)
            qp = pred[b][keep[b]]
            if qp.numel() == 0:
                continue
            d = torch.cdist(qm, qp)
            dmin, j = d.min(1)
            hit = (dmin < TOL).cpu().numpy()
            frac[i] = hit.mean()
            if hit.any():
                rows.append(np.full(hit.sum(), i))
                pxs.append(px[s0:s1][hit])
                qps.append(qp[j[torch.from_numpy(hit).to(dev)]].cpu().numpy())
    if not rows:
        return np.zeros(0, int), np.zeros((0, 2)), np.zeros((0, 2)), frac
    return np.concatenate(rows), np.concatenate(pxs), np.concatenate(qps), frac


def _match1(plan, idx, q, inten, n):
    from scatterem.reconstruction.crystallography.acom import match_orientations

    tab = _table(idx, q, inten, (1, n)).to(plan.coeffs.device)
    res = match_orientations(tab, [plan], num_matches=1, pattern_chunk_size=512,
                             zone_chunk_size=64)
    return res.quats[:, 0].detach()


def _fit_affine(px, qp):
    """Least-squares 2 x 2 map with qp = A px; its rotation is dropped."""
    X, *_ = np.linalg.lstsq(px, qp, rcond=None)
    A = X.T
    u, sv, vt = np.linalg.svd(A)
    dk = float(sv.mean())
    ell = float((sv[0] - sv[1]) / (sv[0] + sv[1]))
    axis_deg = float(np.degrees(np.arctan2(vt[0, 0], vt[0, 1])) % 180.0)
    rot = u @ vt
    rot_deg = float(np.degrees(np.arctan2(rot[1, 0], rot[0, 0])))
    S = vt.T @ np.diag(sv) @ vt
    return S, {"dk": dk, "ellipticity": ell, "major_axis_deg": axis_deg,
               "rotation_deg_dropped": rot_deg, "singular_values": sv.tolist()}


def calibrate(peaks, device: str) -> dict:
    """Fit dk and the ellipticity from indexed patterns (step 2).

    1. Match 2000 random patterns (seed 0) with a 2 deg plan at each dk of
       ``DK_GRID``. Keep the dk whose matches explain the most peaks.
    2. Fit a 2 x 2 affine map from (px, predicted q) pairs. Match again with
       that map. Repeat until dk changes by < 1e-5 (relative) and the
       ellipticity by < 1e-4.
    3. Bootstrap the final fit over patterns (200 resamples).
    """
    from scatterem.reconstruction.crystallography.acom import build_orientation_plan

    dev = device
    t0 = time.time()
    idx_all, px_all, inten_all = _arrays(peaks)
    n_all = int(np.prod(peaks.scan_shape))
    counts = np.bincount(idx_all, minlength=n_all)
    rng = np.random.default_rng(0)
    sub = np.sort(rng.choice(np.flatnonzero(counts >= MIN_PEAKS), CAL_N_SUB, replace=False))
    remap = np.full(n_all, -1)
    remap[sub] = np.arange(CAL_N_SUB)
    keep = remap[idx_all] >= 0
    idx = remap[idx_all[keep]]
    # the step-2 script reads offset_px (float32) and casts to float64
    px = px_all[keep]
    inten = inten_all[keep]

    lam = wavelength()
    ph = phase(Q_MAX, device=dev)
    plan = build_orientation_plan(ph, lam, point_group=POINT_GROUP,
                                  precession_deg=PRECESSION_DEG, n_precession=N_PRECESSION,
                                  **CAL_PLAN).to(dev)

    scan = []
    for dk in DK_GRID:
        q = px * dk
        quats = _match1(plan, idx, q, inten, CAL_N_SUB)
        _, _, _, frac = _pairs(quats, idx, q, px, ph, lam, dev)
        scan.append(float(frac.mean()))
    dk0 = float(DK_GRID[int(np.argmax(scan))])

    A = np.eye(2) * dk0
    iters = []
    for _ in range(N_AFFINE_ITER):
        if len(iters) >= 2 and (
            abs(iters[-1]["dk"] / iters[-2]["dk"] - 1) < 1e-5
            and abs(iters[-1]["ellipticity"] - iters[-2]["ellipticity"]) < 1e-4
        ):
            break
        q = px @ A.T
        quats = _match1(plan, idx, q, inten, CAL_N_SUB)
        row, ppx, qp, frac = _pairs(quats, idx, q, px, ph, lam, dev)
        A, dec = _fit_affine(ppx, qp)
        iters.append({**dec, "explained_before_fit": float(frac.mean()),
                      "n_pairs": int(len(row))})

    boot = []
    uniq = np.unique(row)
    for _ in range(N_BOOT):
        pick = rng.choice(uniq, len(uniq), replace=True)
        wgt = np.bincount(pick, minlength=CAL_N_SUB)[row]
        s = wgt > 0
        _, d = _fit_affine(ppx[s] * np.sqrt(wgt[s])[:, None], qp[s] * np.sqrt(wgt[s])[:, None])
        boot.append([d["dk"], d["ellipticity"], d["major_axis_deg"]])
    boot = np.asarray(boot)
    dk_std = float(boot[:, 0].std())
    return {
        "affine_A": A.tolist(), "dk": iters[-1]["dk"], "dk_bootstrap_std": dk_std,
        "dk_relative_uncertainty": dk_std / iters[-1]["dk"],
        "ellipticity": iters[-1]["ellipticity"],
        "ellipticity_bootstrap_std": float(boot[:, 1].std()),
        "major_axis_deg": iters[-1]["major_axis_deg"],
        "affine_converged": len(iters) < N_AFFINE_ITER,
        "coarse_scan": {"dk": DK_GRID.tolist(), "explained": scan, "best": dk0},
        "affine_iterations": iters, "seconds": time.time() - t0,
    }


# ----------------------------------------------------------------- step 3
def build_plan(scan: str, device: str, zone_step: float = ZONE_STEP):
    """Orientation plan of ``scan`` (cached per process).

    The 0.25 deg plan is built on the CPU, as in the paper run (its transient
    memory exceeds a 48 GB GPU), and the template bank then moves to
    ``device``. Coarser plans are built on ``device``.
    """
    from scatterem.reconstruction.crystallography.acom import build_orientation_plan

    key = (scan, float(zone_step), str(device))
    if key not in _PLANS:
        on_cpu = zone_step < 1.0
        pp = PLAN_PARAMS[scan]
        kw = dict(point_group=POINT_GROUP, zone_step_deg=zone_step, **pp, **PLAN_SHELLS,
                  precession_deg=PRECESSION_DEG, n_precession=N_PRECESSION)
        if on_cpu:
            if str(device) == "cpu":
                # One fine plan (11.6 GB) at a time in host memory: drop the
                # plan of the other scan before building this one.
                for k in [k for k in _PLANS if k[2] == "cpu" and k[1] < 1.0]:
                    del _PLANS[k]
            _PLANS[key] = _build_plan_chunked(phase(Q_MAX), wavelength(), **kw).to(device)
        else:
            _PLANS[key] = build_orientation_plan(phase(Q_MAX, device=device), wavelength(),
                                                 **kw).to(device)
    return _PLANS[key]


def _build_plan_chunked(ph, wl: float, *, zone_chunk: int = 2048, point_group: str,
                        zone_step_deg: float, delta: float, sigma_s: float, omega: float,
                        shells: str, shell_tol: float, precession_deg: float,
                        n_precession: int):
    """``build_orientation_plan`` of scatterem 0.6.0, built in chunks of zones.

    Each template depends on its own zone only, so the bank is the same as
    the one-call build (tests/test_sb2se3.py checks equality bit for bit). The
    one-call build holds the (Z, M, 3) beam-frame reflections and two copies
    of the (Z, S, K) bank at once: 40 GB peak for the 0.25 deg Sb2Se3 plan.
    In chunks, the peak is the 11.6 GB bank plus one chunk. The code repeats
    the body of ``scatterem/reconstruction/crystallography/acom/plan.py``
    (0.6.0) with the defaults ``n_gamma=360``, ``radial_power=1``,
    ``excitation_cutoff_q=None``.
    """
    from scatterem.reconstruction.crystallography.acom import plan as P

    n_gamma, radial_power, cutoff = 360, 1.0, float(delta)
    ops = P.laue_group(point_group)
    zones = P.fundamental_directions(ops, zone_step_deg)
    rots = P.zone_rotations(zones)
    g = ph.g.to(torch.float64)
    u2 = ph.U.abs().square().to(torch.float64)
    radii = g.norm(dim=1).float()
    q_shells, shell_index = P._make_shells(radii, shells, float(shell_tol), float(delta))
    n_harm = n_gamma // 2 + 1
    beam_dirs = P._precession_dirs(precession_deg, n_precession)
    model = P.TemplateModel(ph, wl, float(sigma_s), cutoff, omega, beam_dirs)
    coeffs = torch.empty(len(rots), len(q_shells), n_harm, dtype=torch.complex64)
    for lo in range(0, len(rots), zone_chunk):
        part = P._coefficient_bank(rots[lo:lo + zone_chunk], g, u2, shell_index, q_shells,
                                   device=torch.device("cpu"), model=model, delta=float(delta),
                                   radial_power=radial_power, n_harmonics=n_harm)
        coeffs[lo:lo + zone_chunk] = P._enveloped_and_normalized(part, q_shells, n_harm,
                                                                 float(delta))
    return P.OrientationPlan(
        zones=zones, rotations=rots, q_shells=q_shells, coeffs=coeffs, n_gamma=n_gamma,
        delta=float(delta), sigma_s=float(sigma_s), excitation_cutoff_q=cutoff, omega=omega,
        wavelength=wl, phase=ph, point_group=point_group, laue_ops=ops,
        precession_deg=precession_deg, beam_dirs=beam_dirs)


def _subset_index(subset, n: int) -> np.ndarray:
    if subset is None:
        return np.arange(n)
    if isinstance(subset, slice):
        return np.arange(n)[subset]
    return np.sort(np.asarray(subset, np.int64))


def run_acom(peaks, calibration: dict, device: str, *, grid_deg: float = ZONE_STEP,
             subset: slice | np.ndarray | None = None, scan: str | None = None,
             refine: bool = False) -> dict:
    """Harmonic ACOM of step 3 on the calibrated peaks.

    Matches every pattern of ``subset`` (flat scan indices; default: the
    whole scan) against the plan at ``grid_deg`` and keeps
    ``NUM_MATCHES`` = 3 matches. Patterns with < 4 peaks get zero
    quaternions. ``refine=True`` also refines slot 0 with Eq. (7)
    (``refine_orientations``; the 1 deg path of step 3, ~50 min per scan).

    Returns ``sel`` (flat indices), ``quats`` (len(sel), 3, 4), ``corr``,
    ``explained`` (yardstick of slot 0 at ``sel``), the timings and, with
    ``refine``, ``quats_refined0``.
    """
    from scatterem.reconstruction.crystallography.acom import (
        match_orientations,
        refine_orientations,
    )

    if scan is None:
        scan = calibration.get("scan")
    if scan not in PLAN_PARAMS:
        raise ValueError("pass scan='ef' or 'noef'")
    dev = device
    tab_cal = calibrated(peaks, calibration)
    idx, q, inten = _arrays(tab_cal)
    n = int(np.prod(peaks.scan_shape))
    counts = np.bincount(idx, minlength=n)
    sel = _subset_index(subset, n)

    t0 = time.time()
    plan = build_plan(scan, dev, grid_deg)
    _sync(dev)
    t_plan = time.time() - t0

    tab = (tab_cal if len(sel) == n else _sub_table(idx, q, inten, n, sel)).to(dev)
    _sync(dev)
    t0 = time.time()
    # The chunk sizes do not change the result (checked bit for bit on the CPU);
    # the GPU uses those of the paper run, the CPU larger zone chunks (faster).
    # 1024 zones keep the match transient near 1 GB (4096: 12.6 GB) and are
    # faster than 4096 on 4 cores (193 s against 259 s for 200 patterns).
    on_gpu = str(dev).startswith("cuda")
    res = match_orientations(tab, [plan], num_matches=NUM_MATCHES,
                             pattern_chunk_size=512 if on_gpu else 128,
                             zone_chunk_size=64 if on_gpu else 1024)
    _sync(dev)
    t_match = time.time() - t0
    quats = res.quats.detach().cpu().numpy().astype(np.float32)
    corr = res.corr.detach().cpu().numpy().astype(np.float32)
    low = counts[sel] < MIN_PEAKS
    quats[low] = 0.0
    out = {"scan": scan, "grid_deg": grid_deg, "sel": sel, "quats": quats, "corr": corr,
           "n_zones": int(plan.zones.shape[0]), "n_shells": int(plan.q_shells.numel()),
           "plan_seconds": t_plan, "match_seconds": t_match,
           "patterns_per_s": len(sel) / max(t_match, 1e-9), "device": str(dev)}
    if refine:
        t0 = time.time()
        q_ref = np.zeros((len(sel), 4), np.float32)
        for lo in range(0, len(sel), REFINE_CHUNK):
            part = np.arange(lo, min(lo + REFINE_CHUNK, len(sel)))
            qr, _ = refine_orientations(
                _sub_table(idx, q, inten, n, sel[part]).to(dev),
                torch.from_numpy(res.quats[part, 0].detach().cpu().numpy()).to(dev), plan)
            q_ref[part] = qr.detach().cpu().numpy()
        q_ref[low] = 0.0
        out["quats_refined0"] = q_ref
        out["refine_seconds"] = time.time() - t0
    t0 = time.time()
    out["explained"] = Yardstick(tab_cal, sel, dev).score(quats[:, 0])[0]
    out["score_seconds"] = time.time() - t0
    return out


def run_joint(peaks, calibration: dict, seeds: dict, device: str, *, scan: str) -> dict:
    """Joint point-process refinement (Eq. (8), step 3d) of the 1 deg matches.

    ``seeds`` is a :func:`run_acom` result at 1 deg on the whole scan. Only the
    common set (stride 2, >= 4 peaks) is refined, as in the paper run. This
    takes about 1.6 h per scan on one GPU.
    """
    import dataclasses

    from scatterem.reconstruction.crystallography.acom import (
        build_orientation_plan,
        fit_detection_model,
        refine_orientations_pointprocess,
    )
    from scatterem.reconstruction.crystallography.acom.pointprocess import _WIDTH_FLOOR

    dev = device
    tab_cal = calibrated(peaks, calibration)
    idx, q, inten = _arrays(tab_cal)
    n = int(np.prod(peaks.scan_shape))
    keep = common_positions(peaks)
    pos = {int(s): i for i, s in enumerate(seeds["sel"])}
    q_seed = torch.from_numpy(seeds["quats"][[pos[int(s)] for s in keep]]).to(dev)
    plan = build_orientation_plan(
        phase(Q_MAX, device=dev), wavelength(), point_group=POINT_GROUP,
        zone_step_deg=PP_ZONE_STEP, **PLAN_PARAMS[scan], **PLAN_SHELLS,
        precession_deg=PRECESSION_DEG, n_precession=N_PRECESSION).to(dev)
    shells = torch.sort(plan.q_shells.double().flatten()).values
    half_gap = 0.5 * float(shells.diff().min())
    table = _sub_table(idx, q, inten, n, keep).to(dev)
    t0 = time.time()
    sq = None
    try:
        det = fit_detection_model(table, q_seed, plan, subsample=PP_FIT_SUBSAMPLE,
                                  seed=PP_FIT_SEED)
    except ValueError as err:
        if "sigma_q" not in str(err):
            raise
        sq = 0.99 * half_gap
        det = fit_detection_model(table, q_seed, plan, sigma_q=sq,
                                  subsample=PP_FIT_SUBSAMPLE, seed=PP_FIT_SEED)
    if det.sigma_s is not None and det.sigma_s < _WIDTH_FLOOR <= det.sigma_s * (1 + 1e-6):
        det = dataclasses.replace(det, sigma_s=_WIDTH_FLOOR)
    res = refine_orientations_pointprocess(table, q_seed, plan, detection=det, sigma_q=sq)
    _sync(dev)
    return {"sel": keep, "quats": res.quats.detach().cpu().numpy().astype(np.float32),
            "seconds": time.time() - t0}


# ----------------------------------------------------------------- step 6
def _rotation_ops():
    from scatterem.crystal.symmetry import laue_group

    return laue_group(POINT_GROUP)


def to_mat(q: np.ndarray) -> np.ndarray:
    from scatterem.rotation.quaternion import to_matrix

    return to_matrix(torch.from_numpy(np.asarray(q, np.float64))).numpy()


def to_quat(m: np.ndarray) -> np.ndarray:
    from scatterem.rotation.quaternion import from_matrix

    return from_matrix(torch.from_numpy(np.ascontiguousarray(m))).numpy()


class Yardstick:
    """Explained fraction and recall of orientations (step 6).

    Explained fraction: measured peaks within ``TOL`` of a reflection with
    excitation error < ``S_CUT`` predicted by the orientation. Recall:
    predicted reflections inside the measured q range with a measured peak
    within ``TOL``. ``tab`` holds the calibrated peaks of the whole scan.
    """

    def __init__(self, tab, sel: np.ndarray, dev: str):
        self.dev = dev
        self.lam = wavelength()
        self.phase = phase(Q_MAX, device=dev)
        idx, q, _ = _arrays(tab)
        q = q.astype(np.float32).astype(np.float64)
        self.idx_s, self.q_s = idx, q  # already sorted by scan index
        self.starts = np.searchsorted(self.idx_s, sel, "left")
        self.stops = np.searchsorted(self.idx_s, sel, "right")
        nq = np.linalg.norm(tab.qdet.cpu().numpy(), axis=1)
        self.q_hi, self.q_lo = float(nq.max()), float(nq.min())

    def score(self, quats: np.ndarray, rows: np.ndarray | None = None, chunk: int = 256):
        from scatterem.reconstruction.crystallography.acom.delta import _predicted_spots

        rows = np.arange(len(self.starts)) if rows is None else rows
        expl = np.full(len(rows), np.nan)
        rec = np.full(len(rows), np.nan)
        for lo in range(0, len(rows), chunk):
            r = rows[lo: lo + chunk]
            q = torch.from_numpy(np.asarray(quats[lo: lo + chunk], np.float64)).to(self.dev)
            ok = (torch.linalg.norm(q, dim=1) > 0.5).cpu().numpy()
            pred, keep = _predicted_spots(q, self.phase, self.lam, S_CUT)
            pn = pred.norm(dim=-1)
            keep = keep & (pn >= self.q_lo) & (pn <= self.q_hi)
            for b, i in enumerate(r):
                if not ok[b]:
                    continue
                qm = torch.from_numpy(self.q_s[self.starts[i]: self.stops[i]]).to(self.dev)
                qp = pred[b][keep[b]]
                if qm.numel() == 0 or qp.numel() == 0:
                    continue
                d = torch.cdist(qm, qp)
                expl[lo + b] = float((d.min(1).values < TOL).double().mean())
                rec[lo + b] = float((d.min(0).values < TOL).double().mean())
        return expl, rec


def _frames() -> dict[str, np.ndarray]:
    out = {}
    for name, g in {"I": [[1, 0], [0, 1]], "Rz90": [[0, -1], [1, 0]],
                    "Rz180": [[-1, 0], [0, -1]], "Rz270": [[0, 1], [-1, 0]],
                    "swap": [[0, 1], [1, 0]], "antiswap": [[0, -1], [-1, 0]],
                    "flip_y": [[-1, 0], [0, 1]], "flip_x": [[1, 0], [0, -1]]}.items():
        f = np.eye(3)
        f[:2, :2] = g
        f[2, 2] = np.linalg.det(f[:2, :2])
        out[name] = f
    return out


def _candidates(mats: np.ndarray) -> dict[str, np.ndarray]:
    at = np.swapaxes(mats, -1, -2)
    out = {}
    for fn, f in _frames().items():
        out[f"{fn} A"] = f @ mats
        out[f"{fn} A^T"] = f @ at
    return out


def load_reference(scan: str, names=tuple(LOADED)) -> dict:
    """Orientations the notebook loads instead of computing them.

    py4DSTEM and pyxem are other codes (rotation matrices or quaternions in
    their own frames, on the common set). ``scatterem_refined`` (Eq. (7)) and
    ``scatterem_pp`` (Eq. (8), joint) are the scatterem 0.6.0 re-run results
    of the deposit. Returns name -> (kind, sel, array).
    """
    out = {}
    for name in names:
        d = np.load(fetch("sb2se3/" + LOADED[name].format(s=scan)))
        if name.startswith("py4dstem"):
            out[name] = ("matrix", d["sel"], d["matrix"][:, 0])
        elif name == "pyxem":
            out[name] = ("matrix", d["sel"], to_mat(d["quat"]))
        elif name == "scatterem_refined":
            out[name] = ("quat", None, d["quats_refined0"])
        else:  # scatterem_pp: slot 0 of K, zero outside the common set
            out[name] = ("quat", None, d["quats"][:, 0])
    return out


def load_reference_z0p25(scan: str) -> np.ndarray:
    """The deposited 0.6.0 matches at 0.25 deg, (N, 3, 4)."""
    return np.load(fetch(f"sb2se3/reference/{scan}_orientations_scatterem_z0p25.npz"))["quats"]


def common_set(peaks, calibration: dict, acom: dict, reference: dict, device: str) -> dict:
    """Every code's orientations on the common set, in scatterem's convention.

    The own 0.25 deg run is ``scatterem_coarse_z0p25``. A 1 deg run in
    ``acom["refined"]`` (optional) gives ``scatterem_refined``, a joint run
    in ``acom["joint"]`` gives ``scatterem_pp``; otherwise these come from
    ``reference``. For py4DSTEM and pyxem, the frame transform (16
    candidates) with the best explained fraction on 2000 patterns wins.

    Returns ``sel`` and, per name, ``quats`` and ``explained``, plus
    ``source`` (``"run"`` or ``"loaded"``) and ``conventions``.
    """
    dev = device
    tab = calibrated(peaks, calibration)
    sel = common_positions(peaks)
    sub = acom["sel"]
    have = np.isin(sel, sub)
    if not have.all():  # a subset run: score the common positions inside it
        sel = sel[have]
    ys = Yardstick(tab, sel, dev)
    rng = np.random.default_rng(0)
    vote_rows = np.sort(rng.choice(len(sel), min(N_VOTE, len(sel)), replace=False))
    pos = np.searchsorted(sub, sel)

    raw, source = {}, {}
    raw["scatterem_coarse_z0p25"] = ("quat", acom["quats"][pos, 0])
    source["scatterem_coarse_z0p25"] = "run"
    for name, (kind, rsel, arr) in reference.items():
        if kind == "quat":
            raw[name] = ("quat", arr[sel])
            source[name] = "loaded"
        else:
            p = {int(s): i for i, s in enumerate(rsel)}
            take = np.array([p.get(int(s), -1) for s in sel])
            m = np.zeros((len(sel), 3, 3))
            m[take >= 0] = arr[take[take >= 0]]
            raw[name] = ("matrix", m)
            source[name] = "loaded"
    for name, key in (("scatterem_refined", "refined"), ("scatterem_pp", "joint")):
        r = acom.get(key)
        if r is None:
            continue
        p = {int(s): i for i, s in enumerate(r["sel"])}
        q = np.zeros((len(sel), 4))
        take = np.array([p.get(int(s), -1) for s in sel])
        arr = r["quats_refined0"] if key == "refined" else r["quats"][:, 0]
        q[take >= 0] = arr[take[take >= 0]]
        raw[name] = ("quat", q)
        source[name] = "run"

    quats, conv = {}, {}
    for name, (kind, arr) in raw.items():
        if kind == "quat":
            quats[name] = np.asarray(arr, np.float64)
            continue
        valid = np.abs(np.linalg.det(arr)) > 0.5
        scores = {}
        for lab, cm in _candidates(arr[vote_rows]).items():
            qq = np.zeros((len(vote_rows), 4))
            v = valid[vote_rows]
            qq[v] = to_quat(cm[v])
            e, _ = ys.score(qq, vote_rows)
            scores[lab] = float(np.nanmean(e))
        best = max(scores, key=scores.get)
        cm = _candidates(arr)[best]
        qq = np.zeros((len(sel), 4))
        qq[valid] = to_quat(cm[valid])
        quats[name] = qq
        conv[name] = {"transform": best, "vote_explained": scores[best]}
    expl = {}
    for name, q in quats.items():
        if name == "scatterem_coarse_z0p25":
            expl[name] = acom["explained"][pos]
        else:
            expl[name] = ys.score(q)[0]
    return {"sel": sel, "quats": quats, "explained": expl, "source": source,
            "conventions": conv, "subset": not have.all()}


# ----------------------------------------------------------------- steps 7, 9, 24
class Misori:
    """Symmetry-reduced misorientation angle and axis between rotation matrices."""

    def __init__(self):
        self.ops = _rotation_ops().double().numpy()

    def reduce(self, Ra: np.ndarray, Rb: np.ndarray):
        base = np.einsum("...ji,...jk->...ik", Ra, Rb)
        best_ang = np.full(base.shape[:-2], np.inf)
        best_ax = np.zeros(base.shape[:-2] + (3,))
        for S in self.ops:
            M = base @ S
            tr = np.clip((np.trace(M, axis1=-2, axis2=-1) - 1) / 2, -1, 1)
            ang = np.degrees(np.arccos(tr))
            ax = np.stack([M[..., 2, 1] - M[..., 1, 2], M[..., 0, 2] - M[..., 2, 0],
                           M[..., 1, 0] - M[..., 0, 1]], -1)
            ax /= np.linalg.norm(ax, axis=-1, keepdims=True).clip(1e-12)
            better = ang < best_ang
            best_ang = np.where(better, ang, best_ang)
            best_ax = np.where(better[..., None], ax, best_ax)
        return best_ang, best_ax


def misorientation_deg(qa: np.ndarray, qb: np.ndarray) -> np.ndarray:
    """Symmetry-reduced (mmm) misorientation angle between quaternions, deg."""
    from scatterem.crystal.orientation import misorientation_deg_sym

    return misorientation_deg_sym(torch.from_numpy(np.asarray(qa)).float(),
                                  torch.from_numpy(np.asarray(qb)).float(),
                                  _rotation_ops()).numpy()


def register(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Integer shift s with b(r + s) ~ a(r), by phase correlation (step 7)."""
    fa = np.fft.fft2(a - a.mean())
    fb = np.fft.fft2(b - b.mean())
    x = fa.conj() * fb
    c = np.fft.ifft2(x / np.abs(x).clip(1e-12)).real
    k = np.unravel_index(np.argmax(c), c.shape)
    return np.array([k[0] if k[0] <= a.shape[0] // 2 else k[0] - a.shape[0],
                     k[1] if k[1] <= a.shape[1] // 2 else k[1] - a.shape[1]])


def crop_stats(ef_common: dict, noef_common: dict, *, positions: np.ndarray | None = None) -> dict:
    """Steps 6, 7 and 9 on the crop of Fig. 4 (step 24).

    Per code: mean explained fraction on each scan, the ef/noef
    misorientation (pairing by scan index; the registration shift is zero),
    and the in-plane / tilt split at positions explained >= 0.2 in both
    scans. ``positions`` restricts everything further (a subset run).
    """
    E, N = ef_common, noef_common
    both, ie, in_ = np.intersect1d(E["sel"], N["sel"], return_indices=True)
    if positions is None:
        ce, cn, cb = in_crop(E["sel"]), in_crop(N["sel"]), in_crop(both)
    else:
        ce = in_crop(E["sel"]) & np.isin(E["sel"], positions)
        cn = in_crop(N["sel"]) & np.isin(N["sel"], positions)
        cb = in_crop(both) & np.isin(both, positions)
    mo = Misori()
    out = {"n_positions": {"ef": int(ce.sum()), "noef": int(cn.sum()), "both": int(cb.sum())},
           "methods": {}}
    for name in [n for n in E["quats"] if n in N["quats"]]:
        res = {"explained_mean": {"ef": float(np.nanmean(E["explained"][name][ce])),
                                  "noef": float(np.nanmean(N["explained"][name][cn]))}}
        qa, qb = E["quats"][name][ie][cb], N["quats"][name][in_][cb]
        ok = (np.linalg.norm(qa, axis=1) > 0.5) & (np.linalg.norm(qb, axis=1) > 0.5)
        d = misorientation_deg(qa[ok], qb[ok])
        res["repeat"] = {"n": int(d.size), "median_deg": float(np.median(d)),
                         "frac_within_1deg": float((d <= 1).mean())}
        if name in PREC_METHODS:
            good = (ok & (E["explained"][name][ie][cb] >= MIN_EXPLAINED)
                    & (N["explained"][name][in_][cb] >= MIN_EXPLAINED))
            Ra, Rb = to_mat(qa[good]), to_mat(qb[good])
            ang, ax_c = mo.reduce(Ra, Rb)
            ax_s = np.einsum("nij,nj->ni", Ra, ax_c)
            parts = {"in_plane": np.abs(ang * ax_s[:, 2]),
                     "tilt": ang * np.linalg.norm(ax_s[:, :2], axis=1)}
            res["precision"] = {"n": int(good.sum()), **{
                k: {"median_deg": float(np.median(v)), "p75_deg": float(np.percentile(v, 75))}
                for k, v in parts.items()}}
        out["methods"][name] = res
    return out


# ----------------------------------------------------------------- step 8
def _segment(R: np.ndarray, valid: np.ndarray, mo: Misori) -> np.ndarray:
    ny, nx = valid.shape
    right = np.full((ny, nx), np.inf)
    down = np.full((ny, nx), np.inf)
    right[:, :-1] = mo.reduce(R[:, :-1], R[:, 1:])[0]
    down[:-1] = mo.reduce(R[:-1], R[1:])[0]
    lab = np.full((ny, nx), -1, int)
    k = 0
    for i0 in range(ny):
        for j0 in range(nx):
            if not valid[i0, j0] or lab[i0, j0] >= 0:
                continue
            lab[i0, j0] = k
            dq = deque([(i0, j0)])
            while dq:
                i, j = dq.popleft()
                for di, dj, ang in ((0, 1, right[i, j]), (1, 0, down[i, j]),
                                    (0, -1, right[i, j - 1] if j > 0 else np.inf),
                                    (-1, 0, down[i - 1, j] if i > 0 else np.inf)):
                    a, b = i + di, j + dj
                    if 0 <= a < ny and 0 <= b < nx and valid[a, b] and lab[a, b] < 0 \
                            and ang <= JOIN_DEG:
                        lab[a, b] = k
                        dq.append((a, b))
            k += 1
    sizes = np.bincount(lab[lab >= 0], minlength=k)
    keep = np.flatnonzero(sizes >= MIN_GRAIN)
    remap = np.full(k, -1)
    remap[keep] = np.arange(len(keep))
    return np.where(lab >= 0, remap[lab.clip(0)], -1)


def _axial_tensor(a: np.ndarray):
    T = a.T @ a / max(len(a), 1)
    w, v = np.linalg.eigh(T)
    return float(w[-1]), v[:, -1]


def _analyse(q: np.ndarray, counts: np.ndarray, mo: Misori, rng) -> dict:
    ny, nx = SCAN_SHAPE
    valid = (counts >= MIN_PEAKS) & (np.linalg.norm(q, axis=1) > 0.5)
    R = to_mat(np.where(valid[:, None], q, [1.0, 0, 0, 0])).reshape(ny, nx, 3, 3)
    valid = valid.reshape(ny, nx)
    lab = _segment(R, valid, mo)
    grod = np.full((ny, nx), np.nan)
    grains = []
    for g in range(lab.max() + 1):
        ii, jj = np.nonzero(lab == g)
        Rg = R[ii, jj]
        pick = rng.choice(len(Rg), min(N_MEDOID, len(Rg)), replace=False)
        cand = Rg[pick]
        tot = np.array([mo.reduce(np.broadcast_to(c, cand.shape), cand)[0].sum() for c in cand])
        Rref = cand[int(np.argmin(tot))]
        ang, ax_c = mo.reduce(np.broadcast_to(Rref, Rg.shape), Rg)
        grod[ii, jj] = ang
        ax_s = ax_c @ Rref.T
        m = ang > AXIS_MIN_DEG
        rec = {"grain": g, "n": int(len(Rg)), "n_axis": int(m.sum())}
        if m.sum() >= 20:
            lc, vc = _axial_tensor(ax_c[m])
            ls, vs = _axial_tensor(ax_s[m])
            rec.update({"axis_conc_crystal": lc, "axis_crystal": vc,
                        "axis_conc_sample": ls, "axis_sample": vs,
                        "axis_sample_elevation_deg": float(np.degrees(np.arcsin(abs(vs[2])))),
                        "beam_crystal": Rref[2]})
        grains.append(rec)
    with_axes = [g for g in grains if "axis_conc_crystal" in g]
    rnd = rng.normal(size=(sum(g["n_axis"] for g in with_axes), 3))
    rnd /= np.linalg.norm(rnd, axis=1, keepdims=True)
    return {
        "n_grains": len(grains), "frac_scan_in_grains": float((lab >= 0).mean()),
        "grod_median_deg": float(np.nanmedian(grod)),
        "grod_p90_deg": float(np.nanpercentile(grod, 90)),
        "axis_concentration_median_sample": float(np.median(
            [g["axis_conc_sample"] for g in with_axes])),
        "axis_elevation_median_deg": float(np.median(
            [g["axis_sample_elevation_deg"] for g in with_axes])),
        "random_control_concentration": _axial_tensor(rnd)[0],
        "grains": grains, "labels": lab, "grod": grod,
    }


def bending(q_ef: np.ndarray, q_noef: np.ndarray, counts_ef: np.ndarray,
            counts_noef: np.ndarray) -> dict:
    """Grains and their bending (step 8) from the slot-0 maps of both scans.

    ``q_*`` are (102400, 4) slot-0 quaternions of the whole scan at 0.25 deg.
    Grains join 4-neighbours within 2 deg and keep >= 200 positions. The
    reference orientation of a grain is the medoid of up to 300 random
    positions; the deviation from it (GROD) and its rotation axes describe
    the bending. ef and noef grains are paired by overlap.
    """
    mo = Misori()
    rng = np.random.default_rng(0)
    res = {"ef": _analyse(q_ef, counts_ef, mo, rng), "noef": _analyse(q_noef, counts_noef, mo, rng)}
    la, lb = res["ef"]["labels"], res["noef"]["labels"]
    ga = {g["grain"]: g for g in res["ef"]["grains"] if "axis_sample" in g}
    gb = {g["grain"]: g for g in res["noef"]["grains"] if "axis_sample" in g}
    angs = []
    for k, g in ga.items():
        other = lb[la == k]
        other = other[other >= 0]
        if other.size == 0:
            continue
        j = int(np.bincount(other).argmax())
        if j not in gb:
            continue
        va, vb = np.asarray(g["axis_sample"]), np.asarray(gb[j]["axis_sample"])
        angs.append(float(np.degrees(np.arccos(min(1.0, abs(va @ vb))))))
    angs = np.asarray(angs)
    res["pairs"] = len(angs)
    res["axis_angle_median_deg"] = float(np.median(angs))
    res["axis_within_10deg"] = float((angs <= 10).mean())
    return res


def analyse(scans: dict, device: str, *, whole_scan: bool = True) -> tuple[dict, dict]:
    """Steps 6-9 and 24 on per-scan dicts with ``peaks``, ``calibration``,
    ``acom`` and ``reference``; adds ``common`` to each, and ``crop`` and
    (``whole_scan``) ``bending`` to ``ef``. Returns (ef, noef)."""
    ef, noef = scans["ef"], scans["noef"]
    for d in (ef, noef):
        d["common"] = common_set(d["peaks"], d["calibration"], d["acom"], d["reference"], device)
    positions = None if whole_scan else np.intersect1d(ef["acom"]["sel"], noef["acom"]["sel"])
    ef["crop"] = crop_stats(ef["common"], noef["common"], positions=positions)
    if whole_scan:
        n = SCAN_SHAPE[0] * SCAN_SHAPE[1]
        q = {}
        for s, d in (("ef", ef), ("noef", noef)):
            if len(d["acom"]["sel"]) != n:
                raise ValueError("bending needs a whole-scan run")
            q[s] = d["acom"]["quats"][:, 0]
        ef["bending"] = bending(q["ef"], q["noef"], counts_of(ef["peaks"]),
                                counts_of(noef["peaks"]))
    return ef, noef


def from_reference(device: str) -> tuple[dict, dict]:
    """The per-scan dicts built from the deposited 0.6.0 results only.

    Uses the deposited peaks, calibration and 0.25 deg matches instead of a
    new run. :func:`numbers` of the result must give the 0.6.0 values of
    ``expected/sb2se3.json``: a check of this module's analysis code.
    """
    scans = {}
    for s in SCANS:
        peaks = load_peaks(s)
        cal = load_calibration(s)
        quats = load_reference_z0p25(s)
        sel = np.arange(quats.shape[0])
        tab = calibrated(peaks, cal)
        n_shells = int(build_plan(s, device, PP_ZONE_STEP).q_shells.numel())
        acom = {"scan": s, "sel": sel, "quats": quats, "n_shells": n_shells,
                "explained": Yardstick(tab, sel, device).score(quats[:, 0])[0]}
        scans[s] = {"peaks": peaks, "calibration": cal, "acom": acom,
                    "reference": load_reference(s)}
    return analyse(scans, device)


# ----------------------------------------------------------------- numbers
def numbers(ef: dict, noef: dict) -> dict[str, float]:
    """The Sb2Se3 numbers of section 3.4, in the units the paper prints.

    ``ef`` and ``noef`` are the per-scan dicts of the notebook: ``peaks``,
    ``calibration``, ``acom`` and ``common``; ``ef`` also holds ``crop``
    (:func:`crop_stats`) and, for a whole-scan run, ``bending``
    (:func:`bending`). Fractions are in percent, angles in degrees.
    Keys that the inputs cannot give (a subset run) are left out.
    """
    v: dict[str, float] = {}
    if "peaks" in ef:
        v["peaks-median/ef"] = peaks_median(ef["peaks"])
    cal = ef.get("calibration")
    if cal is not None:
        v["dk/ef"] = cal["dk"]
        v["ell/ef"] = 100 * cal["ellipticity"]
        v["dk-rel-unc/ef"] = 100 * cal["dk_relative_uncertainty"]
    if "acom" in ef:
        v["shells-n/grid-0.01"] = float(ef["acom"]["n_shells"])
    cr = ef.get("crop")
    if cr is not None:
        v["crop/n-positions"] = float(cr["n_positions"]["both"])
        m = cr["methods"]
        z = "scatterem_coarse_z0p25"
        for name in (z, "py4dstem_matched", "pyxem", "scatterem_pp"):
            if name in m:
                v[f"crop/expl/{name}/ef"] = 100 * m[name]["explained_mean"]["ef"]
        if z in m:
            v[f"crop/expl/{z}/noef"] = 100 * m[z]["explained_mean"]["noef"]
        for name in (z, "py4dstem_matched", "pyxem"):
            if name in m:
                v[f"crop/rep-1deg/{name}"] = 100 * m[name]["repeat"]["frac_within_1deg"]
        for name in (z, "py4dstem_matched", "scatterem_refined", "scatterem_pp"):
            if name in m:
                v[f"crop/rep-median/{name}"] = m[name]["repeat"]["median_deg"]
        if z in m and "precision" in m[z]:
            p = m[z]["precision"]
            v[f"crop/prec/{z}/in_plane/median"] = p["in_plane"]["median_deg"]
            v[f"crop/prec/{z}/in_plane/p75"] = p["in_plane"]["p75_deg"]
            v[f"crop/prec/{z}/tilt/p75"] = p["tilt"]["p75_deg"]
    b = ef.get("bending")
    if b is not None:
        e = b["ef"]
        v["bend-n-grains"] = float(e["n_grains"])
        v["bend-frac-in-grains"] = 100 * e["frac_scan_in_grains"]
        v["bend-grod-median"] = e["grod_median_deg"]
        v["bend-grod-p90"] = e["grod_p90_deg"]
        v["bend-conc"] = e["axis_concentration_median_sample"]
        v["bend-conc-random"] = e["random_control_concentration"]
        v["bend-elev"] = e["axis_elevation_median_deg"]
        v["bend-pairs"] = float(b["pairs"])
        v["bend-axis-agree-median"] = b["axis_angle_median_deg"]
        v["bend-axis-agree-10"] = 100 * b["axis_within_10deg"]
        gs = [g for g in e["grains"] if "axis_crystal" in g]
        ax = np.abs(np.array([g["axis_crystal"] for g in gs]))
        beam = np.abs(np.array([g["beam_crystal"] for g in gs]))
        near = ax.argmax(1)
        v["bend-axis-c-grains"] = float((near == 2).sum())
        v["bend-axis-b-grains"] = float((near == 1).sum())
        v["beam-near-a-grains"] = float((beam.argmax(1) == 0).sum())
        v["bend-grains-total"] = float(len(gs))
    return v


def load_expected() -> dict:
    """``expected/sb2se3.json``: the 0.6.0 values, the paper values, tolerances."""
    from importlib.resources import files

    return json.loads(files("acom2d_repro").joinpath("expected/sb2se3.json").read_text())


# ----------------------------------------------------------------- figure
def ipf_orthorhombic(quats: np.ndarray) -> np.ndarray:
    """mmm IPF colour along the beam: [100] red, [010] green, [001] blue."""
    m = to_mat(quats)
    beam = np.abs(m[:, 2, :])
    beam /= np.linalg.norm(beam, axis=1, keepdims=True).clip(1e-12)
    rgb = beam / beam.max(axis=1, keepdims=True).clip(1e-12)
    return rgb**0.5


def _grid_of(common: dict, name: str, nx: int = SCAN_SHAPE[1]):
    gy = gx = (SCAN_SHAPE[0] + STRIDE - 1) // STRIDE
    r, c = common["sel"] // nx // STRIDE, (common["sel"] % nx) // STRIDE
    q = np.zeros((gy, gx, 4))
    e = np.full((gy, gx), np.nan)
    q[r, c] = common["quats"][name]
    e[r, c] = common["explained"][name]
    return q, e


def _ipf_key_mmm(ax):
    th, ph = np.meshgrid(np.linspace(0, np.pi / 2, 90), np.linspace(0, np.pi / 2, 90))
    d = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1).reshape(-1, 3)
    rgb = d / d.max(axis=1, keepdims=True).clip(1e-12)
    p = d[:, :2] / (1 + d[:, 2:3])
    ax.scatter(p[:, 0], p[:, 1], c=rgb**0.5, s=0.6, marker="s", linewidths=0)
    for lab, xy, off in (("001", (0, 0), (-4, -6)), ("100", (1, 0), (-4, -6)),
                         ("010", (0, 1), (2, -2))):
        ax.annotate(lab, xy, textcoords="offset points", xytext=off, fontsize=5)
    ax.set_aspect("equal")
    ax.axis("off")


def _bare(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def _scalebar(ax, px_nm: float):
    from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar

    sb = AnchoredSizeBar(ax.transData, 1000.0 / px_nm, "1 µm", "lower left",
                         pad=0.25, borderpad=0.4, sep=1.5, color="black", frameon=True,
                         size_vertical=4.0 / px_nm * STEP_NM, fontproperties={"size": 5})
    sb.patch.set_facecolor("white")
    sb.patch.set_alpha(0.75)
    sb.patch.set_edgecolor("none")
    ax.add_artist(sb)
    _bare(ax)


BARS = [("scatterem_coarse_z0p25", "scatterem"), ("py4dstem_matched", "py4DSTEM"),
        ("pyxem", "pyxem")]


def figure(ef: dict, noef: dict, reference: dict):
    """Fig. 4, with the layout of ``fig_sb2se3.py``.

    A, virtual ADF; B, C, IPF maps along the beam of scatterem (0.25 deg
    grid, this run) and of py4DSTEM with scatterem's parameters (loaded);
    D, scatterem's explained fraction; E, deviation from the grain reference
    orientation (bending, this run); F, explained fraction and ef/noef
    repeatability on the crop. ``reference`` holds ``vadf`` (the ef virtual
    ADF image). A subset run leaves the positions outside the subset white,
    and E says that it needs the whole scan.
    """
    import matplotlib.pyplot as plt

    from . import style

    style.apply()
    vadf = reference["vadf"][CROP_FULL]
    E = ef["common"]
    px_grid = STEP_NM * STRIDE
    W = style.DOUBLE_COL_IN
    w = 0.27
    s = w * W
    tm, gap, bm = 0.15, 0.17, 0.03
    H = tm + s + gap + s + bm
    fig = plt.figure(figsize=(W, H))
    h = s / H
    xs = [0.01, 0.345, 0.68]
    top = [fig.add_axes([x, (bm + s + gap) / H, w, h]) for x in xs]
    bot = [fig.add_axes([x, bm / H, w, h]) for x in xs[:2]]
    bar_ax = fig.add_axes([0.745, 0.56 / H, 0.245, 1.28 / H])

    top[0].imshow(vadf, cmap="gray", interpolation="nearest")
    top[0].set_title("virtual ADF")
    _scalebar(top[0], STEP_NM)
    for a, (name, title) in zip(top[1:], (("scatterem_coarse_z0p25", "scatterem"),
                                          ("py4dstem_matched", "py4DSTEM, matched"))):
        q, _ = _grid_of(E, name)
        q = q[CROP_GRID]
        ok = np.linalg.norm(q, axis=-1) > 0.5
        img = np.ones(q.shape[:2] + (3,))
        img[ok] = ipf_orthorhombic(q[ok])
        a.imshow(img, interpolation="nearest")
        a.set_title(title)
        _bare(a)
    kb = top[1].get_position()
    key_bg = fig.add_axes([kb.x1 - 0.062, kb.y1 - 0.105, 0.06, 0.103])
    key_bg.set_facecolor((1, 1, 1, 0.85))
    _bare(key_bg)
    _ipf_key_mmm(fig.add_axes([kb.x1 - 0.055, kb.y1 - 0.085, 0.045, 0.075]))

    _, e = _grid_of(E, "scatterem_coarse_z0p25")
    im = bot[0].imshow(e[CROP_GRID], vmin=0, vmax=1, cmap="viridis", interpolation="nearest")
    bot[0].set_title("explained fraction, scatterem")
    _scalebar(bot[0], px_grid)
    cb = fig.colorbar(im, ax=bot[0], fraction=0.04, pad=0.01)
    cb.ax.tick_params(labelsize=5, width=0.4, length=1.5)

    b = ef.get("bending")
    if b is not None:
        im = bot[1].imshow(b["ef"]["grod"][CROP_FULL], vmin=0, vmax=6, cmap="magma",
                           interpolation="nearest")
        cb = fig.colorbar(im, ax=bot[1], fraction=0.04, pad=0.01)
        cb.ax.tick_params(labelsize=5, width=0.4, length=1.5)
    else:
        bot[1].text(0.5, 0.5, "needs the whole scan\n(GPU run)", ha="center", va="center",
                    transform=bot[1].transAxes, fontsize=6)
    bot[1].set_title("deviation from grain reference (°)")
    _bare(bot[1])

    crop = ef["crop"]["methods"]
    x = np.arange(len(BARS))
    for k, (lab, col, name) in enumerate((("ef", "#2a78d6", "energy-filtered scan"),
                                          ("noef", "#6da7ec", "unfiltered scan"))):
        vals = [crop[n]["explained_mean"][lab] for n, _ in BARS]
        bar_ax.bar(x + (k - 0.5) * 0.36, vals, 0.34, color=col, label=f"explained, {name}")
    r1 = [crop[n]["repeat"]["frac_within_1deg"] for n, _ in BARS]
    bar_ax.plot(x, r1, "o", color="#eb6834", ms=3, label="repeat < 1°")
    bar_ax.set_xticks(x, [lab for _, lab in BARS], fontsize=5, rotation=40, ha="right",
                      rotation_mode="anchor")
    bar_ax.set_ylim(0, 1)
    bar_ax.set_ylabel("fraction")
    bar_ax.legend(loc="upper right", fontsize=5, handlelength=1.2, borderaxespad=0.1)

    for a in top + bot:
        a.set_title(a.get_title(), pad=2)
    for a, letter in zip(top + bot + [bar_ax], "ABCDEF"):
        box = None if a is bar_ax else dict(facecolor="white", alpha=0.75, edgecolor="none",
                                            boxstyle="square,pad=0.15")
        a.text(0.015 if a is not bar_ax else 0.03, 0.985, letter, transform=a.transAxes,
               fontsize=8, fontweight="bold", ha="left", va="top", bbox=box, zorder=10)
    return fig


# ----------------------------------------------------------------- check
_INPUT_NOTE = {
    "run": "this run",
    "other": "this run scores the deposited py4DSTEM / pyxem orientations",
    "refined": "deposited Eq. (7) result, scored by this run",
    "joint": "deposited joint (Eq. (8)) result, scored by this run",
}


def check(got: dict[str, float], *, ran: tuple[str, ...] = ("run", "other"),
          expected: dict | None = None) -> tuple[list[dict], str]:
    """Compare ``got`` with ``expected/sb2se3.json``.

    ``ran`` names the inputs this run computed: always ``"run"`` and
    ``"other"``; add ``"refined"`` or ``"joint"`` when the notebook ran those
    refinements. A row whose input was loaded, not computed, gets the status
    ``loaded, not re-run``, also when its value agrees. A key that ``got``
    does not hold (a subset run) gets ``not computed``.
    Returns the rows and a Markdown table.
    """
    from .check import compare

    exp = (expected or load_expected())["values"]
    have = {k: (e["value"], e["tol"]) for k, e in exp.items() if k in got}
    by_name = {r.name: r for r in compare(got, have)}
    rows = []
    for k, e in exp.items():
        r = by_name.get(k)
        if r is None:
            status = "not computed"
        elif e["input"] not in ran:
            status = "loaded, not re-run" + ("" if r.ok else " (differs)")
        else:
            status = "ok" if r.ok else "NOT OK"
        rows.append({"name": k, "got": None if r is None else r.got, "want": e["value"],
                     "paper": e["paper"], "tol": e["tol"], "status": status,
                     "input": _INPUT_NOTE[e["input"]], "note": e.get("note")})
    lines = ["| quantity | got | 0.6.0 | paper | tol | status | input |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        g = "-" if r["got"] is None else f"{r['got']:.6g}"
        paper = r["paper"] + (" (note)" if r["note"] else "")
        lines.append(f"| `{r['name']}` | {g} | {r['want']:.6g} | {paper} | {r['tol']:.2g} "
                     f"| {r['status']} | {r['input']} |")
    notes = [(k, e["note"]) for k, e in exp.items() if "note" in e]
    if notes:
        lines += ["", "Rows whose 0.6.0 value differs from the printed paper value:", ""]
        lines += [f"- `{k}`: {n}" for k, n in notes]
    return rows, "\n".join(lines)


def check_subset(scans: dict, got: dict[str, float], subset, *, device: str = "cpu",
                 calibrated_here: bool = False) -> tuple[list[dict], str]:
    """Check of a subset run (CPU): compare with the deposited 0.6.0 matches
    of the same positions.

    The deposited 0.25 deg matches of the subset go through the same analysis
    (yardstick, crop statistics). Their numbers are the reference values of
    this table. One more row gives the fraction of subset positions whose
    slot-0 match is within 0.05 deg of the deposited one (want 100 %, at
    least 99 %). The tolerances are those of ``expected/sb2se3.json``,
    except for ef/noef angle statistics of this run: ``SUBSET_ANGLE_TOL``
    (0.02 deg, about 3x the largest change seen on the default subset).
    """
    from .check import compare

    exp = load_expected()["values"]
    ref_scans = {}
    agree = []
    for s in SCANS:
        d = scans[s]
        sel = d["acom"]["sel"]
        q = load_reference_z0p25(s)[sel].astype(np.float32)
        tab = calibrated(d["peaks"], d["calibration"])
        acom = {**d["acom"], "quats": q,
                "explained": Yardstick(tab, sel, device).score(q[:, 0])[0]}
        ref_scans[s] = {k: v for k, v in d.items() if k not in ("common", "crop", "bending")}
        ref_scans[s]["acom"] = acom
        ok = (np.linalg.norm(q[:, 0], axis=1) > 0.5)
        agree.append(misorientation_deg(d["acom"]["quats"][ok, 0], q[ok, 0]))
    want = numbers(*analyse(ref_scans, device, whole_scan=False))
    agree = np.concatenate(agree)
    key = "subset/slot0-within-0.05deg"
    got = {**got, key: 100 * float((agree < 0.05).mean())}
    want[key] = 100.0
    tol = {k: exp[k]["tol"] for k in want if k in exp}
    # A subset matched on its own (CPU, other batches) does not repeat the
    # deposited whole-scan GPU matches bit for bit: on crop grid rows 50-51,
    # 30-33 % of the slot-0 matches differ by 0.005-0.065 deg. The ef/noef
    # angle statistics of the subset then move a little: the largest change
    # seen was 0.0057 deg (median of crop/rep-median, 200 positions).
    # SUBSET_ANGLE_TOL (0.02 deg) is about 3x that. It is an observed bound,
    # not a proven one.
    for k in tol:
        if k.startswith(("crop/rep-median/", "crop/prec/")) and exp[k]["input"] != "other":
            tol[k] = max(tol[k], SUBSET_ANGLE_TOL)
    tol[key] = 1.0
    loaded = {"refined", "joint"} | (set() if calibrated_here else {"cal"})
    rows = []
    for r in compare(got, {k: (want[k], tol[k]) for k in want if k in got}):
        inp = exp[r.name]["input"] if r.name in exp else "run"
        if r.name in ("dk/ef", "ell/ef", "dk-rel-unc/ef"):
            inp = "run" if calibrated_here else "cal"
        status = ("loaded, not re-run" + ("" if r.ok else " (differs)")) if inp in loaded \
            else ("ok" if r.ok else "NOT OK")
        rows.append({"name": r.name, "got": r.got, "want": r.want, "tol": r.tol,
                     "status": status})
    lines = ["| quantity (subset) | got | deposited 0.6.0, same positions | tol | status |",
             "|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| `{r['name']}` | {r['got']:.6g} | {r['want']:.6g} | {r['tol']:.2g} "
                     f"| {r['status']} |")
    return rows, "\n".join(lines)
