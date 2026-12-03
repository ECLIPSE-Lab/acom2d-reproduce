"""Figs. 5 and 6 of the paper: a Au film in the SEM at 30 kV (section 3.5).

This module holds the Au pipeline of the paper in a few functions. It uses
only scatterem 0.6.0, NumPy and huggingface_hub. The step scripts of the
paper are not public; they are available from the authors on request. The
functions follow these scripts:

- ``step1_detect_peaks.py``: :func:`detect_from_raw` (a block of scan rows)
- ``step2_calibrate_dk.py``: :func:`calibrate`
- ``step3_scatterem_acom.py``: :func:`run_acom`
- ``step3b_refine_pointprocess.py``: :func:`run_joint`
- ``step5_explained.py``: :func:`explained`, :func:`explained_stats`
- ``step6_split_detect.py``: :func:`split_detect_block` (a block of scan rows)
- ``step7_split_eval.py`` and the numbers of ``fig_au_gemini_harm.py``:
  :func:`split_eval`
- ``step8_harm_full.py``: :func:`harm_full`
- ``fig_au_gemini.py``, ``fig_au_gemini_harm.py``: :func:`figure5`,
  :func:`figure6`, :func:`beam_stats`

All parameters are module constants with the values of the paper.

The raw scan is a LiberTEM ``raw_csr`` set of 8.15 GB (400 x 400 frames,
512 x 512 pixels). scatterem 0.6.0 has no reader for it. :class:`RawCSR`
is a small NumPy reader that fetches only the bytes of the frames it needs,
with HTTP range requests to the Hugging Face file. It never downloads the
whole file.

Three inputs come from the deposit in every run, because 0.6.0 cannot make
them or they need the whole 8 GB raw scan: the half-A and half-B peak lists
of the split (step 6), the NLSTEM peaks of half A (step 6b) and the
low-threshold peaks of the full counts (step 8). The detection thresholds
also come from the deposit (``*_probe.json``); the probes draw frames from
the whole scan.
"""

from __future__ import annotations

import itertools
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from .data import fetch

# ----------------------------------------------------------------- constants
REPO = "philipp-pelz/acom2d-paper"
REVISION = "v1.0"
LABEL = "1358"
ENERGY_EV = 30e3  # "EHT Target = 30.00 kV" in the overview TIFF
SCAN_STEP_A = 10.04  # 1.004 nm
SCAN_SHAPE = (400, 400)
SIG_SHAPE = (512, 512)
A_AU = 4.0782  # fcc Au, Angstrom
Z_AU = 79
FCC_FRAC = np.array([[0.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]])
POINT_GROUP = "m-3m"
DEAD_LINES = (255, 256)  # chip-gap rows / columns of the quad, read zero

# Peak detection (steps 1, 6)
DISK_R = 8.0  # px; 2.43 mrad semi-angle at ~0.0039 1/A/px
BG_SIGMA = 12.0
EXCLUDE_R = 22.0
DETECT_BLOCK = 1024  # frames per block (steps 1, 6 and 8 use 1024)
SPLIT_SEED = 12345  # binomial thinning of step 6
RAW_ROWS = slice(0, 64)  # the default row block of the raw switch

# Calibration (step 2)
DK_GUESS = 0.4247 / 108.0  # {111} ring of the mean pattern at ~108 px
Q_MAX = 1.15  # 1/A

# Matching (step 3)
Q_WINDOW = (0.37, 1.12)  # 1/A: no Au reflection inside {111}; detector edge beyond {331}
MIN_PEAKS = 4
ZONE_STEP = 1.0
NUM_MATCHES = 2
SELECT_SUBSAMPLE = 3000
SELECT_SEED = 0
SELECT_ZONE_STEP = 2.0
REFINE_CHUNK = 4096
# The plan parameters that step 3's search selects (Fig. 5 notebook runs the
# search; Fig. 6 holds them fixed, as step 7 does).
PLAN_PARAMS = {"delta": 0.05, "sigma_s": 0.12, "omega": 0.75}
DEFAULT_SO = (0.02, 0.25)  # library default (sigma_s, omega), the dashed line of Fig. 5G

# Joint refinement (step 3b)
PP_FIT_SUBSAMPLE = 512
PP_FIT_SEED = 0
PP_ZONE_STEP = 5.0

# Explained fraction (step 5)
S_CUT = 0.05
EXPLAINED_CHUNK = 2048

# Split-half test (step 7) and harmonic averaging (step 8)
TOL = 0.04673499376566611  # 1/A, the raw run's 3 x radial scatter (step 5)
RADIUS = 2
H_GRID = (0.03, 0.1, 0.3, 1.0, np.inf)  # inf = box average
BETA_GRID = (0.0, 0.02, 0.05, 0.1, 0.2)
THETA_DEG = 5.0
N_CAND = 8
ICM_SWEEPS = 8
CAND_CHUNK = 1024
H_FULL = 0.3  # step 8: step 7's choice
# The settings that step 7's search selects (fixed in a CPU subset run).
SPLIT_CHOICE = {"nlstem": "low", "harm": ("low", 0.3), "mrf_raw": 0.05, "mrf_harm": 0.0}
FIG6_METHODS = (  # name in the split result, label, colour, line style
    ("raw", "raw", "#2a78d6", "-"),
    ("nlstem[low]", "NLSTEM", "#e8a33c", "-"),
    ("harm[low,h=0.3]", "harmonic averaging", "#c2185b", "-"),
    ("mrf[raw,beta=0.05]", "candidate MRF", "#4caf50", "--"),
)

# Deposited files (paths relative to the repository root)
P = f"au_sem/peaks/{LABEL}"
R = f"au_sem/reference/{LABEL}"
FILES = {
    "peaks": f"{P}_peaks_px.npz", "virtual": f"{P}_virtual.npz",
    "threshold": f"{P}_threshold_probe.json", "peaks_summary": f"{P}_peaks_summary.json",
    "calibration": f"{P}_calibration.json", "header": f"{P}_header.json",
    "split": f"{P}_split_split.json", "peaks_A": f"{P}_split_peaks_A.npz",
    "peaks_B": f"{P}_split_peaks_B.npz", "peaks_Anl": f"{P}_split_peaks_Anl.npz",
    "nlstem_A": f"{P}_split_nlstem_A.json",
    "harm_probe": f"{P}_harm_probe.json", "peaks_low": f"{P}_harm_peaks_low.npz",
    "orientations": f"{R}_orientations_scatterem.npz", "log": f"{R}_scatterem_log.json",
    "orientations_pp": f"{R}_orientations_scatterem_pp.npz",
    "split_orient": f"{R}_split_orient_split.npz",
    "harm_orient": f"{R}_harm_orientations_harm.npz",
}
RAW = {
    "values": "au_sem/raw/stem_sparse_values0.bin",
    "indices": "au_sem/raw/stem_sparse_coords0.bin",
    "indptr": "au_sem/raw/stem_sparse_rowind0.bin",
    "toml": "au_sem/raw/stem_sparse_libertem_config0.toml",
}


# ----------------------------------------------------------------- helpers
def wavelength(ev: float = ENERGY_EV) -> float:
    """Relativistic electron wavelength in Angstrom."""
    return 12.2643 / np.sqrt(ev * (1 + 0.97848e-6 * ev))


def au_phase(device=None):
    """scatterem PhaseTable of fcc Au at 30 kV out to ``Q_MAX``."""
    from scatterem.simulation.builders.lattice import structure_from_arrays
    from scatterem.simulation.kinematic.phases import make_phase

    s = structure_from_arrays(FCC_FRAC, np.full(4, Z_AU), np.array([A_AU] * 3), title="Au")
    return make_phase(s, eV=ENERGY_EV, q_max=Q_MAX, name="Au", device=device)


def detector_mask(shape=SIG_SHAPE) -> np.ndarray:
    """True on live pixels (the chip-gap cross is dead)."""
    m = np.ones(shape, bool)
    m[list(DEAD_LINES), :] = False
    m[:, list(DEAD_LINES)] = False
    return m


def fcc_shell_radii(q_max: float, a: float = A_AU) -> list[tuple[tuple[int, int, int], float]]:
    """(hkl, |g| in 1/A) of the allowed fcc shells up to ``q_max``."""
    out = []
    n = int(np.ceil(q_max * a)) + 1
    for h in range(n + 1):
        for k in range(h + 1):
            for l_ in range(k + 1):
                if (h, k, l_) == (0, 0, 0) or len({h % 2, k % 2, l_ % 2}) != 1:
                    continue
                g = np.sqrt(h * h + k * k + l_ * l_) / a
                if g <= q_max:
                    out.append(((h, k, l_), g))
    return sorted(out, key=lambda x: x[1])


def _sync(dev: str) -> None:
    if str(dev).startswith("cuda"):
        torch.cuda.synchronize()


def _json(key: str) -> dict:
    return json.loads(fetch(FILES[key]).read_text())


def rows_positions(rows: slice, nx: int = SCAN_SHAPE[1]) -> np.ndarray:
    """Flat scan indices of the scan rows ``rows``."""
    r = np.arange(SCAN_SHAPE[0])[rows]
    return (r[:, None] * nx + np.arange(nx)[None, :]).ravel()


# ----------------------------------------------------------------- peak lists
# A peak list is the dict of the step-1 files: ``idx`` (P,), ``offset_px``
# (P, 2) (row, col) from each frame's own beam centre, ``intensity`` (P,),
# ``scan_shape``. The peaks stay in file order: that order sets the random
# subsamples of steps 2 and 5. :func:`to_table` gives a BraggPeakTable, which
# sorts the peaks by pattern.
def _plist(idx, off, inten, scan_shape=SCAN_SHAPE) -> dict:
    return {"idx": np.asarray(idx, np.int64), "offset_px": np.asarray(off, np.float32),
            "intensity": np.asarray(inten, np.float32),
            "scan_shape": tuple(int(v) for v in scan_shape)}


def to_table(pl: dict):
    """BraggPeakTable (offsets in px) of a peak list."""
    return _table(pl["idx"], pl["offset_px"], pl["intensity"], pl["scan_shape"])


def _table(idx, q, inten, scan_shape):
    from scatterem.data.sparse_bragg import BraggPeakTable

    return BraggPeakTable.from_peak_list(
        torch.from_numpy(np.asarray(idx, np.int64)),
        torch.from_numpy(np.asarray(q, np.float32)),
        torch.from_numpy(np.asarray(inten, np.float32)), scan_shape=tuple(scan_shape))


def counts_of(pl: dict) -> np.ndarray:
    """Peaks per pattern of a peak list."""
    return np.bincount(pl["idx"], minlength=int(np.prod(pl["scan_shape"])))


def _load_npz(key: str) -> dict:
    d = np.load(fetch(FILES[key]))
    return {k: d[k] for k in d.files}


def load_peaks() -> dict:
    """The deposited step-1 peak list (threshold 18 counts), in file order.

    ``offset_px`` holds the (row, col) offsets from each frame's own beam
    centre in detector pixels. :func:`calibrated` converts them to 1/A;
    :func:`to_table` gives a BraggPeakTable.
    """
    p = _load_npz("peaks")
    return _plist(p["idx"], p["offset_px"], p["intensity"], p["scan_shape"])


def load_centres() -> np.ndarray:
    """Beam centre (row, col) of every frame from the deposited step-1 run."""
    return _load_npz("peaks")["centres"]


def load_virtual() -> dict:
    """Deposited step-0 output: mean pattern, virtual BF / ADF, beam centre."""
    return _load_npz("virtual")


def load_calibration() -> dict:
    return _json("calibration")


def load_log() -> dict:
    """The deposited step-3 log of the 0.6.0 re-run (plan search, timings)."""
    return _json("log")


def load_reference() -> dict:
    """The deposited 0.6.0 orientations of step 3 (``quat``, ``quat_coarse``, ...)."""
    return _load_npz("orientations")


def load_reference_joint() -> dict:
    return _load_npz("orientations_pp")


def align(ref_sel: np.ndarray, sel: np.ndarray, what: str = "deposited result") -> np.ndarray:
    """Rows of ``ref_sel`` that hold the patterns ``sel``; raise if one is missing.

    A deposited result covers the patterns of the paper run. A run on other
    peaks (the raw switch) can index a pattern that the paper run did not;
    then the deposited orientations do not fit, and this function stops.
    """
    p = np.searchsorted(ref_sel, sel)
    p_ok = np.minimum(p, len(ref_sel) - 1)
    hit = (p < len(ref_sel)) & (ref_sel[p_ok] == sel)
    if not hit.all():
        raise ValueError(f"{(~hit).sum()} of {len(sel)} patterns of this run are not in the "
                         f"{what} (other peak lists); run the step instead of loading it")
    return p


def splice(peaks: dict, block: dict, positions: np.ndarray) -> dict:
    """``peaks`` with the patterns at ``positions`` replaced by those of ``block``.

    The block's peaks go where the first replaced peak was. For a block of
    rows from row 0 this is the file order of a whole-scan detection.
    """
    drop = np.isin(peaks["idx"], positions)
    add = np.isin(block["idx"], positions)
    at = int(np.argmax(drop)) if drop.any() else 0
    keep = np.flatnonzero(~drop)
    head, tail = keep[keep < at], keep[keep >= at]
    out = {}
    for k in ("idx", "offset_px", "intensity"):
        out[k] = np.concatenate([peaks[k][head], block[k][add], peaks[k][tail]])
    out["scan_shape"] = peaks["scan_shape"]
    return out


# ----------------------------------------------------------------- raw reader
class RawCSR:
    """Range reader of the deposited ``raw_csr`` scan on Hugging Face.

    The offsets file (0.6 MB) and the descriptor are downloaded whole and
    checked against MANIFEST.json. The values and indices of a frame range
    are read with HTTP range requests (``HfFileSystem.cat_file``). No
    checksum covers a part of a file. :meth:`block` therefore checks the
    shape of what it gets: the byte count, the pixel indices (inside the
    512 x 512 detector) and the counts (at least 1). The real check is the
    peak list of the block against the deposited one (:func:`compare_block`).
    """

    def __init__(self, repo: str = REPO, revision: str = REVISION):
        try:
            import tomllib
        except ImportError:  # Python 3.10
            import tomli as tomllib
        from huggingface_hub import HfFileSystem

        desc = tomllib.loads(fetch(RAW["toml"], repo=repo, revision=revision).read_text())
        prm, csr = desc["params"], desc["raw_csr"]
        self.nav_shape = tuple(prm["nav_shape"])
        self.sig_shape = tuple(prm["sig_shape"])
        self.n_frames = int(np.prod(self.nav_shape))
        self.dtype = {"values": np.dtype(csr["data_dtype"]),
                      "indices": np.dtype(csr["indices_dtype"])}
        raw = np.fromfile(fetch(RAW["indptr"], repo=repo, revision=revision),
                          dtype=csr["indptr_dtype"]).astype(np.int64)
        # rowind0.bin holds the end offset of each frame (no leading zero)
        self.indptr = raw if raw.size == self.n_frames + 1 else np.concatenate([[0], raw])
        if self.indptr.size != self.n_frames + 1 or np.any(np.diff(self.indptr) < 0):
            raise ValueError("raw_csr offsets do not fit the scan shape")
        self._fs = HfFileSystem()
        self._url = {k: f"datasets/{repo}@{revision}/{RAW[k]}" for k in ("values", "indices")}
        self.bytes_read = 0
        for k in ("values", "indices"):
            size = self._fs.info(self._url[k])["size"]
            if size != self.indptr[-1] * self.dtype[k].itemsize:
                raise ValueError(f"{RAW[k]}: {size} bytes, the offsets need "
                                 f"{self.indptr[-1] * self.dtype[k].itemsize}")

    def _read(self, key: str, a: int, b: int, chunk: int = 1 << 27) -> np.ndarray:
        isz = self.dtype[key].itemsize
        parts = []
        for s in range(a * isz, b * isz, chunk):
            e = min(s + chunk, b * isz)
            for attempt in range(4):
                try:
                    buf = self._fs.cat_file(self._url[key], start=s, end=e)
                    break
                except Exception:  # noqa: BLE001  network: retry
                    if attempt == 3:
                        raise
                    time.sleep(2 * (attempt + 1))
            if len(buf) != e - s:
                raise OSError(f"{RAW[key]}: got {len(buf)} bytes of {e - s}")
            parts.append(buf)
            self.bytes_read += len(buf)
        return np.frombuffer(b"".join(parts), dtype=self.dtype[key])

    def block(self, lo: int, hi: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(offsets (hi-lo+1,), pixel indices, counts) of frames ``lo:hi``."""
        a, b = int(self.indptr[lo]), int(self.indptr[hi])
        idx = self._read("indices", a, b)
        val = self._read("values", a, b)
        if idx.size and int(idx.max()) >= self.sig_shape[0] * self.sig_shape[1]:
            raise ValueError(f"frames {lo}:{hi}: pixel index outside the detector")
        if val.size and int(val.min()) < 1:
            raise ValueError(f"frames {lo}:{hi}: a stored count is < 1")
        return self.indptr[lo: hi + 1] - a, idx, val

    def densify(self, lo: int, hi: int, *, dtype=np.float64) -> np.ndarray:
        """Dense frames ``lo:hi``, (n, 512, 512)."""
        off, idx, val = self.block(lo, hi)
        sy, sx = self.sig_shape
        flat = np.repeat(np.arange(hi - lo, dtype=np.int64) * sy * sx, np.diff(off)) + idx
        return np.bincount(flat, weights=val, minlength=(hi - lo) * sy * sx).astype(
            dtype).reshape(hi - lo, sy, sx)

    def block_bytes(self, lo: int, hi: int) -> int:
        return int(self.indptr[hi] - self.indptr[lo]) * sum(d.itemsize for d in self.dtype.values())


# ----------------------------------------------------------------- step 1
def _gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    r = int(3 * sigma)
    k = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    g = torch.exp(-(k**2) / (2 * sigma * sigma))
    g = g / g.sum()
    x = F.conv2d(F.pad(x[:, None], (r, r, 0, 0), mode="reflect"), g[None, None, None])
    x = F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), g[None, None, :, None])
    return x[:, 0]


def _beam_centres(b, c0, yy, xx, n_iter: int = 3):
    s = _gaussian_blur(b, 2.0)
    c = torch.tensor(c0, device=b.device, dtype=b.dtype).expand(b.shape[0], 2)
    for _ in range(n_iter):
        win = ((yy - c[:, :1, None]) ** 2 + (xx - c[:, 1:, None]) ** 2) <= (2 * DISK_R) ** 2
        ws = s * win
        tot = ws.sum((-2, -1)).clamp_min(1e-6)
        c = torch.stack([(ws * yy).sum((-2, -1)) / tot, (ws * xx).sum((-2, -1)) / tot], 1)
    return c


def _detect(b, c0, live, yy, xx, tpl, threshold: float, max_peaks: int = 200):
    """Step 1's ``detect``: centres, background, matched filter, threshold."""
    from scatterem.reconstruction.crystallography.bragg_detect import detect_peaks_batch

    c = _beam_centres(b, c0, yy, xx)
    rr2 = (yy - c[:, :1, None]) ** 2 + (xx - c[:, 1:, None]) ** 2
    hp = (b - _gaussian_blur(b, BG_SIGMA)) * live * (rr2 > EXCLUDE_R**2)
    pi, pos, inten = detect_peaks_batch(hp, tpl, threshold_rel=1e-9, max_peaks=max_peaks)
    ok = inten > threshold
    return pi[ok], pos[ok], inten[ok], c


def _detector(dev):
    from scatterem.reconstruction.crystallography.bragg_detect import disk_template

    sy, sx = SIG_SHAPE
    yy, xx = torch.meshgrid(torch.arange(sy, device=dev, dtype=torch.float32),
                            torch.arange(sx, device=dev, dtype=torch.float32), indexing="ij")
    live = torch.from_numpy(detector_mask()).float().to(dev)
    c0 = tuple(float(x) for x in load_virtual()["centre"])
    return c0, live, yy, xx, disk_template(DISK_R).to(dev)


def _dense(off, idx, val, dev) -> torch.Tensor:
    n = len(off) - 1
    sy, sx = SIG_SHAPE
    flat = torch.from_numpy(np.repeat(np.arange(n) * sy * sx, np.diff(off))
                            + idx.astype(np.int64)).to(dev)
    d = torch.zeros(n * sy * sx, device=dev)
    d.index_add_(0, flat, torch.from_numpy(val.astype(np.float32)).to(dev))
    return d.view(n, sy, sx)


def detect_from_raw(rows: slice = RAW_ROWS, device: str = "cuda", *, reader: RawCSR | None = None,
                    info: dict | None = None):
    """Step 1 on the raw frames of the scan rows ``rows`` (range reads).

    Uses the deposited threshold (18 counts, ``threshold_probe.json``) and the
    deposited mean beam centre (``virtual.npz``): both need the whole scan.
    Returns a peak list over the whole scan shape that holds only the
    patterns of ``rows`` (offsets in px, detection order). ``info`` receives the centres, the
    bytes read and the timings.
    """
    t0 = time.time()
    dev = device
    r = reader or RawCSR()
    thr = float(_json("threshold")["chosen"])
    c0, live, yy, xx, tpl = _detector(dev)
    pos = rows_positions(rows)
    lo_all, hi_all = int(pos[0]), int(pos[-1]) + 1
    idx, off, ints, centres = [], [], [], []
    t_read = 0.0
    for lo in range(lo_all, hi_all, DETECT_BLOCK):
        hi = min(lo + DETECT_BLOCK, hi_all)
        t1 = time.time()
        blk = r.block(lo, hi)
        t_read += time.time() - t1
        pi, p, inten, c = _detect(_dense(*blk, dev), c0, live, yy, xx, tpl, thr)
        idx.append((pi + lo).cpu().numpy())
        off.append((p - c[pi]).cpu().numpy())
        ints.append(inten.cpu().numpy())
        centres.append(c.cpu().numpy())
    idx, off, ints, centres = map(np.concatenate, (idx, off, ints, centres))
    if info is not None:
        info.update({"threshold": thr, "rows": (rows.start, rows.stop), "positions": pos,
                     "centres": centres, "bytes_read": r.bytes_read, "read_seconds": t_read,
                     "seconds": time.time() - t0})
    return _plist(idx, off, ints)


def compare_block(got, want, positions: np.ndarray) -> dict:
    """Peak lists of a row block against the deposited ones, pattern by pattern.

    Returns the share of patterns with the same peak count, the share with the
    same peaks (offsets within 0.01 px, intensity within 1e-3 relative), and
    the largest offset difference on the patterns with the same count.
    """
    ng, nw = counts_of(got)[positions], counts_of(want)[positions]

    def srt(pl):
        o = np.argsort(pl["idx"], kind="stable")
        return pl["idx"][o], pl["offset_px"][o], pl["intensity"][o]

    ig, qg, wg = srt(got)
    iw, qw, ww = srt(want)
    same = ng == nw
    sg = np.searchsorted(ig, positions)
    sw = np.searchsorted(iw, positions)
    max_d, n_equal = 0.0, 0
    for k in np.flatnonzero(same):
        a, b, n = sg[k], sw[k], ng[k]
        if n == 0:
            n_equal += 1
            continue
        ga, wa = qg[a:a + n], qw[b:b + n]
        oa, ob = np.lexsort(ga.T[::-1]), np.lexsort(wa.T[::-1])
        d = float(np.abs(ga[oa] - wa[ob]).max())
        di = float(np.abs(wg[a:a + n][oa] - ww[b:b + n][ob]).max() / max(ww[b:b + n].max(), 1e-9))
        max_d = max(max_d, d)
        n_equal += d < 0.01 and di < 1e-3
    return {"patterns": int(len(positions)), "same_count": float(same.mean()),
            "same_peaks": n_equal / len(positions), "max_offset_diff_px": max_d,
            "peaks_got": int(ng.sum()), "peaks_deposited": int(nw.sum())}


# ----------------------------------------------------------------- step 2
def calibrate(peaks) -> dict:
    """dk from the fcc Au shells and the ellipticity (step 2, CPU)."""
    from scatterem.reconstruction.crystallography.acom import fit_ellipticity, fit_pixel_size

    t0 = time.time()
    off = peaks["offset_px"].astype(np.float64)
    r = np.hypot(off[:, 0], off[:, 1])
    shells = fcc_shell_radii(Q_MAX)
    fit = fit_pixel_size(r, [g for _, g in shells], dk_guess=DK_GUESS, max_samples=200_000)
    ring_px = [q / fit.dk for q in fit.shells]
    ell = fit_ellipticity(off, ring_px, window=3.0)
    return {"dk": fit.dk, "residuals": list(fit.residuals),
            "pixel_size_fit": {"shells": list(fit.shells), "measured": list(fit.measured),
                               "occupancy": list(fit.occupancy)},
            "ellipse_fit": {k: v for k, v in vars(ell).items()}, "dk_guess": DK_GUESS,
            "seconds": time.time() - t0}


# ----------------------------------------------------------------- step 3
def calibrated(peaks, calibration: dict) -> dict:
    """Offsets times dk with the ellipticity removed, inside ``Q_WINDOW``."""
    from scatterem.reconstruction.crystallography.acom import correct_ellipticity

    idx, off, inten = peaks["idx"], peaks["offset_px"], peaks["intensity"]
    ell = calibration["ellipse_fit"]
    q = correct_ellipticity(torch.from_numpy(off.astype(np.float64)), (ell["a"], ell["b"]))
    q = q.numpy() * calibration["dk"]
    r = np.linalg.norm(q, axis=1)
    keep = (r > Q_WINDOW[0]) & (r < Q_WINDOW[1])
    return {"idx": idx[keep], "q": q[keep].astype(np.float32), "intensity": inten[keep],
            "scan_shape": tuple(peaks["scan_shape"]), "n_dropped": int((~keep).sum())}


def table(pk: dict, sel: np.ndarray):
    """Table over the ``sel`` patterns only, rows renumbered 0..len(sel)-1."""
    from scatterem.data.sparse_bragg import BraggPeakTable

    remap = np.full(int(np.prod(pk["scan_shape"])), -1)
    remap[sel] = np.arange(len(sel))
    m = remap[pk["idx"]] >= 0
    return BraggPeakTable.from_peak_list(
        torch.from_numpy(remap[pk["idx"][m]]), torch.from_numpy(pk["q"][m]),
        torch.from_numpy(pk["intensity"][m].astype(np.float32)), scan_shape=(1, len(sel)))


def build_plan(device: str, params: dict = PLAN_PARAMS, zone_step: float = ZONE_STEP):
    from scatterem.reconstruction.crystallography.acom import build_orientation_plan

    return build_orientation_plan(au_phase(device), wavelength(), point_group=POINT_GROUP,
                                  zone_step_deg=zone_step, delta=params["delta"],
                                  sigma_s=params["sigma_s"], omega=params["omega"]).to(device)


def _subset_index(subset, n: int) -> np.ndarray:
    if subset is None:
        return np.arange(n)
    if isinstance(subset, slice):
        return np.arange(n)[subset]
    return np.sort(np.asarray(subset, np.int64))


def run_acom(peaks, calibration: dict, device: str, *, subset=None, params: dict | None = None,
             refine: bool = True) -> dict:
    """Harmonic ACOM of step 3 on the calibrated peaks.

    1. Keep the patterns of ``subset`` (flat indices; default: the whole
       scan) with at least 4 peaks.
    2. ``params=None``: ``select_plan_parameters`` on 3000 of them (seed 0,
       2 deg zones, four matches) chooses (delta, sigma_s, omega).
       Otherwise use ``params``.
    3. Build the m-3m plan at 1 deg, match with 2 slots, and refine slot 0
       with Eq. (7) (``refine=True``).

    Returns ``sel``, ``quat`` (refined slot 0), ``quat_coarse`` (N, 2, 4),
    ``corr``, ``corr_coarse``, the plan parameters and scores, the shell
    check and the timings.
    """
    from dataclasses import asdict

    from scatterem.reconstruction.crystallography.acom import (
        check_shell_calibration,
        match_orientations,
        refine_orientations,
        select_plan_parameters,
    )

    dev = device
    pk = calibrated(peaks, calibration)
    n = int(np.prod(pk["scan_shape"]))
    pos = _subset_index(subset, n)
    sel = pos[np.bincount(pk["idx"], minlength=n)[pos] >= MIN_PEAKS]
    lam = wavelength()
    out = {"sel": sel, "n_patterns": int(len(sel)), "n_dropped_q_window": pk["n_dropped"],
           "device": str(dev)}
    t0 = time.time()
    out["calibration_check"] = asdict(check_shell_calibration(table(pk, sel), au_phase()))
    out["check_seconds"] = time.time() - t0
    t0 = time.time()
    if params is None:
        rng = np.random.default_rng(SELECT_SEED)
        sub = np.sort(rng.choice(sel, size=min(SELECT_SUBSAMPLE, len(sel)), replace=False))
        best, scores = select_plan_parameters(table(pk, sub).to(dev), au_phase(dev), lam,
                                              point_group=POINT_GROUP,
                                              zone_step_deg=SELECT_ZONE_STEP)
        params = {"delta": best.delta, "sigma_s": best.sigma_s, "omega": best.omega,
                  "explained": best.explained}
        out["plan_scores"] = {k: float(v) for k, v in scores.items()}
    out["plan_parameters"] = dict(params)
    _sync(dev)
    out["select_seconds"] = time.time() - t0

    t0 = time.time()
    plan = build_plan(dev, params)
    tab = table(pk, sel).to(dev)
    on_gpu = str(dev).startswith("cuda")
    res = match_orientations(tab, [plan], num_matches=NUM_MATCHES,
                             pattern_chunk_size=4096 if on_gpu else 512)
    _sync(dev)
    out["match_seconds"] = time.time() - t0
    out["n_zones"] = int(plan.zones.shape[0])
    out["quat_coarse"] = res.quats.detach().cpu().numpy()
    out["corr_coarse"] = res.corr.detach().cpu().numpy()
    if refine:
        t0 = time.time()
        q_ref = np.zeros((len(sel), 4), np.float32)
        c_ref = np.zeros(len(sel), np.float32)
        for lo in range(0, len(sel), REFINE_CHUNK):
            hi = min(lo + REFINE_CHUNK, len(sel))
            qr, cr = refine_orientations(table(pk, sel[lo:hi]).to(dev), res.quats[lo:hi, 0], plan)
            q_ref[lo:hi], c_ref[lo:hi] = qr.detach().cpu().numpy(), cr.detach().cpu().numpy()
        _sync(dev)
        out["refine_seconds"] = time.time() - t0
        out["quat"], out["corr"] = q_ref, c_ref
    out["patterns_per_s"] = len(sel) / max(out["match_seconds"], 1e-9)
    return out


def run_joint(peaks, calibration: dict, acom: dict, device: str) -> dict:
    """Joint point-process refinement of both match slots (step 3b).

    Fits the detection model on 512 patterns (seed 0) and refines both
    slots of every pattern of ``acom`` jointly. Returns ``quat`` (refined
    slot 0), ``quat_joint`` and the timings.
    """
    from scatterem.reconstruction.crystallography.acom import (
        fit_detection_model,
        refine_orientations_pointprocess,
    )

    dev = device
    pk = calibrated(peaks, calibration)
    plan = build_plan(dev, acom["plan_parameters"], PP_ZONE_STEP)
    tab = table(pk, acom["sel"]).to(dev)
    seeds = torch.from_numpy(np.ascontiguousarray(acom["quat_coarse"], np.float32)).to(dev)
    t0 = time.time()
    sq = None
    try:
        det = fit_detection_model(tab, seeds, plan, subsample=PP_FIT_SUBSAMPLE, seed=PP_FIT_SEED)
    except ValueError as err:
        if "sigma_q" not in str(err):
            raise
        shells = torch.sort(plan.q_shells.double().flatten()).values
        sq = 0.99 * 0.5 * float(shells.diff().min())
        det = fit_detection_model(tab, seeds, plan, sigma_q=sq, subsample=PP_FIT_SUBSAMPLE,
                                  seed=PP_FIT_SEED)
    res = refine_orientations_pointprocess(tab, seeds, plan, detection=det, sigma_q=sq)
    _sync(dev)
    qj = res.quats.detach().cpu().numpy().astype(np.float32)
    return {"sel": acom["sel"], "quat": np.ascontiguousarray(qj[:, 0]), "quat_joint": qj,
            "sigma_q": sq, "seconds": time.time() - t0}


# ----------------------------------------------------------------- step 5
def random_quats(n: int, rng: np.random.Generator) -> np.ndarray:
    q = rng.normal(size=(n, 4))
    return (q / np.linalg.norm(q, axis=1, keepdims=True)).astype(np.float32)


def _measured(pk: dict, sel: np.ndarray):
    order = np.argsort(pk["idx"], kind="stable")
    idx, q = pk["idx"][order], pk["q"][order]
    start = np.searchsorted(idx, sel)
    stop = np.searchsorted(idx, sel, side="right")
    counts = stop - start
    pad = max(int(counts.max()) if len(counts) else 1, 1)
    meas = np.full((len(sel), pad, 2), -1e3)
    rows = np.repeat(np.arange(len(sel)), counts)
    cols = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
    if counts.sum():
        meas[rows, cols] = np.concatenate([q[a:b] for a, b in zip(start, stop)])
    return meas, counts


def explained(pk: dict, sel: np.ndarray, quats: np.ndarray, tol: float, dev: str) -> np.ndarray:
    """Per-pattern fraction of measured peaks within ``tol`` of a predicted spot.

    ``quats`` is (N, 4), or (N, K, 4): then a peak counts when a spot of any
    of the K orientations lies within ``tol``. A zero quaternion is an empty
    slot (K form only). Step 5's ``explained``.
    """
    from scatterem.reconstruction.crystallography.acom.delta import _predicted_spots

    phase = au_phase()
    lam = wavelength()
    meas, counts = _measured(pk, sel)
    union = quats.ndim == 3
    out = np.zeros(len(sel))
    for lo in range(0, len(sel), EXPLAINED_CHUNK):
        hi = min(lo + EXPLAINED_CHUNK, len(sel))
        m = torch.from_numpy(meas[lo:hi]).to(dev)
        best = None
        for k in range(quats.shape[1] if union else 1):
            qk = np.ascontiguousarray(quats[lo:hi, k] if union else quats[lo:hi])
            qd, keep = _predicted_spots(torch.from_numpy(qk).to(dev), phase, lam, S_CUT)
            if union:
                ok = np.abs(qk).sum(1) > 0
                keep = keep & torch.from_numpy(ok).to(dev)[:, None]
            qd = torch.where(keep[..., None], qd, torch.full_like(qd, 1e3))
            d = torch.cdist(m, qd).min(dim=2).values
            best = d if best is None else torch.minimum(best, d)
        out[lo:hi] = ((best < tol).sum(1).double().cpu().numpy()) / counts[lo:hi]
    return out


def explained_stats(peaks, calibration: dict, acom: dict, device: str, *,
                    joint: dict | None = None, tol: float | None = None) -> dict:
    """Step 5: explained fraction of the coarse, refined, joint and random
    orientations, one per pattern and with the two slots.

    ``tol`` defaults to 3 x the radial scatter of the patterns of ``acom``
    (step 5's rule); a subset run passes ``TOL``, the whole-scan value.
    Returns the per-pattern arrays and the summary of step 5.
    """
    from scatterem.reconstruction.crystallography.acom.delta import radial_scatter

    dev = device
    pk = calibrated(peaks, calibration)
    sel = acom["sel"]
    if tol is None:
        tol = 3.0 * radial_scatter(table(pk, sel), au_phase())
    a = {"coarse": explained(pk, sel, np.ascontiguousarray(acom["quat_coarse"][:, 0]), tol, dev),
         "refined": explained(pk, sel, acom["quat"], tol, dev),
         "random": explained(pk, sel, random_quats(len(sel), np.random.default_rng(0)), tol, dev)}
    rng = np.random.default_rng(1)
    a["coarse_k2"] = explained(pk, sel, np.ascontiguousarray(acom["quat_coarse"][:, :2]), tol, dev)
    a["random_k2"] = explained(
        pk, sel, np.stack([random_quats(len(sel), rng) for _ in range(2)], 1), tol, dev)
    if joint is not None:
        a["joint"] = explained(pk, sel, joint["quat"], tol, dev)
        a["joint_k2"] = explained(pk, sel, np.ascontiguousarray(joint["quat_joint"][:, :2]),
                                  tol, dev)
    s = {"tol": float(tol), "n_patterns": int(len(sel))}
    for k, v in a.items():
        s[f"{k}_median"] = float(np.median(v))
        s[f"{k}_mean"] = float(v.mean())
        s[f"{k}_ge_half"] = float(np.mean(v >= 0.5))
    return {"arrays": a, "summary": s}


def near_axis(v: np.ndarray, axis, deg: float = 10.0) -> float:
    """Share of directions ``v`` within ``deg`` of the cubic family of ``axis``."""
    a = np.array(axis, float) / np.linalg.norm(axis)
    d = np.sort(np.abs(v), axis=1)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return float(np.mean(d @ np.sort(a) >= np.cos(np.radians(deg))))


def beam_stats(quats: np.ndarray) -> dict:
    """Share of beam directions within 10 deg of [001], [101], [111]."""
    from . import style

    beam = style.beam_in_crystal(np.ascontiguousarray(quats))
    return {z: near_axis(beam, ax) for z, ax in
            (("001", (0, 0, 1)), ("101", (0, 1, 1)), ("111", (1, 1, 1)))}


def random_beam_stats() -> dict:
    v = np.random.default_rng(0).normal(size=(200000, 3))
    return {z: near_axis(v, ax) for z, ax in
            (("001", (0, 0, 1)), ("101", (0, 1, 1)), ("111", (1, 1, 1)))}


# ----------------------------------------------------------------- step 6
def _halves(off, idx, val, gen, dev):
    """Dense halves A and B of a block: binomial thinning of the events (step 6)."""
    n = len(off) - 1
    sy, sx = SIG_SHAPE
    frame = torch.from_numpy(np.repeat(np.arange(n), np.diff(off))).to(dev)
    flat = frame * (sy * sx) + torch.from_numpy(idx.astype(np.int64)).to(dev)
    c = torch.from_numpy(val.astype(np.float32)).to(dev)
    a = torch.binomial(c, torch.full_like(c, 0.5), generator=gen)
    out = []
    for v in (a, c - a):
        d = torch.zeros(n * sy * sx, device=dev)
        d.index_add_(0, flat, v)
        out.append(d.view(n, sy, sx))
    return out


def split_detect_block(rows: slice = RAW_ROWS, device: str = "cuda", *,
                       reader: RawCSR | None = None, info: dict | None = None) -> dict:
    """Step 6 on the raw frames of the scan rows ``rows``: halves A and B.

    The thinning draws come from one generator (seed 12345) that steps
    through the scan from frame 0 in blocks of 1024 frames. This function
    does the same from frame 0 (``rows`` must start at row 0) and thins
    whole blocks, so it gets the draws of the paper run if the device draws
    the same numbers (the paper run used a GPU). Thresholds: ``split.json``
    (deposited).
    Returns {"A": peak list, "B": peak list} over the whole scan shape.
    """
    t0 = time.time()
    dev = device
    r = reader or RawCSR()
    cfg = _json("split")
    thr = {"A": cfg["thr_low"], "B": cfg["thr_std"]}
    c0, live, yy, xx, tpl = _detector(dev)
    pos = rows_positions(rows)
    if pos[0] != 0:
        raise ValueError("the split draws repeat the paper run only from frame 0: start at row 0")
    gen = torch.Generator(device=dev).manual_seed(SPLIT_SEED)
    acc = {h: {"idx": [], "off": [], "int": []} for h in "AB"}
    # whole 1024-frame blocks, as the paper run drew them; rows outside are dropped
    end = min(-(-(int(pos[-1]) + 1) // DETECT_BLOCK) * DETECT_BLOCK, r.n_frames)
    for lo in range(0, end, DETECT_BLOCK):
        hi = min(lo + DETECT_BLOCK, end)
        for h, frames in zip("AB", _halves(*r.block(lo, hi), gen, dev)):
            pi, p, inten, c = _detect(frames, c0, live, yy, xx, tpl, thr[h], max_peaks=2000)
            acc[h]["idx"].append((pi + lo).cpu().numpy())
            acc[h]["off"].append((p - c[pi]).cpu().numpy())
            acc[h]["int"].append(inten.cpu().numpy())
    out = {}
    for h, a in acc.items():
        idx = np.concatenate(a["idx"])
        m = idx <= pos[-1]
        out[h] = _plist(idx[m], np.concatenate(a["off"])[m], np.concatenate(a["int"])[m])
    if info is not None:
        info.update({"thresholds": thr, "rows": (rows.start, rows.stop), "positions": pos,
                     "bytes_read": r.bytes_read, "seconds": time.time() - t0})
    return out


def load_split_peaks(half: str):
    """Deposited step-6 peaks of half ``"A"`` (threshold thr_low), ``"B"``
    (thr_std) or step-6b NLSTEM peaks ``"Anl"``, as a peak list (px)."""
    p = _load_npz({"A": "peaks_A", "B": "peaks_B", "Anl": "peaks_Anl"}[half])
    return _plist(p["idx"], p["offset_px"], p["intensity"], p["scan_shape"])


# ----------------------------------------------------------------- steps 7, 8
def load_half(path_key: str, thr, calibration: dict, rows: slice | None = None) -> dict:
    """Calibrated peaks of a deposited list above ``thr``, inside Q_WINDOW.

    For ``"peaks_Anl"`` ``thr`` is ``"std"`` or ``"low"`` (the thresholds of
    step 6b depend on the number of averaged patterns). ``rows`` keeps a band
    of scan rows and renumbers it as a scan of its own.
    """
    from scatterem.reconstruction.crystallography.acom import correct_ellipticity

    p = _load_npz(path_key)
    if path_key == "peaks_Anl":
        keep = p["pass_std"] if thr == "std" else np.ones(len(p["idx"]), bool)
    else:
        keep = p["intensity"] > thr
    ell = calibration["ellipse_fit"]
    q = correct_ellipticity(torch.from_numpy(p["offset_px"][keep].astype(np.float64)),
                            (ell["a"], ell["b"])).numpy() * calibration["dk"]
    r = np.linalg.norm(q, axis=1)
    m = (r > Q_WINDOW[0]) & (r < Q_WINDOW[1])
    out = {"idx": p["idx"][keep][m], "q": q[m].astype(np.float32),
           "intensity": p["intensity"][keep][m],
           "scan_shape": tuple(int(v) for v in p["scan_shape"])}
    return out if rows is None else _band(out, rows)


def _band(pk: dict, rows: slice) -> dict:
    ny, nx = pk["scan_shape"]
    r0, r1 = rows.indices(ny)[:2]
    keep = (pk["idx"] >= r0 * nx) & (pk["idx"] < r1 * nx)
    return {"idx": pk["idx"][keep] - r0 * nx, "q": pk["q"][keep],
            "intensity": pk["intensity"][keep], "scan_shape": (r1 - r0, nx), "row0": r0}


def harmonics(pk: dict, plan, dev) -> torch.Tensor:
    """Normalised harmonic coefficients X (N, S, K) of every scan position."""
    from scatterem.reconstruction.crystallography.acom._harmonic_match import _table_harmonics
    from scatterem.reconstruction.crystallography.acom.harmonics import two_sided_norm

    n = int(np.prod(pk["scan_shape"]))
    x = _table_harmonics(table(pk, np.arange(n)).to(dev), plan)
    return x / two_sided_norm(x).clamp_min(1e-20)[:, None, None]


def _inner(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    w = torch.full((a.shape[-1],), 2.0, device=a.device)
    w[0] = 1.0
    return ((a * b.conj()).real * w).flatten(1).sum(1)


def nl_average(x: torch.Tensor, shape, h: float) -> torch.Tensor:
    """Similarity-weighted average of X over the (2R+1)^2 window (harmonic averaging)."""
    ny, nx = shape
    g = x.view(ny, nx, *x.shape[1:])
    out = torch.zeros_like(g)
    for dy, dx in itertools.product(range(-RADIUS, RADIUS + 1), repeat=2):
        ys, yd = slice(max(dy, 0), ny + min(dy, 0)), slice(max(-dy, 0), ny + min(-dy, 0))
        xs, xd = slice(max(dx, 0), nx + min(dx, 0)), slice(max(-dx, 0), nx + min(-dx, 0))
        a, b = g[yd, xd], g[ys, xs]
        s = _inner(a.reshape(-1, *x.shape[1:]), b.reshape(-1, *x.shape[1:])).view(a.shape[:2])
        wgt = torch.ones_like(s) if np.isinf(h) else torch.exp(-(1.0 - s).clamp_min(0) / h)
        out[yd, xd] += wgt[..., None, None] * b
    return out.view_as(x)


def _match(x: torch.Tensor, plan) -> torch.Tensor:
    from scatterem.reconstruction.crystallography.acom._harmonic_match import _match_harmonics

    q, _, _, _ = _match_harmonics(x, plan, min_zone_sep_deg=5.0)
    return q


def _candidates(x: torch.Tensor, plan, k: int = N_CAND):
    """K best (quat (N,K,4), corr (N,K)) per pattern, zones >= 5 deg apart."""
    from scatterem.reconstruction.crystallography.acom._harmonic_match import (
        _orientation_from_zone_gamma,
    )
    from scatterem.reconstruction.crystallography.acom._matching_math import (
        correlate_plan,
        parabolic_subbin,
    )

    zones = plan.zones.to(x.device).float()
    qs, cs = [], []
    for lo in range(0, x.shape[0], CAND_CHUNK):
        c, cm = correlate_plan(x[lo: lo + CAND_CHUNK], plan)
        st = torch.stack([c, cm], 1)
        per = st.amax(-1)
        bq, bc = [], []
        for _ in range(k):
            flat = per.flatten(1).argmax(1)
            mir, z = flat // per.shape[2], flat % per.shape[2]
            b = torch.arange(st.shape[0], device=x.device)
            cg = st[b, mir, z]
            gi = cg.argmax(-1, keepdim=True)
            gam = (gi.squeeze(-1).float() + parabolic_subbin(cg, gi).squeeze(-1)) * (
                2 * torch.pi / plan.n_gamma)
            bq.append(_orientation_from_zone_gamma(plan, z, gam, mir))
            bc.append(cg.gather(-1, gi).squeeze(-1).clamp_min(0))
            near = (zones[z] @ zones.T).clamp(-1, 1) > np.cos(np.radians(5.0))
            per = per.masked_fill(near[:, None, :], -1.0)
        qs.append(torch.stack(bq, 1))
        cs.append(torch.stack(bc, 1))
    return torch.cat(qs), torch.cat(cs)


def _cubic_quats(dev) -> torch.Tensor:
    from scipy.spatial.transform import Rotation

    m = [np.array(p) for p in itertools.permutations(np.eye(3))]
    mats = [np.diag(s) @ p for p in m for s in itertools.product((1, -1), repeat=3)
            if np.linalg.det(np.diag(s) @ p) > 0]
    q = Rotation.from_matrix(np.array(mats)).as_quat()[:, [3, 0, 1, 2]]
    return torch.from_numpy(q).float().to(dev)


def _qmul(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz,
                        aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw], -1)


def misorientation(qa, qb, sym) -> torch.Tensor:
    """Cubic disorientation angle (deg) of crystal->lab quaternions, broadcast."""
    sign = torch.tensor([1.0, -1, -1, -1], device=qa.device)
    rel = _qmul(qa * sign, qb)
    w = (rel[..., None, :] * sym * sign).sum(-1)
    return torch.rad2deg(2 * torch.arccos(w.abs().amax(-1).clamp(max=1.0)))


def _mrf(quats, corr, shape, beta, sym) -> torch.Tensor:
    """Checkerboard ICM over the K candidates; returns the chosen quaternion (N, 4)."""
    ny, nx = shape
    k = quats.shape[1]
    qg, cg = quats.view(ny, nx, k, 4), corr.view(ny, nx, k)
    lab = torch.zeros(ny, nx, dtype=torch.long, device=quats.device)
    yy, xx = torch.meshgrid(torch.arange(ny, device=quats.device),
                            torch.arange(nx, device=quats.device), indexing="ij")
    if beta == 0:
        return qg[yy, xx, lab].view(-1, 4)
    pr = (misorientation(qg[:, :-1, :, None], qg[:, 1:, None, :], sym) / THETA_DEG).clamp(max=1)
    pd = (misorientation(qg[:-1, :, :, None], qg[1:, :, None, :], sym) / THETA_DEG).clamp(max=1)
    for _ in range(ICM_SWEEPS):
        for colour in (0, 1):
            e = -cg.clone()
            e[:, 1:] += beta * pr.gather(2, lab[:, :-1, None, None].expand(-1, -1, 1, k)).squeeze(2)
            e[:, :-1] += beta * pr.gather(3, lab[:, 1:, None, None].expand(-1, -1, k, 1)).squeeze(3)
            e[1:, :] += beta * pd.gather(2, lab[:-1, :, None, None].expand(-1, -1, 1, k)).squeeze(2)
            e[:-1, :] += beta * pd.gather(3, lab[1:, :, None, None].expand(-1, -1, k, 1)).squeeze(3)
            upd = (yy + xx) % 2 == colour
            lab = torch.where(upd, e.argmin(-1), lab)
    return qg[yy, xx, lab].view(-1, 4)


def _score(pkB, quats_all, has, rows_half, dev) -> dict:
    n = len(has)
    nB = np.bincount(pkB["idx"], minlength=n)
    pos = np.flatnonzero((nB >= 3) & rows_half)
    got = pos[has[pos]]
    frac = np.zeros(len(pos))
    if len(got):
        frac[np.searchsorted(pos, got)] = explained(pkB, got, np.ascontiguousarray(quats_all[got]),
                                                    TOL, dev)
    return {"n_eval": len(pos), "coverage": float(has[pos].mean()) if len(pos) else float("nan"),
            "frac_mean": float(frac.mean()), "frac_median": float(np.median(frac)),
            "explained_peaks_mean": float((frac * nB[pos]).mean()),
            "share_ge_half": float(np.mean(frac >= 0.5))}


def interior(row0: int, ny: int, margin: int, nx: int = SCAN_SHAPE[1]) -> np.ndarray:
    """Positions of a band of ``ny`` scan rows from ``row0`` that lie at least
    ``margin`` rows from a band edge inside the scan (scan edges do not count)."""
    srow = np.repeat(np.arange(row0, row0 + ny), nx)
    lo_ok = (srow >= row0 + margin) | (row0 == 0)
    hi_ok = (srow < row0 + ny - margin) | (row0 + ny == SCAN_SHAPE[0])
    return lo_ok & hi_ok


def split_eval(device: str, *, calibration: dict | None = None, params: dict = PLAN_PARAMS,
               rows: slice | None = None, search: bool = True, margin: int = 0) -> dict:
    """The split-half test of step 7 on the deposited split peaks.

    Every method sees only half A (raw match, NLSTEM peaks, harmonic
    averaging, candidate MRF on raw and on averaged coefficients, random)
    and is scored on the half-B peaks. ``search=True`` runs step 7's grid
    (h; beta), tuned on scan rows < 200 and reported on rows >= 200.
    ``search=False`` runs only the settings of ``SPLIT_CHOICE``. ``rows``
    keeps a band of scan rows (a CPU subset); the tune / test split stays
    at scan row 200. ``margin`` drops the positions within that many rows of
    a band edge from the scores: averaging and the MRF see no neighbours
    beyond the band, so the orientations there differ from a whole-scan run.

    Returns step 7's log (``results`` per method, choices), the orientations
    of the five kept methods (``saved``), and the numbers of
    ``fig_au_gemini_harm.py`` (``fig``: per method, the explained fraction of
    half-B peaks on the test positions).
    """
    dev = device
    cal = calibration or load_calibration()
    cfg = _json("split")
    plan = build_plan(dev, params)
    sym = _cubic_quats(dev)
    A_std = load_half("peaks_A", cfg["thr_std"], cal, rows)
    A_low = load_half("peaks_A", cfg["thr_low"], cal, rows)
    pkB = load_half("peaks_B", cfg["thr_std"], cal, rows)
    ny, nx = pkB["scan_shape"]
    n = ny * nx
    row0 = pkB.get("row0", 0)
    srow = np.arange(n) // nx + row0  # scan row of each position
    inner = interior(row0, ny, margin)
    tune, test = inner & (srow < SCAN_SHAPE[0] // 2), inner & (srow >= SCAN_SHAPE[0] // 2)
    log: dict = {"thr": {k: cfg[k] for k in ("thr_std", "thr_low")}, "tol": TOL,
                 "rows": None if rows is None else (rows.start, rows.stop), "search": search}
    res: dict = {}
    saved: dict = {}
    t0 = time.time()

    def record(name, q, has):
        q = q.detach().cpu().numpy() if torch.is_tensor(q) else q
        res[name] = {"tune": _score(pkB, q, has, tune, dev), "test": _score(pkB, q, has, test, dev)}
        if "raw" in saved:
            res[name]["test_raw_positions"] = _score(pkB, q, has & saved["raw"][1],
                                                     test & saved["raw"][1], dev)
        saved[name] = (q, has)

    def best_of(names):
        return max(names, key=lambda k: res[k]["tune"]["explained_peaks_mean"])

    nA = np.bincount(A_std["idx"], minlength=n)
    sel = nA >= MIN_PEAKS
    x_std = harmonics(A_std, plan, dev)
    q_raw = np.zeros((n, 4), np.float32)
    q_raw[sel] = _match(x_std[torch.from_numpy(sel).to(dev)], plan).cpu().numpy()
    record("raw", q_raw, sel)
    record("random", random_quats(n, np.random.default_rng(0)), np.ones(n, bool))

    for lvl in (("std", "low") if search else (SPLIT_CHOICE["nlstem"],)):
        pn = load_half("peaks_Anl", lvl, cal, rows)
        s_nl = np.bincount(pn["idx"], minlength=n) >= MIN_PEAKS
        q_nl = np.zeros((n, 4), np.float32)
        q_nl[s_nl] = _match(harmonics(pn, plan, dev)[torch.from_numpy(s_nl).to(dev)],
                            plan).cpu().numpy()
        record(f"nlstem[{lvl}]", q_nl, s_nl)
    best_nl = best_of([k for k in res if k.startswith("nlstem[")])
    log["nlstem_best"] = best_nl[7:-1]

    from scatterem.reconstruction.crystallography.acom.harmonics import two_sided_norm

    x_low = harmonics(A_low, plan, dev)
    grid = ([(s, h) for s in ("std", "low") for h in H_GRID] if search
            else [SPLIT_CHOICE["harm"]])
    for src, h in grid:
        xb = nl_average(x_std if src == "std" else x_low, (ny, nx), h)
        record(f"harm[{src},h={h}]", _match(xb, plan), (two_sided_norm(xb) > 0).cpu().numpy())
    best_h = best_of([k for k in res if k.startswith("harm[")])
    src_h, h_h = best_h[5:-1].split(",h=")
    log["harm_best"] = [src_h, float(h_h)]
    xb = nl_average(x_std if src_h == "std" else x_low, (ny, nx), float(h_h))

    for src, xx_ in (("raw", x_std), ("harm", xb)):
        qc, cc = _candidates(xx_, plan)
        cc = torch.where(torch.isfinite(cc), cc, torch.zeros_like(cc))
        has = (cc[:, 0] > 0).cpu().numpy()
        betas = BETA_GRID if search else (SPLIT_CHOICE[f"mrf_{src}"],)
        for beta in betas:
            record(f"mrf[{src},beta={beta}]", _mrf(qc, cc, (ny, nx), beta, sym), has)
        log[f"mrf_{src}_best_beta"] = float(best_of(
            [k for k in res if k.startswith(f"mrf[{src},")]).split("beta=")[1][:-1])
    log["results"] = res
    keep = ["raw", best_nl, best_h, f"mrf[raw,beta={log['mrf_raw_best_beta']}]",
            f"mrf[harm,beta={log['mrf_harm_best_beta']}]"]
    log["seconds"] = time.time() - t0
    log["saved"] = {k: saved[k] for k in keep}
    log["scan_shape"] = (ny, nx)
    log["row0"] = row0
    log["fig"] = _fig6_numbers(log, pkB, test, dev)
    log["test"], log["margin"] = test, margin
    return log


def split_reference(rows: slice | None, calibration: dict | None, device: str, *,
                    margin: int = 0) -> dict:
    """The deposited 0.6.0 split orientations (five kept methods) of the
    same band, scored by the same code as :func:`split_eval`."""
    dev = device
    cal = calibration or load_calibration()
    cfg = _json("split")
    pkB = load_half("peaks_B", cfg["thr_std"], cal, rows)
    ny, nx = pkB["scan_shape"]
    n = ny * nx
    row0 = pkB.get("row0", 0)
    d = _load_npz("split_orient")
    names = [str(x) for x in d["names"]]
    lo = row0 * nx
    saved = {k: (d["quats"][i][lo: lo + n], d["has"][i][lo: lo + n].astype(bool))
             for i, k in enumerate(names)}
    srow = np.arange(n) // nx + row0
    inner = interior(row0, ny, margin)
    tune, test = inner & (srow < SCAN_SHAPE[0] // 2), inner & (srow >= SCAN_SHAPE[0] // 2)
    res = {}
    for k, (q, has) in saved.items():
        res[k] = {"tune": _score(pkB, q, has, tune, dev), "test": _score(pkB, q, has, test, dev),
                  "test_raw_positions": _score(pkB, q, has & saved["raw"][1],
                                               test & saved["raw"][1], dev)}
    q_rnd = random_quats(n, np.random.default_rng(0))
    res["random"] = {"test_raw_positions": _score(pkB, q_rnd, saved["raw"][1],
                                                  test & saved["raw"][1], dev)}
    log = {"results": res, "saved": saved, "scan_shape": (ny, nx), "row0": row0,
           "nlstem_best": names[1][7:-1], "harm_best": [names[2][5:-1].split(",h=")[0],
                                                        float(names[2].split("h=")[1][:-1])],
           "mrf_raw_best_beta": float(names[3].split("beta=")[1][:-1]),
           "mrf_harm_best_beta": float(names[4].split("beta=")[1][:-1])}
    log["fig"] = _fig6_numbers(log, pkB, test, dev)
    log["test"], log["margin"] = test, margin
    return log


def _fig6_numbers(log: dict, pkB: dict, test: np.ndarray, dev: str) -> dict:
    """Numbers of ``fig_au_gemini_harm.py``: test rows, half-B peaks."""
    n = len(test)
    nB = np.bincount(pkB["idx"], minlength=n)
    raw_has = log["saved"]["raw"][1]
    pos = np.flatnonzero((nB >= 3) & test)
    rawpos = pos[raw_has[pos]]
    frac, nums = {}, {}
    for key, *_ in FIG6_METHODS:
        if key not in log["saved"]:
            continue
        q, has = log["saved"][key]
        f = np.zeros(len(pos))
        got = has[pos]
        f[got] = explained(pkB, pos[got], np.ascontiguousarray(q[pos[got]]), TOL, dev)
        frac[key] = f
        on_raw = raw_has[pos]
        nums[key] = {"all_peaks": float((f * nB[pos]).mean()),
                     "raw_peaks": float((f * nB[pos])[on_raw].mean()),
                     "raw_frac_mean": float(f[on_raw].mean()),
                     "raw_ge_half": float(np.mean(f[on_raw] >= 0.5)),
                     "coverage": float(got.mean())}
    rnd = np.random.default_rng(0).normal(size=(len(rawpos), 4)).astype(np.float32)
    rnd /= np.linalg.norm(rnd, axis=1, keepdims=True)
    f_rnd = explained(pkB, rawpos, rnd, TOL, dev)
    nums["random_raw_frac_mean"] = float(f_rnd.mean())
    nums["n_eval_test"], nums["n_eval_test_raw"] = len(pos), len(rawpos)
    return {"numbers": nums, "frac": frac, "frac_random": f_rnd, "raw_on_pos": raw_has[pos]}


def harm_full(peaks, calibration: dict, acom: dict, device: str, *,
              params: dict = PLAN_PARAMS, rows: slice | None = None, margin: int = 0) -> dict:
    """Harmonic averaging on the full counts (step 8).

    Uses the deposited low-threshold peaks of the full counts (``thr_low`` =
    12.5, ``harm_probe.json``), averages the normalised coefficients over
    the 5 x 5 window (h = 0.3) and matches every position. Scores the
    averaged map and the raw coarse match of ``acom`` on the step-1 peaks of
    ``peaks`` (positions with >= 3 of them). ``rows``: a band of scan rows;
    ``interior`` in the result marks the positions at least ``margin`` rows
    from a band edge.
    """
    from scatterem.reconstruction.crystallography.acom.harmonics import two_sided_norm

    dev = device
    t0 = time.time()
    cfg = _json("harm_probe")
    plan = build_plan(dev, params)
    low = load_half("peaks_low", cfg["thr_low"], calibration, rows)
    ny, nx = low["scan_shape"]
    n = ny * nx
    row0 = low.get("row0", 0)
    xb = nl_average(harmonics(low, plan, dev), (ny, nx), H_FULL)
    has = (two_sided_norm(xb) > 0).cpu().numpy()
    q = np.zeros((n, 4), np.float32)
    q[has] = _match(xb[torch.from_numpy(has).to(dev)], plan).cpu().numpy()
    _sync(dev)
    t_match = time.time() - t0

    pk = calibrated(peaks, calibration)
    if rows is not None:
        pk = _band(pk, rows)
    s = acom["sel"] - row0 * nx
    ok = (s >= 0) & (s < n)
    q_raw = np.zeros((n, 4), np.float32)
    q_raw[s[ok]] = acom["quat_coarse"][ok, 0]
    has_raw = np.zeros(n, bool)
    has_raw[s[ok]] = True
    npk = np.bincount(pk["idx"], minlength=n)
    ev = np.flatnonzero(npk >= 3)
    fr = {}
    for name, qq, hh in (("raw", q_raw, has_raw), ("harm", q, has)):
        f = np.zeros(len(ev))
        got = hh[ev]
        f[got] = explained(pk, ev[got], np.ascontiguousarray(qq[ev[got]]), TOL, dev)
        fr[name] = f
    both = has_raw[ev]
    summary = {"thr_low": cfg["thr_low"], "h": H_FULL, "tol": TOL,
               "mean_peaks_low": float(len(low["idx"]) / n), "n_eval": len(ev),
               "coverage_raw": float(both.mean()), "coverage_harm": float(has[ev].mean()),
               "match_seconds": t_match, "seconds": time.time() - t0}
    for name, f in fr.items():
        summary[name] = {"frac_mean": float(f.mean()), "frac_median": float(np.median(f)),
                         "share_ge_half": float(np.mean(f >= 0.5)),
                         "explained_peaks_mean": float((f * npk[ev]).mean())}
    return {"quat": q, "has": has, "quat_raw": q_raw, "has_raw": has_raw, "eval_idx": ev,
            "frac_raw": fr["raw"], "frac_harm": fr["harm"], "scan_shape": (ny, nx),
            "row0": row0, "interior": interior(row0, ny, margin), "summary": summary}


# ----------------------------------------------------------------- numbers
def numbers(*, peaks: dict | None = None, positions: np.ndarray | None = None,
            calibration: dict | None = None, acom: dict | None = None,
            expl: dict | None = None, joint: dict | None = None, harm: dict | None = None,
            split: dict | None = None) -> dict[str, float]:
    """The Au numbers of section 3.5 and Table S5, in the units the paper prints.

    Every argument is optional; the keys that the given inputs cannot give
    are left out. ``positions`` restricts the peak counts (a subset run).
    Fractions are in percent; held-out peaks are per pattern.
    """
    v: dict[str, float] = {}
    if peaks is not None:
        c = counts_of(peaks)
        c = c if positions is None else c[positions]
        v["peaks/frac-ge4"] = 100 * float(np.mean(c >= MIN_PEAKS))
    if calibration is not None:
        v["cal/dk"] = calibration["dk"]
        v["cal/max-ring-residual"] = 100 * max(abs(r) for r in calibration["residuals"])
    if acom is not None:
        v["acom/n-patterns"] = float(acom["n_patterns"])
        pp = acom["plan_parameters"]
        for k in ("delta", "sigma_s", "omega"):
            v[f"plan/{k}"] = pp[k]
        if "plan_scores" in acom:
            v["plan/explained"] = 100 * pp["explained"]
            v["plan/explained-default"] = 100 * acom["plan_scores"][(pp["delta"], *DEFAULT_SO)]
        beams = {"coarse": acom["quat_coarse"][:, 0]}
        if "quat" in acom:
            beams["refined"] = acom["quat"]
        if joint is not None:
            beams["joint"] = joint["quat"]
        if harm is not None:
            beams["map"] = harm["quat"][harm["has"] & harm["interior"]]
        for m, q in beams.items():
            for z, x in beam_stats(q).items():
                v[f"beam/{m}/{z}"] = 100 * x
        for z, x in random_beam_stats().items():
            v[f"beam/random/{z}"] = 100 * x
    if expl is not None:
        s = expl["summary"]
        for m in ("coarse", "refined", "joint", "random", "coarse-k2", "random-k2"):
            k = m.replace("-", "_")
            if f"{k}_median" not in s:
                continue
            v[f"expl/{m}/median"] = 100 * s[f"{k}_median"]
            v[f"expl/{m}/mean"] = 100 * s[f"{k}_mean"]
            v[f"expl/{m}/ge-half"] = 100 * s[f"{k}_ge_half"]
    if split is not None:
        f = split["fig"]["numbers"]
        harm_k = next(k for k in f if k.startswith("harm["))
        nl = next(k for k in f if k.startswith("nlstem["))
        mrf = next(k for k in f if k.startswith("mrf["))
        v.update({
            "split/n-eval-test": float(f["n_eval_test"]),
            "split/raw-unindexed": 100 * (1 - f["raw"]["coverage"]),
            "split/nlstem-coverage": 100 * f[nl]["coverage"],
            "split/held-out/harm": f[harm_k]["raw_peaks"], "split/held-out/raw": f["raw"]["raw_peaks"],
            "split/held-out/nlstem": f[nl]["raw_peaks"], "split/held-out/mrf": f[mrf]["raw_peaks"],
            "split/held-out/random": split["results"]["random"]["test_raw_positions"][
                "explained_peaks_mean"],
            "split/random-frac": f["random_raw_frac_mean"],
            "split/ge-half/raw": 100 * f["raw"]["raw_ge_half"],
            "split/ge-half/harm": 100 * f[harm_k]["raw_ge_half"],
            "split/all/harm": f[harm_k]["all_peaks"], "split/all/raw": f["raw"]["all_peaks"],
            "split/choice/harm-h": float(split["harm_best"][1]),
            "split/choice/harm-low": float(split["harm_best"][0] == "low"),
            "split/choice/mrf-beta": float(split["mrf_raw_best_beta"]),
            "split/choice/nlstem-low": float(split["nlstem_best"] == "low"),
        })
    return {k: float(x) for k, x in v.items()}


def load_expected() -> dict:
    """``expected/au_sem.json``: the 0.6.0 values, the paper values, tolerances."""
    from importlib.resources import files

    return json.loads(files("acom2d_repro").joinpath("expected/au_sem.json").read_text())


def from_reference(device: str) -> dict[str, float]:
    """The numbers of the deposited 0.6.0 results only (no matching).

    Uses the deposited peaks, calibration, step-3 log and orientations
    (step 3, 3b, 7, 8) and scores them with this module's code. The result
    must equal the 0.6.0 values of ``expected/au_sem.json``: a check of the
    scoring and counting code.
    """
    peaks = load_peaks()
    cal = load_calibration()
    log = load_log()
    ref = load_reference()
    acom = {"sel": ref["sel"], "n_patterns": len(ref["sel"]), "quat": ref["quat"],
            "quat_coarse": ref["quat_coarse"],
            "plan_parameters": log["plan_parameters"],
            "plan_scores": {tuple(json.loads(k.replace("(", "[").replace(")", "]"))): x
                            for k, x in log["plan_scores"].items()}}
    joint = {"quat": load_reference_joint()["quat"],
             "quat_joint": load_reference_joint()["quat_joint"]}
    expl = explained_stats(peaks, cal, acom, device, joint=joint)
    h = _load_npz("harm_orient")
    harm = {"quat": h["quat"], "has": h["has"].astype(bool),
            "interior": np.ones(len(h["has"]), bool)}
    split = split_reference(None, cal, device)
    return numbers(peaks=peaks, calibration=cal, acom=acom, expl=expl, joint=joint, harm=harm,
                   split=split)


# ----------------------------------------------------------------- check
_INPUT_NOTE = {
    "run": "this run",
    "peaks": "counts of the peak lists only",
    "joint": "joint refinement (step 3b)",
    "fixed": "fixed random draws, no data",
}
SAME = "not a check: same inputs on both sides"


def check(got: dict[str, float], *, figure: str, ran: tuple[str, ...] = ("run", "peaks", "joint"),
          raw_rows: tuple[int, int] | None = None,
          expected: dict | None = None) -> tuple[list[dict], str]:
    """Compare ``got`` with the rows of ``expected/au_sem.json`` for ``figure``
    (``"fig5"`` or ``"fig6"``).

    Status: ``ok`` / ``NOT OK`` for values this run computed.
    ``not a check: fixed random draws``: the value needs no data (input
    ``"fixed"``), so it equals the expected value by construction.
    ``ok (from deposited peaks)``: the value depends only on the peak lists,
    and the run used the deposited ones; with ``raw_rows``, the rows of that
    block were detected again. ``loaded, not re-run``: the input of the row
    (``"joint"``) is not in ``ran``. ``not computed``: ``got`` has no value.
    """
    from .check import compare

    exp = {k: e for k, e in (expected or load_expected())["values"].items()
           if e["figure"] == figure}
    have = {k: (e["value"], e["tol"]) for k, e in exp.items() if k in got}
    by_name = {r.name: r for r in compare(got, have)}
    peak_note = ("from deposited peaks" if raw_rows is None else
                 f"rows {raw_rows[0]}-{raw_rows[1] - 1} detected here, other rows deposited")
    rows = []
    for k, e in exp.items():
        r = by_name.get(k)
        if r is None:
            status = "not computed"
        elif e["input"] == "fixed":
            status = "not a check: fixed random draws" + ("" if r.ok else " (differs)")
        elif e["input"] not in ran:
            status = "loaded, not re-run" + ("" if r.ok else " (differs)")
        elif e["input"] == "peaks":
            status = f"ok ({peak_note})" if r.ok else "NOT OK"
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


def is_ok(status: str) -> bool:
    return status.startswith("ok") or (status.startswith(("loaded, not re-run", "not a check"))
                                       and "differs" not in status)


def _subset_table(got: dict, want: dict, tol: dict, statuses: dict) -> tuple[list[dict], str]:
    from .check import compare

    rows = []
    for r in compare(got, {k: (want[k], tol[k]) for k in want if k in got}):
        st = statuses.get(r.name, "run")
        if st == "run":
            status = "ok" if r.ok else "NOT OK"
        elif st == "peaks":
            status = "ok (from deposited peaks)" if r.ok else "NOT OK"
        elif st in ("same", "fixed"):
            status = (SAME if st == "same" else "not a check: fixed random draws") + \
                ("" if r.ok else " (differs)")
        else:
            status = "loaded, not re-run" + ("" if r.ok else " (differs)")
        rows.append({"name": r.name, "got": r.got, "want": r.want, "tol": r.tol, "status": status})
    lines = ["| quantity (subset) | got | deposited 0.6.0, same positions | tol | status |",
             "|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| `{r['name']}` | {r['got']:.6g} | {r['want']:.6g} | {r['tol']:.2g} "
                     f"| {r['status']} |")
    return rows, "\n".join(lines)


def _agreement(qa: np.ndarray, qb: np.ndarray, deg: float) -> float:
    """Percent of pairs whose cubic disorientation is below ``deg``."""
    sym = _cubic_quats("cpu")
    d = misorientation(torch.from_numpy(np.ascontiguousarray(qa)).float(),
                       torch.from_numpy(np.ascontiguousarray(qb)).float(), sym).numpy()
    return 100 * float(np.mean(d < deg)) if d.size else float("nan")


# Subset (CPU) runs: observed bounds, CPU against the deposited GPU run
# (scan rows 190-209, 6,298 patterns): coarse slot 0 differs by > 0.01 deg on
# 0.75 % of the patterns, at most 0.04 deg; Eq. (7) on 22 %, at most 0.08 deg.
# The candidate MRF chooses one of 8 candidates per position: on the CPU,
# near-tie correlations flip 2.7 % of the labels of the inner rows (scan rows
# 176-223), spread evenly over the rows (not an edge effect); its held-out
# score still agrees to 0.002 peaks. Its agreement row wants >= 95 %.
SUBSET_AGREE_DEG = 0.1  # agreement rows: share of matches within this angle (want >= 99 %)
SUBSET_AGREE_MRF_TOL = 5.0  # percentage points below 100 % for the MRF agreement row


def check_subset5(state: dict, device: str = "cpu") -> tuple[list[dict], str]:
    """Check of a Fig. 5 subset run (CPU): the deposited 0.6.0 orientations of
    the same positions go through the same scoring, and their numbers are
    the reference values. Extra rows give the share of subset matches
    within ``SUBSET_AGREE_DEG`` of the deposited ones."""
    exp = load_expected()["values"]
    acom, peaks, cal = state["acom"], state["peaks"], state["calibration"]
    ref, refj = load_reference(), load_reference_joint()
    p = align(ref["sel"], acom["sel"], "deposited step-3 result")
    pj = align(refj["sel"], acom["sel"], "deposited joint refinement")
    racom = {**acom, "quat": ref["quat"][p], "quat_coarse": ref["quat_coarse"][p]}
    rjoint = {"quat": refj["quat"][pj], "quat_joint": refj["quat_joint"][pj]}
    rexpl = explained_stats(peaks, cal, racom, device, joint=rjoint, tol=TOL)
    h = _load_npz("harm_orient")
    harm = state["harm"]
    lo = harm["row0"] * SCAN_SHAPE[1]
    n = len(harm["has"])
    rharm = {"quat": h["quat"][lo: lo + n], "has": h["has"][lo: lo + n].astype(bool),
             "interior": harm["interior"]}
    want = numbers(peaks=peaks, positions=state.get("positions"), acom=racom, expl=rexpl,
                   joint=rjoint, harm=rharm)
    got = numbers(peaks=peaks, positions=state.get("positions"), acom=acom, expl=state["expl"],
                  joint=state.get("joint") or rjoint, harm=harm)
    want = {k: x for k, x in want.items() if k in exp}
    ok = harm["has"] & rharm["has"] & harm["interior"]
    extra = {
        "subset/coarse-within-0.1deg": _agreement(acom["quat_coarse"][:, 0], racom["quat_coarse"][:, 0],
                                                  SUBSET_AGREE_DEG),
        "subset/refined-within-0.1deg": _agreement(acom["quat"], racom["quat"], SUBSET_AGREE_DEG),
        "subset/map-within-0.1deg": _agreement(harm["quat"][ok], rharm["quat"][ok],
                                               SUBSET_AGREE_DEG),
    }
    got.update(extra)
    want.update({k: 100.0 for k in extra})
    tol = {k: exp[k]["tol"] for k in want if k in exp}
    tol.update({k: 1.0 for k in extra})
    statuses = {k: exp[k]["input"] for k in want if k in exp}
    if state.get("joint") is None:
        statuses.update({k: "joint" for k in want if exp.get(k, {}).get("input") == "joint"})
    statuses.update({k: "run" for k in want if exp.get(k, {}).get("input") == "joint"
                     and state.get("joint") is not None})
    # Rows whose got and want come from the same inputs by construction:
    # the plan parameters when the search did not run (both sides read the
    # deposited log), and the random rotations (same peaks, calibration,
    # patterns and seeds on both sides).
    if "plan_scores" not in acom:
        statuses.update({k: "loaded" for k in want if k.startswith("plan/")})
    statuses.update({k: "same" for k in want if k.startswith(("expl/random", "expl/random-k2"))})
    return _subset_table(got, want, tol, statuses)


def check_subset6(state: dict, device: str = "cpu") -> tuple[list[dict], str]:
    """Check of a Fig. 6 subset run (CPU): the deposited 0.6.0 split
    orientations of the same band (interior rows) go through the same
    scoring. Extra rows give the share of interior positions whose
    orientation lies within ``SUBSET_AGREE_DEG`` of the deposited one."""
    exp = load_expected()["values"]
    split = state["split"]
    ref = split_reference(state["rows"], state["calibration"], device, margin=split["margin"])
    choice = {k: v for k, v in numbers(split=split).items() if k.startswith("split/choice/")}
    got = {k: v for k, v in numbers(split=split).items() if not k.startswith("split/choice/")}
    want = {k: v for k, v in numbers(split=ref).items()
            if not k.startswith("split/choice/") and k in exp}
    inner = interior(split["row0"], split["scan_shape"][0], split["margin"])
    extra = {}
    for key, _, _, _ in FIG6_METHODS:
        q, has = split["saved"][key]
        rq, rhas = ref["saved"][key]
        m = has & rhas & inner
        extra[f"subset/{key}-within-0.1deg"] = _agreement(q[m], rq[m], SUBSET_AGREE_DEG)
    got.update(extra)
    want.update({k: 100.0 for k in extra})
    tol = {k: exp[k]["tol"] for k in want if k in exp}
    tol.update({k: SUBSET_AGREE_MRF_TOL if "mrf[" in k else 1.0 for k in extra})
    statuses = {k: exp[k]["input"] for k in want if k in exp}
    # Random rotations on the positions that raw indexes (>= 4 half-A peaks):
    # the same peaks and seeds on both sides.
    statuses.update({k: "same" for k in ("split/held-out/random", "split/random-frac")})
    rows, md = _subset_table(got, want, tol, statuses)
    md += "\n\nSettings held fixed (no search on the CPU): " + ", ".join(
        f"`{k}` = {v:g}" for k, v in choice.items()) + "."
    return rows, md


# ----------------------------------------------------------------- figures
_BOX = {"boxstyle": "round,pad=0.2", "facecolor": "white", "alpha": 0.8, "edgecolor": "none"}
STEP_NM = SCAN_STEP_A / 10
BAR_Q = 0.5  # 1/A
VIEW_PX = 300
FIG6_CROP = (slice(150, 250), slice(150, 250))


def _bare(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def _bar(ax, length, label, vertical):
    from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar

    sb = AnchoredSizeBar(ax.transData, length, label, "lower left", pad=0.25, borderpad=0.4,
                         sep=1.5, color="black", frameon=True, size_vertical=vertical,
                         fontproperties={"size": 5})
    sb.patch.set_facecolor("white")
    sb.patch.set_alpha(0.75)
    sb.patch.set_edgecolor("none")
    ax.add_artist(sb)


def _inlabel(ax, text, loc="upper left", letter=None):
    anchor = None
    if letter is not None:
        anchor = ax.text(0.03, 0.97, letter.upper(), transform=ax.transAxes, ha="left", va="top",
                         fontsize=8, fontweight="bold", color="black", bbox=_BOX, zorder=10)
    if text is None:
        return
    if anchor is not None and loc == "upper left":
        ax.annotate(text, xy=(1, 0.5), xycoords=anchor, xytext=(4, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=5.5, color="black", bbox=_BOX, zorder=10)
        return
    x, ha = (0.03, "left") if "left" in loc else (0.97, "right")
    y, va = (0.97, "top") if "upper" in loc else (0.03, "bottom")
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=5.5, color="black",
            bbox=_BOX, zorder=10)


def _colorbar(fig, im, ax, label):
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.01)
    cb.ax.tick_params(labelsize=5, width=0.4, length=1.5)
    cb.set_label(label, fontsize=5, labelpad=1)


def standard_triangle(v: np.ndarray) -> np.ndarray:
    d = np.sort(np.abs(v), axis=1)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    p = d[:, :2] / (1 + d[:, 2:3])
    return np.stack([p[:, 1], p[:, 0]], 1)


def _ipf_full(q: np.ndarray, has: np.ndarray, row0: int = 0) -> np.ndarray:
    """IPF image of the whole scan: grey without orientation, white outside the band."""
    from . import style

    ny, nx = SCAN_SHAPE
    img = np.ones((ny * nx, 3))
    lo = row0 * nx
    band = np.full((len(has), 3), 0.6)
    band[has] = style.ipf_colors(style.beam_in_crystal(np.ascontiguousarray(q[has])))
    img[lo: lo + len(has)] = band
    return img.reshape(ny, nx, 3)


def example_pattern(peaks: dict, calibration: dict, acom: dict, expl: dict,
                    reader: RawCSR | None = None) -> dict:
    """The pattern of Fig. 5F: explained fraction at the median, >= 10 peaks,
    the highest coarse correlation among those. Reads its raw frame (one
    range request, about 50 kB)."""
    from scatterem.reconstruction.crystallography.acom.delta import _predicted_spots

    ex = expl["arrays"]["coarse"]
    npk = counts_of(peaks)
    sel = acom["sel"]
    typical = (npk[sel] >= 10) & (np.abs(ex - np.median(ex)) < 0.05)
    j = int(np.flatnonzero(typical)[np.argmax(acom["corr_coarse"][typical, 0])])
    k = int(sel[j])
    reader = reader or RawCSR()
    frame = reader.densify(k, k + 1)[0] * detector_mask()
    c0 = load_centres()[k].astype(np.float64)
    det = peaks["offset_px"][peaks["idx"] == k] + c0
    quat = np.ascontiguousarray(acom["quat_coarse"][j: j + 1, 0])
    qd, keep = _predicted_spots(torch.from_numpy(quat), au_phase(), wavelength(), S_CUT)
    pred = qd[0][keep[0]].numpy()
    r = np.linalg.norm(pred, axis=1)
    pred = pred[(r > Q_WINDOW[0]) & (r < Q_WINDOW[1])]
    return {"index": k, "explained": float(ex[j]), "frame": frame, "centre": c0, "detected": det,
            "predicted_px": pred / calibration["dk"] + c0, "bytes": reader.block_bytes(k, k + 1)}


def figure5(peaks: dict, calibration: dict, acom: dict, expl: dict, harm: dict,
            example: dict, plan_scores: dict, plan_parameters: dict, virtual: dict, *,
            search_ran: bool = True):
    """Fig. 5, with the layout of ``fig_au_gemini.py``.

    A, virtual BF; B, peaks per pattern; C, IPF map after harmonic averaging
    (step 8); D, its beam directions in the standard triangle; E, all peaks
    with the fcc shells; F, the example pattern; G, plan-parameter search;
    H, explained fraction per pattern of the coarse and refined matches and
    of random rotations. A subset run leaves positions outside it white.
    ``search_ran=False``: G shows the deposited search, and says so inside
    the panel.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.patches import Polygon

    from . import style

    ny, nx = SCAN_SHAPE
    npk = counts_of(peaks)
    dk = calibration["dk"]
    style.apply()
    fig_h = 3.15
    fig = plt.figure(figsize=(style.DOUBLE_COL_IN, fig_h))
    wd = 0.205
    ht = wd * style.DOUBLE_COL_IN / fig_h
    xs = [0.005, 0.255, 0.505, 0.79]
    y_top = 0.975 - ht
    top = [fig.add_axes([x, y_top, wd, ht]) for x in xs]
    bot = [fig.add_axes([x, 0.015, wd, ht]) for x in xs[:2]]
    g_ax = fig.add_axes([0.555, 0.115, 0.19, y_top - 0.175])
    h_ax = fig.add_axes([0.805, 0.115, 0.19, y_top - 0.175])

    top[0].imshow(virtual["bf"], cmap="gray", interpolation="nearest")
    _inlabel(top[0], "virtual BF", letter="A")
    _bar(top[0], 100.0 / STEP_NM, "100 nm", 4.0)
    _bare(top[0])
    im = top[1].imshow(npk.reshape(ny, nx), cmap="viridis", vmin=0, vmax=25,
                       interpolation="nearest")
    _inlabel(top[1], "detected peaks per pattern", letter="B")
    _bare(top[1])
    _bare(top[2])
    _colorbar(fig, im, top[1], "")
    top[2].imshow(_ipf_full(harm["quat"], harm["has"], harm["row0"]), interpolation="nearest")
    _inlabel(top[2], "IPF along the beam", letter="C")
    k = example["index"]
    top[2].plot(k % nx, k // nx, "o", ms=4, mfc="none", mec="black", mew=0.6)
    kb = top[2].get_position()
    style.ipf_key(fig.add_axes([kb.x1 + 0.008, kb.y0, 0.05, 0.11], anchor="SW"))

    m = harm["has"] & harm["interior"]
    p = standard_triangle(style.beam_in_crystal(np.ascontiguousarray(harm["quat"][m])))
    hb = top[3].hexbin(p[:, 0], p[:, 1], gridsize=16, cmap="Greys", norm=LogNorm(),
                       linewidths=0.1, extent=(0, 0.42, 0, 0.37))
    outline = []
    for a_, b_ in (((0, 0, 1), (0, 1, 1)), ((0, 1, 1), (1, 1, 1)), ((1, 1, 1), (0, 0, 1))):
        s = np.linspace(0, 1, 60)[:, None]
        seg = standard_triangle((1 - s) * np.array(a_, float) + s * np.array(b_, float))
        top[3].plot(seg[:, 0], seg[:, 1], color=style.INK, lw=0.5)
        outline.append(seg)
    hb.set_clip_path(Polygon(np.concatenate(outline), closed=True, transform=top[3].transData))
    for lab, ax_, off in (("001", (0, 0, 1), (-4, -7)), ("101", (0, 1, 1), (-3, -7)),
                          ("111", (1, 1, 1), (2, 0))):
        q = standard_triangle(np.array([ax_], float))[0]
        top[3].annotate(lab, q, textcoords="offset points", xytext=off, fontsize=5)
    top[3].set_aspect("equal")
    top[3].set_xlim(-0.02, 0.45)
    top[3].set_ylim(-0.03, 0.40)
    _bare(top[3])
    _inlabel(top[3], "beam directions", letter="D")
    _colorbar(fig, hb, top[3], "patterns")

    qa = peaks["offset_px"] * dk
    lim = VIEW_PX * dk
    hist, _, _ = np.histogram2d(qa[:, 0], qa[:, 1], bins=300, range=[[-lim, lim], [-lim, lim]])
    bot[0].imshow(hist, cmap="gray_r", norm=LogNorm(vmin=1, vmax=hist.max()),
                  extent=(-lim, lim, lim, -lim), interpolation="nearest")
    th = np.linspace(np.pi, 2 * np.pi, 100)
    labelled = {(1, 1, 1): 200, (2, 0, 0): 215, (2, 2, 0): 330, (3, 1, 1): 315}
    for hkl, g in fcc_shell_radii(Q_WINDOW[1]):
        bot[0].plot(g * np.cos(th), g * np.sin(th), color="#eb6834", lw=0.5)
        if hkl in labelled:
            a_ = np.radians(labelled[hkl])
            bot[0].text(1.04 * g * np.cos(a_), 1.04 * g * np.sin(a_), "".join(map(str, hkl[::-1])),
                        fontsize=4.5, color="#eb6834", ha="right" if np.cos(a_) < 0 else "left",
                        va="bottom", bbox={"boxstyle": "round,pad=0.1", "facecolor": "white",
                                           "alpha": 0.85, "edgecolor": "none"})
    bot[0].set_xlim(-lim, lim)
    bot[0].set_ylim(lim, -lim)
    _inlabel(bot[0], "all detected peaks, Au shells", letter="E")
    _bar(bot[0], BAR_Q, f"{BAR_Q:g} " + r"$\mathrm{\AA}^{-1}$", 2 * lim / 75)
    _bare(bot[0])

    c0 = example["centre"]
    bot[1].imshow(np.log1p(example["frame"]), cmap="gray_r", interpolation="nearest")
    det, pred = example["detected"], example["predicted_px"]
    bot[1].scatter(det[:, 1], det[:, 0], s=10, facecolors="none", edgecolors="#2a78d6", lw=0.5,
                   label="detected")
    bot[1].scatter(pred[:, 1], pred[:, 0], s=10, marker="+", color="#eb6834", lw=0.5,
                   label="predicted")
    bot[1].set_xlim(c0[1] - VIEW_PX, c0[1] + VIEW_PX)
    bot[1].set_ylim(c0[0] + VIEW_PX, c0[0] - VIEW_PX)
    _inlabel(bot[1], f"typical pattern, {example['explained'] * 100:.0f}% explained",
             loc="upper right", letter="F")
    _bar(bot[1], BAR_Q / dk, f"{BAR_Q:g} " + r"$\mathrm{\AA}^{-1}$", 2 * VIEW_PX / 75)
    _bare(bot[1])
    bot[1].legend(loc="lower right", fontsize=5, handletextpad=0.2, borderaxespad=0.1,
                  markerscale=0.8)

    sc = plan_scores
    best = plan_parameters
    deltas = sorted({d for d, _, _ in sc})
    for s_, om, ls, col in ((best["sigma_s"], best["omega"], "-", "#2a78d6"),
                            (*DEFAULT_SO, "--", style.MUTED)):
        g_ax.plot(deltas, [sc[(d, s_, om)] for d in deltas], ls, marker="o", ms=2, lw=0.8,
                  color=col, label=rf"$\sigma_s$ = {s_:g} Å$^{{-1}}$, $\omega$ = {om:g}")
    g_ax.axvline(best["delta"], color=style.INK, ls=":", lw=0.6)
    g_ax.set_xlabel(r"kernel width $\delta$ (Å$^{-1}$)")
    g_ax.set_ylabel("explained fraction")
    g_ax.legend(loc="lower center", bbox_to_anchor=(0.55, 0.0), fontsize=4.5, handlelength=1.5,
                frameon=True, facecolor="white", edgecolor="none", framealpha=0.9)
    lo = min(min(ln.get_ydata()) for ln in g_ax.get_lines() if len(ln.get_ydata()) > 2)
    g_ax.set_ylim(lo - 0.02, 0.94 + 0.12 * (0.94 - lo) + 0.06)
    _inlabel(g_ax, "plan parameters\n(4 matches)", loc="upper right", letter="G")
    if not search_ran:
        g_ax.text(0.5, 0.42, "deposited search,\nnot run", transform=g_ax.transAxes,
                  ha="center", va="center", fontsize=6, fontweight="bold", color="#b00020",
                  bbox=_BOX, zorder=11)

    ex = expl["arrays"]
    for key, lab, col in (("coarse", "coarse match", "#2a78d6"), ("refined", "refined", "#e87ba4"),
                          ("random", "random rotations", style.MUTED)):
        x = np.sort(ex[key])
        h_ax.step(x, 1 - np.arange(len(x)) / len(x), where="post", color=col, lw=1.0, label=lab)
    h_ax.set_xlim(0, 1)
    h_ax.set_ylim(0, 1.18)
    h_ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    _inlabel(h_ax, None, letter="H")
    h_ax.set_xlabel("explained fraction per pattern")
    h_ax.set_ylabel("share of patterns ≥ x")
    h_ax.legend(loc="upper right", fontsize=4.5, handlelength=1.5,
                title=f"tolerance {float(expl['summary']['tol']):.3f} Å$^{{-1}}$",
                title_fontsize=5)
    return fig


def figure6(harm: dict, split: dict):
    """Fig. 6, with the layout of ``fig_au_gemini_harm.py``.

    A, B, IPF maps of the raw coarse match and after harmonic averaging
    (full counts, step 8); C, D, the boxed 100 x 100 region; E, split-half
    test, share of patterns whose half-A orientation explains at least x of
    the half-B peaks (test rows, positions that raw indexes); F, mean
    explained half-B peaks per pattern; G, explained fraction on the full
    counts, raw against harmonic averaging.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    from . import style

    style.apply()
    fig = plt.figure(figsize=(style.DOUBLE_COL_IN, 3.5))
    wd, ht = 0.21, 0.43
    top = [fig.add_axes([x, 0.535, wd, ht]) for x in (0.012, 0.242, 0.472, 0.702)]
    bot = [fig.add_axes([x, 0.09, 0.25, 0.34]) for x in (0.06, 0.40, 0.735)]
    maps = [_ipf_full(harm["quat_raw"], harm["has_raw"], harm["row0"]),
            _ipf_full(harm["quat"], harm["has"], harm["row0"])]
    cr = FIG6_CROP
    for i, (m, title) in enumerate(zip(maps, ("raw coarse match", "harmonic averaging"))):
        top[i].imshow(m, interpolation="nearest")
        top[i].add_patch(Rectangle((cr[1].start - 0.5, cr[0].start - 0.5), 100, 100, fill=False,
                                   ec="black", lw=0.6))
        top[i].set_title(title)
        top[i + 2].imshow(m[cr], interpolation="nearest")
        top[i + 2].set_title(f"{title}, detail")
        for a in (top[i], top[i + 2]):
            _bare(a)
        if i == 0:
            _bar(top[i], 100.0 / STEP_NM, "100 nm", 100.0 / STEP_NM / 25)
            _bar(top[i + 2], 20.0 / STEP_NM, "20 nm", 20.0 / STEP_NM / 25)
    fig.canvas.draw()
    kb = top[3].get_position()
    style.ipf_key(fig.add_axes([kb.x1 + 0.012, kb.y0, 0.06, 0.12], anchor="SW"))

    fnum = split["fig"]
    on_raw = fnum["raw_on_pos"]

    def survival(ax, f, **kw):
        x = np.sort(f)
        ax.step(x, 1 - np.arange(len(x)) / max(len(x), 1), where="post", **kw)

    for key, lab, col, ls in FIG6_METHODS:
        survival(bot[0], fnum["frac"][key][on_raw], color=col, ls=ls, lw=0.9, label=lab)
    survival(bot[0], fnum["frac_random"], color=style.MUTED, lw=0.9, label="random rotations")
    bot[0].set_xlim(0, 1)
    bot[0].set_ylim(0, 1.02)
    bot[0].set_xlabel("explained fraction of half-B peaks")
    bot[0].set_ylabel("share of patterns ≥ x")
    bot[0].legend(loc="upper right", fontsize=4.5, handlelength=1.5)
    bot[0].set_title("split-half test", fontsize=6)

    nums = fnum["numbers"]
    xs = np.arange(len(FIG6_METHODS))
    for off, k, lab, alpha in ((-0.2, "raw_peaks", "positions raw indexes", 1.0),
                               (0.2, "all_peaks", "all positions", 0.45)):
        bot[1].bar(xs + off, [nums[m[0]][k] for m in FIG6_METHODS], width=0.38,
                   color=[m[2] for m in FIG6_METHODS], alpha=alpha)
        bot[1].bar([0], [0], color="0.4", alpha=alpha, label=lab)
    bot[1].set_xticks(xs, ["raw", "NLSTEM", "harmonic\naveraging", "candidate\nMRF"])
    bot[1].set_ylabel("explained half-B peaks per pattern")
    bot[1].set_ylim(0, 5.0)
    bot[1].legend(loc="upper center", fontsize=4.5, ncols=2, frameon=False)
    bot[1].set_title("split-half test, test rows", fontsize=6)

    for f, lab, col in ((harm["frac_raw"], "raw coarse match", "#2a78d6"),
                        (harm["frac_harm"], "harmonic averaging", "#c2185b")):
        survival(bot[2], f, color=col, lw=0.9, label=lab)
    bot[2].set_xlim(0, 1)
    bot[2].set_ylim(0, 1.02)
    bot[2].set_xlabel("explained fraction (full counts)")
    bot[2].set_ylabel("share of patterns ≥ x")
    bot[2].legend(loc="lower left", fontsize=4.5, handlelength=1.5)
    bot[2].set_title("full counts, all positions", fontsize=6)
    for a, letter in zip(top + bot, "ABCDEFG"):
        style.panel_label(a, letter, dx=-0.045 if a in bot else -0.002, dy=0.015)
    return fig


# Files each notebook downloads in the default path (no raw frames but one).
FIG5_FILES = ("peaks", "virtual", "threshold", "peaks_summary", "calibration", "log",
              "orientations", "orientations_pp", "harm_probe", "peaks_low", "harm_orient")
FIG6_FILES = ("peaks", "virtual", "calibration", "split", "peaks_A", "peaks_B", "peaks_Anl",
              "nlstem_A", "harm_probe", "peaks_low", "split_orient")


def download(keys) -> int:
    """Fetch the deposited files ``keys`` (sha256 checked); return their bytes."""
    return sum(fetch(FILES[k]).resolve().stat().st_size for k in keys)
