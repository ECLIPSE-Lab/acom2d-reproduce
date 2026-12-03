"""Shared constants and NumPy-only helpers of the Sb2Se3 comparison runs.

Every step imports this module, also in the py4DSTEM and pyxem environments,
so it needs only NumPy and the standard library (h5py and hdf5plugin for the
raw files).

Set two environment variables before a run:

- ``SB2SE3_DATA``: the folder with the raw ARINA files of the Zenodo record
  (``*_master.h5`` and ``*_data_000001.h5``).
- ``SB2SE3_WORK``: a work folder. Each scan has its own subfolder
  (``<work>/ef``, ``<work>/noef``). The steps read their inputs from it and
  write their outputs to it.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np


def _env_dir(name: str) -> Path:
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f"set the environment variable {name} (see common.py)")
    return Path(value)


ENERGY_EV = 200e3

# label -> (master file in SB2SE3_DATA, scan shape (rows, cols), step in A)
DATASETS = {
    "ef": ("Sb2Se3_320@15nm_20kHz_Y0p7_EF20eV_master.h5", (320, 320), 150.0),
    "noef": ("Sb2Se3_320@15nm_20kHz_Y0p7_noEF_master.h5", (320, 320), 150.0),
}
PRECESSION_DEG = {"ef": 0.7, "noef": 0.7}


def master_path(label: str) -> Path:
    return _env_dir("SB2SE3_DATA") / DATASETS[label][0]


def scan_shape(label: str) -> tuple[int, int]:
    return DATASETS[label][1]


def work_dir(label: str) -> Path:
    d = _env_dir("SB2SE3_WORK") / label
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2, default=_json_default) + "\n")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def calibrated_peaks(label: str, peaks: str = "peaks_px.npz") -> dict:
    """The step-1 peaks with the step-2 affine calibration (dk, ellipticity).

    ``q`` are detector ``(qy, qx)`` = (row, col) offsets from the direct beam
    of each pattern, in 1/A.
    """
    w = work_dir(label)
    p = np.load(w / peaks)
    A = np.asarray(read_json(w / "calibration.json")["affine_A"])
    q = p["offset_px"].astype(np.float64) @ A.T
    return {"idx": p["idx"].astype(np.int64), "q": q.astype(np.float32),
            "intensity": p["intensity"].astype(np.float32),
            "scan_shape": tuple(int(v) for v in p["scan_shape"]), "A": A}


def strided_positions(scan_shape, stride: int) -> np.ndarray:
    """Flat indices of every ``stride``-th position in both scan directions:
    the subset that py4DSTEM and pyxem run on (the same for both scans)."""
    ny, nx = scan_shape
    yy, xx = np.mgrid[0:ny:stride, 0:nx:stride]
    return (yy * nx + xx).ravel()


def pixel_mask(label: str) -> np.ndarray:
    """Detector pixels to zero: the pixel_mask of the ARINA header."""
    import h5py
    import hdf5plugin  # noqa: F401

    with h5py.File(master_path(label), "r") as f:
        return f["entry/instrument/detector/detectorSpecific/pixel_mask"][()] != 0


def load_cube(label: str):
    """The memory-mapped (ny, nx, ky, kx) cube of raw counts (step 0)."""
    path = work_dir(label) / "cube_u16.npy"
    if not path.exists():
        raise FileNotFoundError(f"no cube for {label}: run step0_cache.py first")
    return np.load(path, mmap_mode="r")
