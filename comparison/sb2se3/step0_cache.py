"""Step 0: decompress one ARINA scan to an uncompressed cube + virtual images.

    python step0_cache.py --label ef|noef [--force]   (needs h5py and hdf5plugin)

The master file links its data shards as ``entry/data/data_00000N``; frames
are bslz4-compressed 192 x 192 uint16 in raster order. The static scans'
headers carry no scan shape, so it comes from ``common.DATASETS`` and is
checked against the frame count. Writes ``<work>/<label>/cube_u16.npy``
(rows, cols, ky, kx), ``virtual.npz`` (BF r < 8 px and ADF r > 20 px about
the mean-pattern maximum; a quick look, not calibrated), ``mean_dp.npy`` and
``header.json``. Pixels flagged in the header's pixel mask are excluded
(``common.pixel_mask``). Skips decompression if the cube exists unless ``--force``.
"""

from __future__ import annotations

import argparse
import time

import h5py
import hdf5plugin  # noqa: F401  registers bslz4; must precede h5py IO
import numpy as np

from common import master_path, pixel_mask, scan_shape, work_dir, write_json


def read_header(master) -> dict:
    with h5py.File(master, "r") as f:
        det = f["entry/instrument/detector"]
        spec = det["detectorSpecific"]

        def s(node) -> str:
            v = node[()]
            return v.decode() if isinstance(v, bytes) else str(v)

        return {
            "detector": s(det["description"]),
            "energy_ev": float(spec["photon_energy"][()]),
            "detector_shape": [int(spec["y_pixels_in_detector"][()]),
                               int(spec["x_pixels_in_detector"][()])],
            "n_frames": int(spec["nimages"][()]) * int(spec["ntrigger"][()]),
            "frame_time_s": float(det["frame_time"][()]),
            "count_time_s": float(det["count_time"][()]),
            "data_collection_date": s(spec["data_collection_date"]),
            "saturation_value": int(det["saturation_value"][()]),
            "pixel_mask_nonzero": int((spec["pixel_mask"][()] != 0).sum()),
        }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", required=True)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--chunk", type=int, default=4096)
    args = ap.parse_args()
    w = work_dir(args.label)
    master = master_path(args.label)
    ny, nx = scan_shape(args.label)
    path = w / "cube_u16.npy"
    hdr = read_header(master)
    if hdr["n_frames"] != ny * nx:
        raise SystemExit(f"{master.name}: {hdr['n_frames']} frames != {ny}x{nx}")
    if args.force or not path.exists():
        t0 = time.time()
        ky, kx = hdr["detector_shape"]
        cube = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint16,
                                         shape=(ny, nx, ky, kx))
        flat = cube.reshape(ny * nx, ky, kx)  # a view: raster order
        pos, max_count = 0, 0
        with h5py.File(master, "r") as f:
            for key in sorted(f["entry/data"].keys()):
                d = f["entry/data"][key]
                for lo in range(0, d.shape[0], args.chunk):
                    block = d[lo : lo + args.chunk]
                    max_count = max(max_count, int(block.max()))
                    flat[pos : pos + len(block)] = block
                    pos += len(block)
                print(f"  {key}: {pos}/{ny * nx}", flush=True)
        if pos != ny * nx:
            raise SystemExit(f"got {pos} frames, expected {ny * nx}")
        cube.flush()
        del flat, cube
        write_json(w / "header.json", {**hdr, "scan_shape": [ny, nx],
                                       "max_count": max_count, "source": master,
                                       "decompress_s": time.time() - t0})
    cube = np.load(path, mmap_mode="r")
    ky, kx = cube.shape[2:]
    keep_px = ~pixel_mask(args.label)  # flagged detector pixels are zeroed
    mean = np.zeros((ky, kx))
    for i in range(0, ny, 16):
        mean += np.asarray(cube[i : i + 16], dtype=np.float64).sum((0, 1))
    mean /= ny * nx
    mean *= keep_px
    np.save(w / "mean_dp.npy", mean)
    c = np.unravel_index(np.argmax(mean), mean.shape)
    yy, xx = np.mgrid[:ky, :kx]
    r = np.hypot(yy - c[0], xx - c[1])
    bf, adf = (r < 8) & keep_px, (r > 20) & keep_px
    vbf, vadf = np.zeros((ny, nx)), np.zeros((ny, nx))
    for i in range(0, ny, 16):
        b = np.asarray(cube[i : i + 16], dtype=np.float32)
        vbf[i : i + 16] = b[..., bf].sum(-1)
        vadf[i : i + 16] = b[..., adf].sum(-1)
    np.savez(w / "virtual.npz", vbf=vbf, vadf=vadf, centre_mean_dp=np.array(c))
    print(f"{path}: {cube.shape}, mean-pattern maximum at {c}")


if __name__ == "__main__":
    main()
