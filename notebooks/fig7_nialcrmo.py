# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "scatterem==0.6.0",
#     "acom2d-repro @ git+https://github.com/ECLIPSE-Lab/acom2d-reproduce@v1.0",
#     "marimo",
#     "huggingface_hub",
#     "matplotlib",
#     "scipy",
# ]
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Fig. 7: lattice rotations in a crept NiAl-Cr(Mo) composite (MAPED)

    This notebook reproduces Fig. 7 and the numbers of section 3.6,
    Supplementary Section S7.4 and Tables S3 and S4 of the harmonic ACOM
    paper. It runs the public scatterem 0.6.0 code on the deposited data
    (Hugging Face `philipp-pelz/acom2d-paper`, tag `v1.0`; Zenodo
    doi:10.5281/zenodo.24723076).

    The data are five 1024 × 1024 scans of one area at a 6.01 nm step
    (200 kV, Dectris ARINA, 192 × 192 pixels): one with the beam on axis and
    four tilted by about 9 mrad. The paper registered the tilted scans to the
    untilted scan, summed the five patterns of each position (multi-angle
    precession, MAPED), and detected the disks in the sums.

    **The raw scans are not public.** The notebook therefore starts from the
    deposited peak lists of the sums (`start_from = "peaks"`).
    `start_from = "raw"` stops with an error before any download. The steps
    are:

    1. Load the peak list of the five-tilt sum (12.5 million disks).
    2. Fit the position-dependent ring calibration (scale, ellipticity and a
       radial term per 16 × 16 block of positions, smoothed by a spline).
    3. Search the plan parameters on 3,000 patterns, match every pattern
       with at least four disks (two matches each), and refine the best
       match with Eq. (7).
    4. Express every orientation relative to the mean orientation of the
       field: the rotation about the beam, ω_z, the tilt, and the noise of
       ω_z from the differences between neighbouring positions.
    5. Compare the ω_z map of the sum with the map of the untilted scan alone
       (deposited map, or a new run with `run_untilted = True`).

    **Run times.** About 3 min on one GPU (RTX PRO 5000 Blackwell, 48 GB);
    the ring calibration takes 1 min of it on the CPU. Without a GPU, the
    notebook runs a band of 12 scan rows (`cpu_rows`, about 12,000 patterns,
    10 min on 20 cores) with the deposited plan parameters. The check table
    then compares the band with the deposited orientations of the same
    patterns. The CPU fallback is not tested on molab; Fig. 4 on the CPU needs about
    14 GB RAM (measured locally on 4 cores).

    **Downloads.** About 530 MB by default (peak list, deposited
    calibration for the check, deposited orientations, figure data, and the
    untilted ω_z map). `run_untilted = True` adds 316 MB.
    """)
    return


@app.cell
def _():
    import time

    import marimo as mo
    import numpy as np
    import torch

    import scatterem
    from acom2d_repro import nialcrmo
    from acom2d_repro.device import pick

    try:
        import warp

        warp_version = warp.config.version
    except Exception:  # noqa: BLE001
        warp_version = "not installed"
    device, is_gpu = pick()
    return device, is_gpu, mo, nialcrmo, np, scatterem, time, torch, warp_version


@app.cell(hide_code=True)
def _(device, is_gpu, mo, scatterem, torch, warp_version):
    import platform

    _gpu = torch.cuda.get_device_name(0) if is_gpu else "none"
    mo.md(f"""
    | item | value |
    |---|---|
    | scatterem | {scatterem.__version__} (`{scatterem.__file__}`) |
    | torch | {torch.__version__} |
    | warp | {warp_version} |
    | CUDA | {torch.version.cuda} |
    | Python | {platform.python_version()} |
    | device | {device} ({_gpu}) |
    """ + ("" if is_gpu else """
    **No GPU found.** The notebook runs the CPU subset: a band of scan rows,
    with the deposited plan parameters.
    """))
    return


@app.cell
def _(nialcrmo):
    # Switches. Edit this cell to change the run.
    start_from = "peaks"  # "raw" is not possible: the NiAl-Cr(Mo) raw scans are not public
    recalibrate = True  # fit the ring calibration again (1 min, CPU); False: deposited calibration
    run_untilted = False  # also run the untilted scan alone (316 MB more, about 2 min on a GPU)
    cpu_rows = nialcrmo.CPU_ROWS  # CPU run: the band of scan rows it matches
    return cpu_rows, recalibrate, run_untilted, start_from


@app.cell(hide_code=True)
def _(mo, nialcrmo):
    _s = nialcrmo.DETECT_SETTINGS
    mo.md(f"""
    **Settings of the paper run.** The paper run (`experiments/repin_060/run.sh
    nial`) set these values with environment variables; the module constants
    hold the same values.

    | run.sh | value | here |
    |---|---|---|
    | `MAPED_PATTERN_RC` | 888,547 | `PATTERN_RC = {nialcrmo.PATTERN_RC}` (pattern of panel B) |
    | `MAPED_PATTERN_AVG` | 5 | `PATTERN_AVG = {nialcrmo.PATTERN_AVG}` (5 × 5 positions averaged) |
    | `MAPED_REF_SCAN` | 763 | `REF_SCAN = {nialcrmo.REF_SCAN}` (untilted scan, panel A) |
    | `MAPED_EXCLUDE_R`, `MAPED_R_MAX`, `MAPED_DISK_R_PX` | 10, 82, 4.6 | `DETECT_SETTINGS` = {_s['exclude_r_px']:g}, {_s['r_max_px']:g}, {_s['disk_r_px']:g} (detection; not run here) |

    The pattern of panel B (mean of the raw frames of the untilted scan at
    5 × 5 positions) and its disks come from the deposit
    (`reference/sum_figdata.npz`); the notebook checks that the pattern sits
    at `PATTERN_RC` with `PATTERN_AVG`, and that the loaded peak list gives
    the same disks there.
    """)
    return


@app.cell
def _(nialcrmo, start_from):
    # Stop here, before any download, if the switch asks for the raw scans.
    started = nialcrmo.check_start(start_from)
    return (started,)


@app.cell
def _(cpu_rows, is_gpu, mo, nialcrmo):
    # The positions to match: the whole field on a GPU, a band of rows on the CPU.
    if is_gpu:
        positions = None
        subset_text = "whole field (crop rows 9-1012, 1,028,096 positions)"
    else:
        positions = nialcrmo.rows_positions(cpu_rows)
        subset_text = f"scan rows {cpu_rows[0]}-{cpu_rows[1] - 1} ({positions.size} positions)"
    mo.md(f"Positions matched: **{subset_text}**.")
    return positions, subset_text


@app.cell
def _(mo, nialcrmo, run_untilted, started):
    # Download: each file is checked against its sha256 in MANIFEST.json.
    _ = started
    _keys = nialcrmo.DEFAULT_FILES + (nialcrmo.UNTILTED_FILES if run_untilted else ())
    download_bytes = nialcrmo.download(_keys)
    mo.md(f"Downloaded and checked **{download_bytes / 1e6:.0f} MB** ({len(_keys)} files).")
    return (download_bytes,)


@app.cell
def _(download_bytes, mo, nialcrmo, recalibrate, time):
    # Steps 1 and 2: the peak list of the sum, the ring calibration.
    _ = download_bytes
    _t0 = time.time()
    peaks = nialcrmo.load_peaks_px("sum")
    _t1 = time.time()
    deposited_calibration = nialcrmo.load_calibration("sum")
    if recalibrate:
        calibration = nialcrmo.calibrate(peaks)
        _d = nialcrmo.compare_calibration(calibration, deposited_calibration)
        _msg = (f"Ring calibration fitted again ({calibration['seconds']:.0f} s). Against the "
                f"deposited calibration: largest |Δq| = {_d['max_abs_dq']:.3g} 1/Å, "
                f"largest |ΔR0| = {_d['max_abs_dR0']:.3g} px.")
    else:
        calibration = deposited_calibration
        _msg = "Ring calibration: the deposited one (`recalibrate = False`)."
    cal_timings = {"peaks (load)": _t1 - _t0, "ring calibration" + (
        "" if recalibrate else " (loaded)"): time.time() - _t1}
    _c = nialcrmo.peak_counts(peaks)
    mo.md(f"Peaks: {_c['n']:,} disks; median {_c['median']:.0f} per pattern of the crop. "
          + _msg)
    return cal_timings, calibration, peaks


@app.cell
def _(calibration, device, is_gpu, nialcrmo, peaks, positions, time):
    # Step 3: plan search (GPU), match and Eq. (7).
    _t0 = time.time()
    loaded = nialcrmo.load("sum", calibration=calibration, peaks=peaks)
    if is_gpu:
        acom = nialcrmo.run_acom(loaded, device)
    else:  # the deposited plan parameters: the search takes too long on a CPU
        _pp = nialcrmo.load_log("sum")["plan_parameters"]
        acom = nialcrmo.run_acom(loaded, device, subset=positions, params=_pp)
    acom_timings = {"plan search, match, Eq. (7)": time.time() - _t0}
    return acom, acom_timings


@app.cell
def _(acom, device, nialcrmo, time):
    # Step 4: orientations relative to the mean orientation of the field.
    _t0 = time.time()
    mis = nialcrmo.misorientation(acom, device)
    mis_timings = {"misorientation, KAM": time.time() - _t0}
    return mis, mis_timings


@app.cell
def _(acom, device, is_gpu, mis, nialcrmo, positions, recalibrate, run_untilted, time):
    # Step 5: the untilted scan alone (deposited map, or a new run), and the comparison.
    _t0 = time.time()
    if run_untilted:
        _pk = nialcrmo.load_peaks_px("t0")
        _cal = nialcrmo.calibrate(_pk) if recalibrate else nialcrmo.load_calibration("t0")
        _ld = nialcrmo.load("t0", calibration=_cal, peaks=_pk)
        if is_gpu:
            t0_acom = nialcrmo.run_acom(_ld, device)
        else:
            t0_acom = nialcrmo.run_acom(_ld, device, subset=positions,
                                        params=nialcrmo.load_log("t0")["plan_parameters"])
        t0_mis = nialcrmo.misorientation(t0_acom, device)
    else:
        t0_acom = None  # the deposited map of the untilted scan
        t0_mis = nialcrmo.load_misorientation("t0")
    _t0_rows = t0_mis if is_gpu else nialcrmo.rows_of(t0_mis, (acom["first_row"],
                                                                acom["last_row"]))
    cmp = nialcrmo.sum_vs_untilted(mis, _t0_rows)
    t0_timings = {"untilted scan" + ("" if run_untilted else " (loaded)") + ", comparison":
                  time.time() - _t0}
    return cmp, t0_acom, t0_mis, t0_timings


@app.cell
def _(acom, calibration, is_gpu, mis, mo, nialcrmo, peaks, recalibrate):
    # Fig. 7.
    figdata = nialcrmo.load_figdata()
    _rings = nialcrmo.pattern_rings(peaks, calibration, figdata)
    fig = nialcrmo.figure(acom, mis, figdata, _rings, band=not is_gpu,
                          rings_from="this run's" if recalibrate else "deposited")
    mo.vstack([mo.md("### Fig. 7"), mo.as_html(fig)])
    return (fig,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Fig. 7.** A, virtual annular dark field of the untilted scan
    (deposited step-0 image); the dashed lines mark the rows used. B, mean
    of the raw untilted patterns (scan 763) at the 5 × 5 positions around
    scan position (888, 547), with the disks that the detection found in
    the five-tilt sum at (888, 547) (both deposited: the raw scans are not
    public), and the {110}, {211} and {220} rings of the local calibration
    at that position. C, IPF map
    along the beam; grey where the orientation is more than 10° from the
    mean of the field. D, rotation about the beam, ω_z, relative to the mean
    orientation. On the CPU, panels C and D show the band of rows only,
    stretched vertically, with its own mean orientation.
    """)
    return


@app.cell
def _(acom, calibration, cmp, is_gpu, mis, mo, nialcrmo, peaks, recalibrate, run_untilted,
      t0_acom, t0_mis):
    # Check table.
    _ran = ("run", "peaks") + (("cal",) if recalibrate else ()) + \
        (("t0",) if run_untilted else ())
    if is_gpu:
        got = nialcrmo.numbers(peaks=peaks, calibration=calibration, acom=acom, mis=mis,
                               t0=t0_mis, cmp=cmp)
        check_rows, _md = nialcrmo.check(got, ran=_ran)
        _head = "GPU, whole field."
    else:
        # Whole-field rows the CPU run can give: peak counts, the calibration, the plan grid.
        got = nialcrmo.numbers(peaks=peaks, calibration=calibration,
                               acom={"plan_parameters": acom["plan_parameters"],
                                     "n_zones": acom["n_zones"]})
        _rows1, _md1 = nialcrmo.check(got, ran=_ran, skip_missing=True,
                                      loaded=("plan/delta", "plan/sigma_s", "plan/omega",
                                              "plan/explained"))
        _rows2, _md2 = nialcrmo.check_subset(
            {"acom": acom, "mis": mis, "t0": t0_mis, "t0_acom": t0_acom})
        check_rows = _rows1 + _rows2
        _md = ("Whole-field rows:\n\n" + _md1 + "\n\nBand rows (the deposited 0.6.0 "
               "orientations of the same patterns go through the same misorientation "
               "code):\n\n" + _md2)
        _head = "CPU subset."
    _bad = [r["name"] for r in check_rows if not nialcrmo.is_ok(r["status"])]
    _head += " All rows are ok." if not _bad else f" **Rows not ok ({len(_bad)}):** " + \
        ", ".join(_bad)
    mo.md("### Check of the numbers\n\n" + _head + "\n\n"
          "`got`: this run. `0.6.0`: the scatterem 0.6.0 re-run of the paper repository. "
          "`paper`: the value printed in section 3.6, Section S7.4 or Tables S3 and S4 "
          "(`-`: not printed). `ok (from deposited peaks)`: the value counts only the peak "
          "lists, which this run did not detect. `ok (against deposited untilted map)`: this "
          "run's sum map against the deposited map of the untilted scan. `loaded, not "
          "re-run`: the value comes from the deposit (switch off, or the plan search on "
          "the CPU).\n\n" + _md)
    return check_rows, got


@app.cell(hide_code=True)
def _(acom_timings, cal_timings, download_bytes, mis_timings, mo, subset_text, t0_timings):
    _all = {**cal_timings, **acom_timings, **mis_timings, **t0_timings}
    _lines = "\n".join(f"| {k} | {v / 60:.1f} |" for k, v in _all.items())
    _total = sum(_all.values()) / 60
    mo.md(f"### Run times\n\nPositions: {subset_text}. Downloads: {download_bytes / 1e6:.0f} MB."
          f"\n\n| step | min |\n|---|---|\n{_lines}\n| **total** | **{_total:.1f}** |")
    return


if __name__ == "__main__":
    app.run()
