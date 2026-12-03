# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "scatterem==0.6.0",
#     "acom2d-repro @ git+https://github.com/ECLIPSE-Lab/acom2d-reproduce@v1.0",
#     "marimo",
#     "huggingface_hub",
#     "hdf5plugin",
#     "matplotlib",
# ]
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Fig. 4: Sb₂Se₃, a bent film with a low-symmetry crystal structure

    This notebook reproduces Fig. 4 and the numbers of section 3.4 of the
    harmonic ACOM paper. It runs the public scatterem 0.6.0 code on the
    deposited data (Hugging Face `philipp-pelz/acom2d-paper`, tag `v1.0`;
    Zenodo doi:10.5281/zenodo.24723074).

    The data are two precession 4D-STEM scans of the same area, 320 × 320
    positions at 15 nm step: `ef` (20 eV energy filter) and `noef` (no
    filter). The notebook does these steps for each scan:

    1. Load the peak lists (default), or detect the peaks again in the raw
       scans (`start_from = "raw"`).
    2. Fit the calibration (Δk and ellipticity) from indexed patterns.
    3. Match every pattern to the 0.25° orientation grid.
    4. Score scatterem, py4DSTEM and pyxem with one yardstick on the central
       3 µm crop, and compare the two scans (repeatability).
    5. Segment the grains and measure their bending.

    **Run times** (RTX PRO 5000 Blackwell, 48 GB): about 35 min on a GPU
    with the defaults. The two refinements are off by default:
    `run_single_refinement` (Eq. (7), about 50 min per scan) and
    `run_joint_refinement` (Eq. (8), about 1.6 h per scan). When they are
    off, the notebook loads their deposited 0.6.0 results, and the check
    table marks those rows `loaded, not re-run`. Without a GPU, the notebook
    runs a block of rows of the crop only (about 15 min on 4 cores, 14 GB
    RAM), and the check table compares only what that block can give.
    The CPU fallback is not tested on molab; Fig. 4 on the CPU needs about
    14 GB RAM (measured locally on 4 cores).

    py4DSTEM and pyxem do not run here. The notebook loads their deposited
    orientations and scores them with the same yardstick as scatterem.
    """)
    return


@app.cell
def _():
    import time

    import marimo as mo
    import numpy as np
    import torch

    import scatterem
    from acom2d_repro import sb2se3
    from acom2d_repro.device import pick

    try:
        import warp

        warp_version = warp.config.version
    except Exception:  # noqa: BLE001
        warp_version = "not installed"
    device, is_gpu = pick()
    return device, is_gpu, mo, np, sb2se3, scatterem, time, torch, warp_version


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
    **No GPU found.** The notebook runs the CPU subset: a block of rows of the
    crop. Panel E and the grain numbers need the whole scan; they are not
    computed.
    """))
    return


@app.cell
def _():
    # Switches. Edit this cell to change the run.
    start_from = "peaks"  # "peaks": deposited peak lists; "raw": detect again (3.4 GB download)
    run_single_refinement = False  # Eq. (7) on the 1 deg grid, about 50 min per scan (GPU)
    run_joint_refinement = False  # Eq. (8), about 1.6 h per scan (GPU)
    cpu_grid_rows = (50, 52)  # CPU run: crop grid rows (of 100) whose stride-2 points it matches
    return cpu_grid_rows, run_joint_refinement, run_single_refinement, start_from


@app.cell
def _(cpu_grid_rows, is_gpu, mo, sb2se3):
    # The positions to match: the whole scan on a GPU, a few crop grid rows on the CPU.
    if is_gpu:
        subset = None
        subset_text = "whole scan (102,400 positions per scan)"
    else:
        subset = sb2se3.crop_grid_positions(cpu_grid_rows)
        subset_text = (f"stride-2 points of crop grid rows {cpu_grid_rows[0]}-"
                       f"{cpu_grid_rows[1] - 1} ({subset.size} positions per scan)")
    mo.md(f"Positions matched: **{subset_text}**.")
    return subset, subset_text


@app.cell
def _(mo, run_joint_refinement, run_single_refinement, sb2se3, start_from):
    # Download: each file is checked against its sha256 in MANIFEST.json.
    from acom2d_repro import fetch

    _files = []
    for _s in sb2se3.SCANS:
        _files += [f"sb2se3/peaks/{_s}_calibration.json", f"sb2se3/peaks/{_s}_virtual.npz",
                   f"sb2se3/reference/{_s}_orientations_scatterem_z0p25.npz"]
        _files += ["sb2se3/" + p.format(s=_s) for n, p in sb2se3.LOADED.items()
                   if not (n == "scatterem_refined" and run_single_refinement)
                   and not (n == "scatterem_pp" and run_joint_refinement)]
        if start_from == "peaks":
            _files.append(f"sb2se3/peaks/{_s}_peaks_px.npz")
    paths = [fetch(f) for f in _files]
    if start_from == "raw":  # master and data file of both scans
        paths += [p for _s in sb2se3.SCANS for p in sb2se3.raw_paths(_s).values()]
    download_bytes = sum(p.resolve().stat().st_size for p in paths)
    mo.md(f"Downloaded and checked **{download_bytes / 1e6:.0f} MB** "
          f"({len(paths)} files).")
    return (download_bytes,)


@app.cell
def _(device, download_bytes, is_gpu, sb2se3, start_from, subset, time):
    # Steps 1-3 for both scans.
    _ = download_bytes
    scans, timings = {}, {}
    for _s in sb2se3.SCANS:
        _t0 = time.time()
        _info = {}
        if start_from == "raw":
            _peaks = sb2se3.detect_from_raw(_s, device, info=_info)
            _virtual = _info["virtual"]
        else:
            _peaks = sb2se3.load_peaks(_s)
            _virtual = sb2se3.load_virtual(_s)
        timings[f"{_s}: peaks"] = time.time() - _t0
        _t0 = time.time()
        if is_gpu or start_from == "raw":
            _cal = sb2se3.calibrate(_peaks, device)
        else:
            _cal = sb2se3.load_calibration(_s)  # the CPU run uses the deposited calibration
        timings[f"{_s}: calibration"] = time.time() - _t0
        _t0 = time.time()
        _acom = sb2se3.run_acom(_peaks, _cal, device, subset=subset, scan=_s)
        timings[f"{_s}: match 0.25 deg"] = time.time() - _t0
        scans[_s] = {"peaks": _peaks, "calibration": _cal, "acom": _acom,
                     "virtual": _virtual, "detect": _info}
    return scans, timings


@app.cell
def _(device, run_joint_refinement, run_single_refinement, sb2se3, scans, time):
    # Optional: the refinements (GPU only; hours). Off: load the deposited 0.6.0 results.
    # This cell returns new objects and changes nothing that other cells own.
    ran = ["run", "other"]
    references, refined, refine_timings = {}, {}, {}
    for _s in sb2se3.SCANS:
        _d = scans[_s]
        _names = list(sb2se3.LOADED)
        refined[_s] = {}
        if run_single_refinement or run_joint_refinement:
            _t0 = time.time()
            _coarse = sb2se3.run_acom(_d["peaks"], _d["calibration"], device,
                                      grid_deg=sb2se3.ZONE_STEP_REFINE, scan=_s,
                                      refine=run_single_refinement)
            refine_timings[f"{_s}: match 1 deg"
                           + (" + Eq. (7)" if run_single_refinement else "")] = time.time() - _t0
            if run_single_refinement:
                refined[_s]["refined"] = _coarse
                _names.remove("scatterem_refined")
            if run_joint_refinement:
                _t0 = time.time()
                refined[_s]["joint"] = sb2se3.run_joint(_d["peaks"], _d["calibration"], _coarse,
                                                        device, scan=_s)
                refine_timings[f"{_s}: joint refinement"] = time.time() - _t0
                _names.remove("scatterem_pp")
        references[_s] = sb2se3.load_reference(_s, _names)
    if run_single_refinement:
        ran.append("refined")
    if run_joint_refinement:
        ran.append("joint")
    return ran, references, refine_timings, refined


@app.cell
def _(device, is_gpu, references, refined, sb2se3, scans, time):
    # Steps 6-9, 24: one yardstick, repeatability on the crop, bending.
    # `analysed` holds new per-scan dicts; `scans` stays as the run cell made it.
    _t0 = time.time()
    analysed = {_s: {**scans[_s], "acom": {**scans[_s]["acom"], **refined[_s]},
                     "reference": references[_s]} for _s in sb2se3.SCANS}
    ef, noef = sb2se3.analyse(analysed, device, whole_scan=is_gpu)
    got = sb2se3.numbers(ef, noef)
    analysis_timings = {"analysis (both scans)": time.time() - _t0}
    return analysed, analysis_timings, ef, got, noef


@app.cell
def _(ef, mo, noef, sb2se3, scans):
    fig = sb2se3.figure(ef, noef, {"vadf": scans["ef"]["virtual"]["vadf"]})
    mo.vstack([mo.md("### Fig. 4"), mo.as_html(fig)])
    return (fig,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Fig. 4.** A, virtual ADF image of the central 3 µm (`ef`). B, C,
    orientation maps along the beam (mmm IPF: [100] red, [010] green,
    [001] blue) of scatterem (0.25° grid, this run) and of py4DSTEM with
    scatterem's parameters (deposited orientations). D, explained fraction
    of scatterem. E, deviation from the grain reference orientation (this
    run). F, explained fraction on both scans and the fraction of positions
    that repeat within 1° between the scans. All panels except C use
    orientations that this notebook computed; C and the py4DSTEM and pyxem
    values in F use deposited orientations, scored here.
    """)
    return


@app.cell
def _(analysed, got, is_gpu, mo, ran, sb2se3, subset):
    # Check table.
    if is_gpu:
        _rows, _md = sb2se3.check(got, ran=tuple(ran))
        _bad = [r["name"] for r in _rows if r["status"] not in ("ok", "loaded, not re-run")]
        _head = ("All computed rows are ok." if not _bad else
                 f"**{len(_bad)} rows are not ok:** " + ", ".join(_bad))
    else:
        _rows, _md = sb2se3.check_subset(analysed, got, subset)
        _bad = [r["name"] for r in _rows if r["status"] not in ("ok", "loaded, not re-run")]
        _head = ("CPU subset: the table compares the block with the deposited 0.6.0 "
                 "orientations of the same block, scored by this notebook. " +
                 ("All rows are ok." if not _bad else
                  f"**Rows not ok ({len(_bad)}):** " + ", ".join(_bad)))
    check_rows = _rows
    mo.md("### Check of the numbers\n\n" + _head + "\n\n"
          "`got`: this run. `0.6.0`: the deposited scatterem 0.6.0 re-run. "
          "`paper`: the value printed in the paper. `loaded, not re-run`: the "
          "orientations of that row come from the deposit, because its switch is off.\n\n"
          + _md)
    return (check_rows,)


@app.cell(hide_code=True)
def _(analysis_timings, mo, refine_timings, subset_text, timings):
    _all = {**timings, **refine_timings, **analysis_timings}
    _lines = "\n".join(f"| {k} | {v / 60:.1f} |" for k, v in _all.items())
    _total = sum(_all.values()) / 60
    mo.md(f"### Run times\n\nPositions: {subset_text}.\n\n| step | min |\n|---|---|\n"
          f"{_lines}\n| **total** | **{_total:.1f}** |")
    return


if __name__ == "__main__":
    app.run()
