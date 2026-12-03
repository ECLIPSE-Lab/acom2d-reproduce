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
    # Fig. 5: a Au film in the SEM, sparse Timepix3 data at 30 kV

    This notebook reproduces Fig. 5 and the numbers of section 3.5 (first
    part) and Table S5 of the harmonic ACOM paper. It runs the public
    scatterem 0.6.0 code on the deposited data (Hugging Face
    `philipp-pelz/acom2d-paper`, tag `v1.0`; Zenodo
    doi:10.5281/zenodo.24289984).

    The data are one 4D-STEM scan of a 10 nm Au film on SiN at 30 kV:
    400 × 400 positions at 1.004 nm step, ASI FeliS (Timepix3, 512 × 512
    pixels), stored as sparse LiberTEM `raw_csr` files (8.15 GB). The
    notebook does these steps:

    1. Load the peak lists (default), or detect the peaks of a block of scan
       rows again in the raw frames (`start_from = "raw"`).
    2. Fit the reciprocal pixel size to the fcc Au rings, and the
       ellipticity.
    3. Search the plan parameters on 3,000 patterns, match every pattern
       with at least four peaks (two matches each), and refine the best match
       with Eq. (7).
    4. Refine both matches jointly with the point-process model (Eq. (8);
       `run_joint_refinement`).
    5. Count the explained peaks per pattern, for the matches and for random
       rotations.
    6. Average the harmonic coefficients over neighbours (the map of
       panel C; Fig. 6 shows the method).

    **Raw switch.** `start_from = "raw"` reads only the raw frames of the
    scan rows in `raw_rows` (default rows 0-63, 25,600 frames, about 1.3 GB)
    with HTTP range requests. It never downloads the whole 8 GB scan.
    MANIFEST.json gives a SHA-256 for each whole file, but no checksum covers
    a part of a file. The check of the downloaded bytes is therefore the
    peak list: the notebook compares the peaks of every pattern of the block
    with the deposited peaks. Then it puts the new peaks of the block in
    place of the deposited ones and continues. The detection threshold and
    the mean beam centre come from the deposit, because they need the whole
    scan.

    **Run times.** About 5 min on one GPU (RTX PRO 5000 Blackwell, 48 GB),
    3 min of them for the joint refinement. Without a GPU, the notebook runs a
    band of 20 scan rows (`cpu_rows`, 2-4 min on 20 cores); it uses the
    deposited plan parameters (the search takes 8.5 min on a CPU) and the
    deposited joint refinement, and the check table compares only what the
    band can give. The CPU fallback is not tested on molab; Fig. 4 on the CPU needs about
    14 GB RAM (measured locally on 4 cores).
    """)
    return


@app.cell
def _():
    import time

    import marimo as mo
    import numpy as np
    import torch

    import scatterem
    from acom2d_repro import au_sem
    from acom2d_repro.device import pick

    try:
        import warp

        warp_version = warp.config.version
    except Exception:  # noqa: BLE001
        warp_version = "not installed"
    device, is_gpu = pick()
    return au_sem, device, is_gpu, mo, np, scatterem, time, torch, warp_version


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
    with the deposited plan parameters and joint refinement.
    """))
    return


@app.cell
def _():
    # Switches. Edit this cell to change the run.
    start_from = "peaks"  # "peaks": deposited peak lists; "raw": detect the rows of raw_rows again
    raw_rows = (0, 64)  # scan rows of the raw switch (64 rows: about 1.3 GB of range reads)
    run_joint_refinement = True  # Eq. (8), about 3 min on a GPU; never on the CPU
    cpu_rows = (190, 210)  # CPU run: the band of scan rows it matches
    return cpu_rows, raw_rows, run_joint_refinement, start_from


@app.cell
def _(au_sem, cpu_rows, is_gpu, mo):
    # The positions to match: the whole scan on a GPU, a band of rows on the CPU.
    if is_gpu:
        band, positions = None, None
        subset_text = "whole scan (160,000 positions)"
    else:
        band = slice(*cpu_rows)
        positions = au_sem.rows_positions(band)
        subset_text = f"scan rows {cpu_rows[0]}-{cpu_rows[1] - 1} ({positions.size} positions)"
    mo.md(f"Positions matched: **{subset_text}**.")
    return band, positions, subset_text


@app.cell
def _(au_sem, mo):
    # Download: each file is checked against its sha256 in MANIFEST.json.
    download_bytes = au_sem.download(au_sem.FIG5_FILES)
    reader = au_sem.RawCSR()  # raw_csr descriptor and offsets (0.6 MB); frames come later
    mo.md(f"Downloaded and checked **{download_bytes / 1e6:.0f} MB** "
          f"({len(au_sem.FIG5_FILES) + 2} files).")
    return download_bytes, reader


@app.cell
def _(au_sem, device, download_bytes, mo, raw_rows, reader, start_from, time):
    # Step 1: the peak lists. Raw switch: detect the rows of raw_rows again.
    _ = download_bytes
    _t0 = time.time()
    deposited = au_sem.load_peaks()
    raw_check = None
    if start_from == "raw":
        _rows = slice(*raw_rows)
        _info = {}
        _block = au_sem.detect_from_raw(_rows, device, reader=reader, info=_info)
        raw_check = au_sem.compare_block(_block, deposited, _info["positions"])
        raw_check.update({"bytes_read": _info["bytes_read"], "seconds": _info["seconds"]})
        peaks = au_sem.splice(deposited, _block, _info["positions"])
        _msg = (f"Raw rows {raw_rows[0]}-{raw_rows[1] - 1}: {raw_check['patterns']} patterns, "
                f"{raw_check['bytes_read'] / 1e9:.2f} GB read. Same peak count as the deposit: "
                f"{100 * raw_check['same_count']:.2f} % of the patterns (want >= 99 %); same "
                f"peaks: {100 * raw_check['same_peaks']:.2f} %; largest offset difference "
                f"{raw_check['max_offset_diff_px']:.3g} px.")
    else:
        peaks = deposited
        _msg = "Peaks: deposited step-1 lists (threshold 18 counts)."
    peak_timings = {"peaks": time.time() - _t0}
    mo.md(_msg)
    return peak_timings, peaks, raw_check


@app.cell
def _(au_sem, device, is_gpu, peaks, positions, time):
    # Steps 2 and 3: calibration, plan search (GPU), match and Eq. (7).
    timings = {}
    _t0 = time.time()
    calibration = au_sem.calibrate(peaks)
    timings["calibration (CPU)"] = time.time() - _t0
    _t0 = time.time()
    if is_gpu:
        acom = au_sem.run_acom(peaks, calibration, device)
        plan_scores, plan_parameters = acom["plan_scores"], acom["plan_parameters"]
    else:  # the deposited plan search: it takes too long on a CPU
        _log = au_sem.load_log()
        plan_parameters = _log["plan_parameters"]
        plan_scores = {tuple(float(x) for x in k.strip("()").split(",")): v
                       for k, v in _log["plan_scores"].items()}
        acom = au_sem.run_acom(peaks, calibration, device, subset=positions,
                               params=plan_parameters)
    timings["plan search, match, Eq. (7)"] = time.time() - _t0
    return acom, calibration, plan_parameters, plan_scores, timings


@app.cell
def _(acom, au_sem, calibration, device, is_gpu, peaks, run_joint_refinement, time):
    # Step 3b (optional): joint refinement. Off or on the CPU: the deposited result.
    _t0 = time.time()
    if is_gpu and run_joint_refinement:
        joint = au_sem.run_joint(peaks, calibration, acom, device)
        joint_ran = True
    else:
        _ref = au_sem.load_reference_joint()
        _p = au_sem.align(_ref["sel"], acom["sel"], "deposited joint refinement")
        joint = {"sel": acom["sel"], "quat": _ref["quat"][_p], "quat_joint": _ref["quat_joint"][_p]}
        joint_ran = False
    joint_timings = {"joint refinement" + ("" if joint_ran else " (loaded)"): time.time() - _t0}
    return joint, joint_ran, joint_timings


@app.cell
def _(acom, au_sem, band, calibration, device, is_gpu, joint, peaks, time):
    # Steps 5 and 8: explained fractions; harmonic averaging (the map of panel C).
    _t0 = time.time()
    expl = au_sem.explained_stats(peaks, calibration, acom, device, joint=joint,
                                  tol=None if is_gpu else au_sem.TOL)
    _t1 = time.time()
    harm = au_sem.harm_full(peaks, calibration, acom, device, rows=band,
                            margin=0 if is_gpu else 2)
    analysis_timings = {"explained fractions": _t1 - _t0,
                        "harmonic averaging": time.time() - _t1}
    return analysis_timings, expl, harm


@app.cell
def _(acom, au_sem, calibration, expl, harm, is_gpu, mo, peaks, plan_parameters,
      plan_scores, reader):
    # Fig. 5. Panel F reads one raw frame (one range request).
    example = au_sem.example_pattern(peaks, calibration, acom, expl, reader=reader)
    fig = au_sem.figure5(peaks, calibration, acom, expl, harm, example, plan_scores,
                         plan_parameters, au_sem.load_virtual(), search_ran=is_gpu)
    mo.vstack([mo.md("### Fig. 5"), mo.as_html(fig)])
    return example, fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Fig. 5.** A, virtual bright field (deposited step-0 image). B, detected
    peaks per pattern. C, IPF map along the beam after harmonic averaging;
    the circle marks the pattern in F. D, beam directions of the map in C in
    the standard triangle (log scale). E, density of all detected peaks, with
    the fcc Au shells at the fitted sampling. F, a typical pattern with its
    detected peaks and the reflections that its coarse orientation excites.
    G, explained fraction of the plan-parameter search against δ, at the
    selected and at the default (σ_s, ω). H, share of patterns whose best
    match, coarse or refined, explains at least a given fraction of their
    peaks, against random rotations. On the CPU, panels C and D show the
    band of rows only, and G shows the deposited search.
    """)
    return


@app.cell
def _(acom, au_sem, calibration, expl, harm, is_gpu, joint, joint_ran, mo, peaks,
      positions, raw_check, raw_rows):
    # Check table.
    _raw = None if raw_check is None else tuple(raw_rows)
    if is_gpu:
        got = au_sem.numbers(peaks=peaks, calibration=calibration, acom=acom, expl=expl,
                             joint=joint, harm=harm)
        _ran = ("run", "peaks") + (("joint",) if joint_ran else ())
        check_rows, _md = au_sem.check(got, figure="fig5", ran=_ran, raw_rows=_raw)
        _head = "GPU, whole scan."
    else:
        check_rows, _md = au_sem.check_subset5(
            {"peaks": peaks, "positions": positions, "calibration": calibration, "acom": acom,
             "expl": expl, "joint": None, "harm": harm})
        _head = ("CPU subset: the table compares the band with the deposited 0.6.0 "
                 "orientations of the same positions, scored by this notebook. The plan "
                 "search rows need the GPU run.")
        got = None
    _bad = [r["name"] for r in check_rows if not au_sem.is_ok(r["status"])]
    if raw_check is not None:
        _bad += [] if raw_check["same_count"] >= 0.99 else ["raw block peaks"]
        _head += (f" Raw switch: rows {raw_rows[0]}-{raw_rows[1] - 1} detected here; "
                  f"{100 * raw_check['same_count']:.2f} % of their patterns have the "
                  "deposited peak count (want >= 99 %).")
    _head += " All rows are ok." if not _bad else f" **Rows not ok ({len(_bad)}):** " + \
        ", ".join(_bad)
    _ = calibration
    mo.md("### Check of the numbers\n\n" + _head + "\n\n"
          "`got`: this run. `0.6.0`: the scatterem 0.6.0 re-run of the paper repository. "
          "`paper`: the value printed in section 3.5 or Table S5 (`-`: not printed). "
          "`ok (from deposited peaks)`: the value counts only the peak lists, which this "
          "run did not detect. `loaded, not re-run`: the joint refinement is off.\n\n" + _md)
    return check_rows, got


@app.cell(hide_code=True)
def _(analysis_timings, download_bytes, example, joint_timings, mo, peak_timings,
      raw_check, subset_text, timings):
    _all = {**peak_timings, **timings, **joint_timings, **analysis_timings}
    _lines = "\n".join(f"| {k} | {v / 60:.1f} |" for k, v in _all.items())
    _total = sum(_all.values()) / 60
    _raw = example["bytes"] + (0 if raw_check is None else raw_check["bytes_read"])
    mo.md(f"### Run times\n\nPositions: {subset_text}. Downloads: {download_bytes / 1e6:.0f} MB "
          f"of files, {_raw / 1e6:.2f} MB of raw frames (range reads).\n\n"
          f"| step | min |\n|---|---|\n{_lines}\n| **total** | **{_total:.1f}** |")
    return


if __name__ == "__main__":
    app.run()
