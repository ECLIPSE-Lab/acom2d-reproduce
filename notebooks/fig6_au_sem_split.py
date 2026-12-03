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
    # Fig. 6: harmonic averaging of the Au patterns, and the split-half test

    This notebook reproduces Fig. 6 and the numbers of section 3.5 (second
    part) and Table S5 of the harmonic ACOM paper. It runs the public
    scatterem 0.6.0 code on the deposited data (Hugging Face
    `philipp-pelz/acom2d-paper`, tag `v1.0`; Zenodo
    doi:10.5281/zenodo.24289984). The data are the Au scan of Fig. 5.

    The Timepix3 counts single electrons. Binomial thinning of the counts
    splits every pattern into two halves with independent noise, A and B.
    Each method sees only half A, and the notebook scores its orientations on
    the peaks of half B. The steps:

    1. Load the peaks of the halves (default), or detect them again in the
       raw frames of a block of scan rows (`start_from = "raw"`).
    2. Fit the calibration (as Fig. 5) and match the full-count peaks
       (the raw map of panel A).
    3. Harmonic averaging on the full counts (panel B).
    4. The split-half test: the raw match, NLSTEM, harmonic averaging and the
       candidate MRF, with the search of h and β on the upper scan rows and
       the scores on the lower rows.

    **Inputs from the deposit.** The whole-scan split test uses the
    deposited peak lists of half A, half B, and the NLSTEM average of half A.
    To make them again needs the whole 8 GB raw scan: the thinning runs over
    every frame, and NLSTEM fits its basis to pairs from the whole scan. The
    low-threshold peaks of the full counts (step 8) also come from the
    deposit. The NLSTEM step itself is in scatterem 0.6.0
    (`nlstem_blocks_sparse`); this notebook does not run it.

    **Raw switch.** `start_from = "raw"` thins and detects the raw frames of
    the scan rows in `raw_rows` (default rows 0-63, about 1.3 GB of HTTP
    range requests; never the whole scan). The thinning repeats the draws of
    the paper run (seed 12345, blocks of 1,024 frames from frame 0) on a
    GPU. No checksum covers a part of a file, so the check of the bytes is the
    peak list: the notebook compares the half-A and half-B peaks of every
    pattern of the block with the deposited peaks (want the same peak count
    for at least 99 % of the patterns). The split test then runs on the
    deposited peaks of the whole scan, as in the default path.

    **Run times.** About 2 min on one GPU (RTX PRO 5000 Blackwell, 48 GB).
    Without a GPU, the notebook runs a band of 80 scan rows (`cpu_rows`,
    7-11 min on 20 cores) with the settings that the GPU search selects;
    the check table compares the inner rows of the band with the deposited
    orientations. The CPU fallback is not tested on molab; Fig. 4 on the CPU needs about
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
    without the search of h and β.
    """))
    return


@app.cell
def _():
    # Switches. Edit this cell to change the run.
    start_from = "peaks"  # "peaks": deposited split peaks; "raw": thin and detect raw_rows again
    raw_rows = (0, 64)  # scan rows of the raw switch; must start at row 0 (the thinning draws)
    cpu_rows = (160, 240)  # CPU run: the band of scan rows
    cpu_margin = 16  # CPU run: rows at each band edge that the scores leave out
    return cpu_margin, cpu_rows, raw_rows, start_from


@app.cell
def _(au_sem, cpu_margin, cpu_rows, is_gpu, mo):
    if is_gpu:
        band, margin = None, 0
        subset_text = "whole scan (160,000 positions)"
    else:
        band, margin = slice(*cpu_rows), cpu_margin
        subset_text = (f"scan rows {cpu_rows[0]}-{cpu_rows[1] - 1} "
                       f"({au_sem.rows_positions(band).size} positions; scored on rows "
                       f"{cpu_rows[0] + cpu_margin}-{cpu_rows[1] - cpu_margin - 1})")
    mo.md(f"Positions: **{subset_text}**.")
    return band, margin, subset_text


@app.cell
def _(au_sem, mo):
    # Download: each file is checked against its sha256 in MANIFEST.json.
    download_bytes = au_sem.download(au_sem.FIG6_FILES)
    mo.md(f"Downloaded and checked **{download_bytes / 1e6:.0f} MB** "
          f"({len(au_sem.FIG6_FILES)} files).")
    return (download_bytes,)


@app.cell
def _(au_sem, device, download_bytes, is_gpu, mo, raw_rows, start_from, time):
    # Raw switch: thin and detect the rows of raw_rows; compare with the deposit.
    _ = download_bytes
    _t0 = time.time()
    raw_check = None
    if start_from == "raw":
        _info = {}
        _halves = au_sem.split_detect_block(slice(*raw_rows), device, info=_info)
        raw_check = {h: au_sem.compare_block(_halves[h], au_sem.load_split_peaks(h),
                                             _info["positions"]) for h in "AB"}
        raw_check["bytes_read"] = _info["bytes_read"]
        _msg = (f"Raw rows {raw_rows[0]}-{raw_rows[1] - 1}: {_info['bytes_read'] / 1e9:.2f} GB "
                "read. Same peak count as the deposit: " + ", ".join(
                    f"half {h} {100 * raw_check[h]['same_count']:.2f} % (same peaks "
                    f"{100 * raw_check[h]['same_peaks']:.2f} %)" for h in "AB")
                + " of the patterns (want >= 99 %)."
                + ("" if is_gpu else " On the CPU the thinning draws other numbers than the "
                   "paper run (a CUDA generator), so the halves differ."))
    else:
        _msg = "Split peaks: deposited (steps 6 and 6b of the paper run)."
    raw_timings = {"raw block: thinning and detection": time.time() - _t0} if raw_check else {}
    mo.md(_msg)
    return raw_check, raw_timings


@app.cell
def _(au_sem, band, device, margin, time):
    # Calibration (step 2), full-count match (step 3, no Eq. (7)), harmonic averaging (step 8).
    timings = {}
    peaks = au_sem.load_peaks()
    _t0 = time.time()
    calibration = au_sem.calibrate(peaks)
    timings["calibration (CPU)"] = time.time() - _t0
    _t0 = time.time()
    _sub = None if band is None else au_sem.rows_positions(band)
    acom = au_sem.run_acom(peaks, calibration, device, subset=_sub, params=au_sem.PLAN_PARAMS,
                           refine=False)
    timings["raw match"] = time.time() - _t0
    _t0 = time.time()
    harm = au_sem.harm_full(peaks, calibration, acom, device, rows=band, margin=margin)
    timings["harmonic averaging (full counts)"] = time.time() - _t0
    return acom, calibration, harm, peaks, timings


@app.cell
def _(au_sem, band, calibration, device, is_gpu, margin, time):
    # Step 7: the split-half test (search of h and beta on the GPU only).
    _t0 = time.time()
    split = au_sem.split_eval(device, calibration=calibration, rows=band, search=is_gpu,
                              margin=margin)
    split_timings = {"split-half test" + (" (with search)" if is_gpu else ""): time.time() - _t0}
    return split, split_timings


@app.cell
def _(au_sem, harm, mo, split):
    fig = au_sem.figure6(harm, split)
    mo.vstack([mo.md("### Fig. 6"), mo.as_html(fig)])
    return (fig,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Fig. 6.** A, IPF map of the coarse best match of each pattern (grey:
    fewer than four peaks). B, IPF map after harmonic averaging. C, D, the
    boxed 100 × 100 region of A and B. E, split-half test on the test rows,
    at the positions that the raw match indexes: share of patterns whose
    half-A orientation explains at least a given fraction of the half-B
    peaks. F, mean number of half-B peaks explained per pattern, at those
    positions and at all test positions. G, explained fraction on the full
    counts, at all positions with at least three peaks; this score favours
    the raw match, which was fitted to the same peaks. On the CPU, the maps
    show the band of rows only (white outside), and E-G use the inner rows of
    the band.
    """)
    return


@app.cell
def _(au_sem, band, calibration, is_gpu, mo, raw_check, raw_rows, split):
    # Check table.
    if is_gpu:
        got = au_sem.numbers(split=split)
        check_rows, _md = au_sem.check(got, figure="fig6")
        _head = "GPU, whole scan."
    else:
        got = None
        check_rows, _md = au_sem.check_subset6({"split": split, "rows": band,
                                                "calibration": calibration})
        _head = ("CPU subset: the table compares the inner rows of the band with the deposited "
                 "0.6.0 split orientations of the same positions, scored by this notebook.")
    _bad = [r["name"] for r in check_rows if not au_sem.is_ok(r["status"])]
    if raw_check is not None:
        _same = min(raw_check[h]["same_count"] for h in "AB")
        _bad += [] if _same >= 0.99 else ["raw block split peaks"]
        _head += (f" Raw switch: rows {raw_rows[0]}-{raw_rows[1] - 1} thinned and detected "
                  f"here; {100 * _same:.2f} % of their patterns have the deposited peak count "
                  "in both halves (want >= 99 %). The test itself uses the deposited peaks.")
    _head += " All rows are ok." if not _bad else f" **Rows not ok ({len(_bad)}):** " + \
        ", ".join(_bad)
    mo.md("### Check of the numbers\n\n" + _head + "\n\n"
          "`got`: this run. `0.6.0`: the scatterem 0.6.0 re-run of the paper repository. "
          "`paper`: the value printed in section 3.5 or Table S5 (`-`: not printed). "
          "`ok (from deposited peaks)`: the value counts only the deposited split peaks.\n\n"
          + _md)
    return check_rows, got


@app.cell(hide_code=True)
def _(download_bytes, mo, raw_check, raw_timings, split_timings, subset_text, timings):
    _all = {**raw_timings, **timings, **split_timings}
    _lines = "\n".join(f"| {k} | {v / 60:.1f} |" for k, v in _all.items())
    _total = sum(_all.values()) / 60
    _raw = 0 if raw_check is None else raw_check["bytes_read"]
    mo.md(f"### Run times\n\nPositions: {subset_text}. Downloads: {download_bytes / 1e6:.0f} MB "
          f"of files, {_raw / 1e6:.0f} MB of raw frames (range reads).\n\n"
          f"| step | min |\n|---|---|\n{_lines}\n| **total** | **{_total:.1f}** |")
    return


if __name__ == "__main__":
    app.run()
