"""Tests of the Figs. 5 and 6 (Au in the SEM) pipeline.

They download about 250 MB: the peak lists, the deposited 0.6.0 results and
the raw frames of eight scan rows (range reads, about 160 MB and 200 MB).
"""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("scatterem")
pytest.importorskip("torch")

from acom2d_repro import au_sem  # noqa: E402
from acom2d_repro import data  # noqa: E402
from acom2d_repro.device import pick  # noqa: E402


@pytest.fixture(autouse=True)
def _real_manifests():
    """test_data.py fills the manifest cache with fake manifests: clear it."""
    data._manifests.clear()
    yield


def test_run_acom_subset_matches_reference():
    """2000 positions with >= 4 peaks, deposited calibration and plan
    parameters: >= 99 % of the coarse slot-0 matches lie within 0.1 deg of
    the deposited 0.6.0 matches."""
    dev, _ = pick()
    peaks = au_sem.load_peaks()
    cal = au_sem.load_calibration()
    ref = au_sem.load_reference()
    sub = ref["sel"][np.linspace(0, len(ref["sel"]) - 1, 2000).astype(int)]
    r = au_sem.run_acom(peaks, cal, dev, subset=sub, params=au_sem.PLAN_PARAMS, refine=False)
    assert np.array_equal(r["sel"], sub)
    assert r["quat_coarse"].shape == (2000, 2, 4)
    p = np.searchsorted(ref["sel"], sub)
    agree = au_sem._agreement(r["quat_coarse"][:, 0], ref["quat_coarse"][p, 0],
                              au_sem.SUBSET_AGREE_DEG)
    assert agree >= 99.0


def test_raw_block_peaks_match():
    """Step 1 on the raw frames of scan rows 0-7 (range reads) gives the
    deposited peaks: the same count for >= 99 % of the patterns."""
    dev, _ = pick()
    info = {}
    got = au_sem.detect_from_raw(slice(0, 8), dev, info=info)
    assert info["bytes_read"] < 2e8
    c = au_sem.compare_block(got, au_sem.load_peaks(), info["positions"])
    assert c["patterns"] == 3200
    assert c["same_count"] >= 0.99


def test_split_block_peaks_match():
    """Step 6 on the raw frames of scan rows 0-7 gives the deposited half-A
    and half-B peaks (GPU only: the thinning draws of the paper run came
    from a CUDA generator)."""
    dev, is_gpu = pick()
    if not is_gpu:
        pytest.skip("the CPU generator draws other numbers")
    info = {}
    got = au_sem.split_detect_block(slice(0, 8), dev, info=info)
    for h in "AB":
        c = au_sem.compare_block(got[h], au_sem.load_split_peaks(h), info["positions"])
        assert c["same_count"] >= 0.99, (h, c)


def test_numbers_from_reference():
    """numbers() of the deposited 0.6.0 results gives every expected key and
    agrees with expected/au_sem.json within its tolerances."""
    dev, _ = pick()
    exp = au_sem.load_expected()["values"]
    got = au_sem.from_reference(dev)
    assert set(exp) <= set(got)
    bad = {k: (got[k], e["value"]) for k, e in exp.items()
           if not abs(got[k] - e["value"]) <= e["tol"]}
    assert not bad


def test_align_stops_on_missing_patterns():
    """Deposited rows are matched by exact pattern index; a pattern that the
    deposit does not hold stops the run instead of taking a neighbour's row."""
    ref = np.array([2, 5, 7, 9])
    assert np.array_equal(au_sem.align(ref, np.array([5, 9])), [1, 3])
    for bad in ([5, 6], [10], [0, 2]):
        with pytest.raises(ValueError):
            au_sem.align(ref, np.array(bad))


def test_check_subset_marks_constructed_rows():
    """Rows whose got and want share all inputs never print a plain 'ok'."""
    rows, _ = au_sem._subset_table(
        {"plan/delta": 0.05, "expl/random/mean": 2.4, "expl/coarse/mean": 56.0},
        {"plan/delta": 0.05, "expl/random/mean": 2.4, "expl/coarse/mean": 56.0},
        {"plan/delta": 0, "expl/random/mean": 0.05, "expl/coarse/mean": 0.05},
        {"plan/delta": "loaded", "expl/random/mean": "same"})
    st = {r["name"]: r["status"] for r in rows}
    assert st["plan/delta"] == "loaded, not re-run"
    assert st["expl/random/mean"].startswith("not a check")
    assert st["expl/coarse/mean"] == "ok"
    rows, _ = au_sem.check({"beam/random/001": 4.52}, figure="fig5")
    assert next(r for r in rows if r["name"] == "beam/random/001")["status"].startswith(
        "not a check")
