"""Tests of the Fig. 7 (NiAl-Cr(Mo)) pipeline.

The network tests download about 530 MB: the peak list and calibration of
the five-tilt sum, the deposited 0.6.0 orientations and step-6 maps of the
sum and of the untilted scan, and their summaries.
"""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("scatterem")
pytest.importorskip("torch")

from acom2d_repro import data  # noqa: E402
from acom2d_repro import nialcrmo  # noqa: E402
from acom2d_repro.device import pick  # noqa: E402


@pytest.fixture(autouse=True)
def _real_manifests():
    """test_data.py fills the manifest cache with fake manifests: clear it."""
    data._manifests.clear()
    yield


def test_raw_not_public(monkeypatch):
    """start_from='raw' stops with the exact message, before any download."""
    def no_fetch(*a, **k):
        raise AssertionError("fetch called")

    monkeypatch.setattr(nialcrmo, "fetch", no_fetch)
    with pytest.raises(ValueError) as err:
        nialcrmo.check_start(start_from="raw")
    assert str(err.value) == "NiAl-Cr(Mo) raw scans are not public; use start_from='peaks'"
    assert nialcrmo.check_start("peaks") == "peaks"
    with pytest.raises(ValueError):
        nialcrmo.check_start("cube")


def test_run_acom_subset_matches_reference():
    """2000 patterns, deposited plan parameters: >= 99 % of the coarse and
    refined matches lie within 0.05 deg of the deposited 0.6.0 matches."""
    dev, _ = pick()
    loaded = nialcrmo.load("sum")
    ref = nialcrmo.load_reference("sum")
    sub = ref["sel"][np.linspace(0, len(ref["sel"]) - 1, 2000).astype(int)]
    r = nialcrmo.run_acom(loaded, dev, subset=sub, params=nialcrmo.PLAN_PARAMS)
    assert np.array_equal(r["sel"], sub)
    assert r["quat_coarse"].shape == (2000, 2, 4)
    p = nialcrmo.align(ref["sel"], sub)
    assert nialcrmo._agreement(r["quat_coarse"][:, 0], ref["quat_coarse"][p, 0], 0.05) >= 99.0
    assert nialcrmo._agreement(r["quat"], ref["quat"][p], 0.05) >= 99.0


def test_calibrate_matches_deposit():
    """The ring calibration of this module gives the deposited q (step 4)."""
    pk = nialcrmo.load_peaks_px("sum")
    cal = nialcrmo.calibrate(pk)
    d = nialcrmo.compare_calibration(cal, nialcrmo.load_calibration("sum"))
    assert d["max_abs_dq"] <= 1e-6, d
    assert d["max_abs_dR0"] <= 1e-4, d


def test_numbers_from_reference():
    """numbers() of the deposited 0.6.0 results gives every expected key and
    agrees with expected/nialcrmo.json within its tolerances."""
    dev, _ = pick()
    exp = nialcrmo.load_expected()["values"]
    got = nialcrmo.from_reference(dev)
    assert set(exp) <= set(got)
    bad = {k: (got[k], e["value"]) for k, e in exp.items()
           if not abs(got[k] - e["value"]) <= e["tol"]}
    assert not bad


def test_align_stops_on_missing_patterns():
    ref = np.array([2, 5, 7, 9])
    assert np.array_equal(nialcrmo.align(ref, np.array([5, 9])), [1, 3])
    for bad in ([5, 6], [10], [0, 2]):
        with pytest.raises(ValueError):
            nialcrmo.align(ref, np.array(bad))


def test_check_marks_rows_by_source():
    """No row whose value this run did not compute prints a plain 'ok'."""
    exp = nialcrmo.load_expected()
    got = {k: e["value"] for k, e in exp["values"].items()}
    st = {r["name"]: r["status"] for r in nialcrmo.check(got, ran=("run", "peaks"))[0]}
    assert st["peaks/median"] == "ok (from deposited peaks)"
    assert st["plan/subsample"].startswith("not a check")
    assert st["t0/noise-z"] == "loaded, not re-run"
    assert st["cal/ring/211"] == "loaded, not re-run"
    assert st["cmp/pearson"] == "ok (against deposited untilted map)"
    assert st["mis/noise-z"] == "ok"
    st = {r["name"]: r["status"] for r in nialcrmo.check(
        got, ran=("run", "peaks", "cal", "t0"))[0]}
    assert st["t0/noise-z"] == st["cmp/pearson"] == st["cal/ring/211"] == "ok"
    rows, md = nialcrmo.check({"plan/delta": 0.03}, loaded=("plan/delta",), skip_missing=True)
    assert [r["status"] for r in rows] == ["loaded, not re-run"]
    assert rows[0]["input"] == nialcrmo.LOADED_INPUT  # input and status agree
    assert "cal/ring-max" not in md
    _, md = nialcrmo.check(got)
    assert "within about 1 %" in md  # the note of cal/ring-max is printed under the table


def test_pattern_rings_draws_checked_deposited_disks():
    """Panel B draws the deposited disks, and only if the loaded peak list
    gives the same disks at PATTERN_RC."""
    fd = nialcrmo.load_figdata()
    cal = {k: np.zeros((1024, 1024), np.float32) for k in ("a", "b", "kappa")}
    cal["R0"] = np.full((1024, 1024), 29.0, np.float32)
    flat = nialcrmo.PATTERN_RC[0] * 1024 + nialcrmo.PATTERN_RC[1]
    dep = fd["pattern_peaks"]
    pk = {"idx": np.full(len(dep), flat), "offset_px": dep - fd["pattern_centre"]}
    r = nialcrmo.pattern_rings(pk, cal, fd)
    assert np.array_equal(r["peaks"], dep)
    pk["offset_px"] = pk["offset_px"] + 0.5
    with pytest.raises(ValueError):
        nialcrmo.pattern_rings(pk, cal, fd)
