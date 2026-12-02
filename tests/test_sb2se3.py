"""Tests of the Fig. 4 (Sb2Se3) pipeline. They download about 120 MB."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("scatterem")
pytest.importorskip("torch")

from acom2d_repro import sb2se3  # noqa: E402
from acom2d_repro import data  # noqa: E402
from acom2d_repro.device import pick  # noqa: E402


@pytest.fixture(autouse=True)
def _real_manifests():
    """test_data.py fills the manifest cache with fake manifests: clear it."""
    data._manifests.clear()
    yield


_STRUCTURE_CIF = {  # first atom of each site in the expanded ICSD 30973 CIF
    0: (0.53036, 0.25, 0.17211),
    4: (0.64745, 0.75, 0.46035),
    8: (0.5536, 0.25, 0.6287),
    12: (0.6289, 0.75, 0.0553),
    16: (0.7141, 0.25, 0.30514),
}


def test_structure_is_the_expanded_cif():
    s = sb2se3.structure()
    assert s["frac"].shape == (20, 3)
    assert list(s["Z"]) == [51] * 8 + [34] * 12
    for i, xyz in _STRUCTURE_CIF.items():
        np.testing.assert_allclose(s["frac"][i], xyz, atol=1e-12)
    # 20 distinct positions
    assert len({tuple(np.round(f, 6)) for f in s["frac"]}) == 20


def test_run_acom_subset_matches_reference():
    """The first 2000 positions of the ef crop, 0.25 deg grid, deposited
    calibration: within 0.05 deg of the deposited 0.6.0 matches at >= 99 %."""
    dev, _ = pick()
    peaks = sb2se3.load_peaks("ef")
    cal = sb2se3.load_calibration("ef")
    sub = sb2se3.crop_positions()[:2000]
    r = sb2se3.run_acom(peaks, cal, dev, subset=sub, scan="ef")
    assert r["quats"].shape == (2000, 3, 4)
    assert r["explained"].shape == (2000,)
    ref = sb2se3.load_reference_z0p25("ef")[sub, 0]
    ok = np.linalg.norm(ref, axis=1) > 0.5
    assert ok.sum() > 1900
    d = sb2se3.misorientation_deg(r["quats"][ok, 0], ref[ok])
    assert (d < 0.05).mean() >= 0.99


def test_numbers_keys():
    """numbers() of the deposited 0.6.0 orientations gives every expected key,
    and the values agree with expected/sb2se3.json within its tolerances."""
    dev, _ = pick()
    exp = sb2se3.load_expected()["values"]
    ef, noef = sb2se3.from_reference(dev)
    got = sb2se3.numbers(ef, noef)
    assert set(exp) <= set(got)
    bad = {k: (got[k], e["value"]) for k, e in exp.items()
           if not abs(got[k] - e["value"]) <= e["tol"]}
    assert not bad
