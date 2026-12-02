from acom2d_repro import check


def test_compare_reports_not_raises():
    rows = check.compare({"a": 1.05}, {"a": (1.0, 0.01)})
    assert len(rows) == 1 and rows[0].ok is False
    assert "NO" in check.table(rows)


def test_compare_ok_within_tol():
    assert check.compare({"a": 1.005}, {"a": (1.0, 0.01)})[0].ok is True
