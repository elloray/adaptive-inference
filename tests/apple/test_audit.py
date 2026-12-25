import pytest
from adaptive_apple.benchmarks.audit import verify
from adaptive_apple.benchmarks.power import integrate


def test_audit_boundary_windows():
    log = [(t/10, (4, 1, 1, 1)) for t in range(61)]
    rows = []
    for i in range(3):
        row = dict(seed=907, candidate="descriptor", round=i, start=2*i, end=2*i+2, warm=12,
                   count=100, ms=1.5, p95=1.6, exact=True, process_peak_rss_bytes=2048)
        row.update(integrate(row, log))
        rows.append(row)
    data = dict(complete=True, rows=rows,
                summary=[dict(seed=907, candidate="descriptor", ms=1.5, mj=6, p95=1.6)])
    assert verify(data, log)[0]["mj_window"] == [6, 6, 6]
    with pytest.raises(ValueError, match="raw"):
        verify(data, [])
    with pytest.raises(ValueError, match="incomplete"):
        verify(dict(data, rows=rows[:2]), log)
    rows[0]["exact"] = False
    with pytest.raises(ValueError, match="mismatch"):
        verify(data, log)
